///|
#derive(Debug, Eq)
pub(all) suberror BatchFrameError {
  InvalidCapacity
  Busy
  Closed
  Faulted
  CapacityExceeded
  InvalidToken
  InvalidPosition
  UnknownRequest
  GenerationMismatch
  ModelGenerationMismatch
  InvalidPages
}

///|
pub extend BatchFrameError with @debug.Debug::{to_repr}

///|
pub extend BatchFrameError with Eq::{equal, not_equal}

///|
priv enum State {
  Idle
  Staged
  Failed
  Closed
}

///|
/// Batched ABI, deliberately distinct from the one-history serial decoder ABI.
/// Sequence ordinals are frame-local; slots persist until explicit retirement.
#derive(Debug, Eq)
pub(all) enum BatchInputPort {
  Counts
  TokenIds
  SequenceOffsets
  SequenceSlots
  RecurrentResets
  SparseResets
  OutputCount
  SelectedRows
  Positions
  RowSlots
  SequencePositions
  RowSequences
  PageOffsets
  PageIds
  PageGenerations
}

///|
pub extend BatchInputPort with @debug.Debug::{to_repr}

///|
pub extend BatchInputPort with Eq::{equal, not_equal}

///|
fn BatchInputPort::index(self : Self) -> Int32 {
  match self {
    Counts => 0
    TokenIds => 1
    SequenceOffsets => 2
    SequenceSlots => 3
    RecurrentResets => 4
    SparseResets => 5
    OutputCount => 6
    SelectedRows => 7
    Positions => 8
    RowSlots => 9
    SequencePositions => 10
    RowSequences => 11
    PageOffsets => 12
    PageIds => 13
    PageGenerations => 14
  }
}

///|
/// Preallocated effect owner for recurrent plus sparse-history decoders. It
/// does not choose schedules, sample tokens, allocate KV, or access the device.
/// The caller must bind a genuinely slot-addressed executor to these ports.
pub struct BatchedDecoderFrame {
  priv rows : Int32
  priv sequences : Int32
  priv slots : Int32
  priv context : Int32
  priv vocabulary : Int32
  priv generation : UInt64
  priv history : @history.PagedHistoryDomain?
  priv inputs : FixedArray[FixedArray[Byte]]
  priv live : FixedArray[Bool]
  priv ids : FixedArray[UInt64]
  priv generations : FixedArray[UInt64]
  priv processed : FixedArray[Int32]
  priv pending_slots : FixedArray[Int32]
  priv pending_ids : FixedArray[UInt64]
  priv pending_generations : FixedArray[UInt64]
  priv pending_ends : FixedArray[Int32]
  priv output_entries : FixedArray[Int32]
  priv entry_outputs : FixedArray[Int32]
  priv completion : @wire.FrameCompletionSlot
  priv mut active_sequences : Int32
  priv mut active_rows : Int32
  priv mut outputs : Int32
  priv mut active_pages : Int32
  priv mut state : State
}

///|
pub fn BatchedDecoderFrame::new(
  maximum_rows~ : Int32,
  maximum_sequences~ : Int32,
  cache_slots~ : Int32,
  maximum_context~ : Int32,
  vocabulary_size~ : Int32,
  model_generation~ : UInt64,
  paged_history? : @history.PagedHistoryDomain,
) -> Self raise BatchFrameError {
  guard maximum_rows > 0 &&
    maximum_rows <= 536870910 &&
    maximum_sequences > 0 &&
    maximum_sequences <= maximum_rows &&
    cache_slots >= maximum_sequences &&
    cache_slots <= 536870910 &&
    maximum_context > 0 &&
    vocabulary_size > 0 else {
    raise InvalidCapacity
  }
  if paged_history is Some(domain) {
    let (_, _, context, sequences) = domain.geometry()
    guard context == maximum_context && sequences == maximum_sequences else {
      raise InvalidCapacity
    }
  }
  {
    rows: maximum_rows,
    sequences: maximum_sequences,
    slots: cache_slots,
    context: maximum_context,
    vocabulary: vocabulary_size,
    generation: model_generation,
    history: paged_history,
    inputs: FixedArray::makei(15, port => {
      let bytes = match port {
        0 => 20
        6 => 4
        1 | 8 | 9 | 11 => maximum_rows * 4
        2 | 12 => (maximum_sequences + 1) * 4
        13 | 14 => paged_history.map(d => d.table_capacity() * 4).unwrap_or(0)
        _ => maximum_sequences * 4
      }
      FixedArray::make(bytes, b'\x00')
    }),
    live: FixedArray::make(cache_slots, false),
    ids: FixedArray::make(cache_slots, 0UL),
    generations: FixedArray::make(cache_slots, 0UL),
    processed: FixedArray::make(cache_slots, 0),
    pending_slots: FixedArray::make(maximum_sequences, -1),
    pending_ids: FixedArray::make(maximum_sequences, 0UL),
    pending_generations: FixedArray::make(maximum_sequences, 0UL),
    pending_ends: FixedArray::make(maximum_sequences, 0),
    output_entries: FixedArray::make(maximum_sequences, -1),
    entry_outputs: FixedArray::make(maximum_sequences, -1),
    completion: @wire.FrameCompletionSlot::new(),
    active_sequences: 0,
    active_rows: 0,
    outputs: 0,
    active_pages: 0,
    state: Idle,
  }
}

///|
fn BatchedDecoderFrame::require_idle(self : Self) -> Unit raise BatchFrameError {
  match self.state {
    Idle => ()
    Staged => raise Busy
    Failed => raise Faulted
    Closed => raise Closed
  }
}

///|
fn BatchedDecoderFrame::require_staged(
  self : Self,
) -> Unit raise BatchFrameError {
  match self.state {
    Staged => ()
    Idle => raise Busy
    Failed => raise Faulted
    Closed => raise Closed
  }
}

///|
fn store_i32(buffer : FixedArray[Byte], index : Int32, value : Int32) -> Unit {
  let bits = value.reinterpret_as_uint()
  for byte in 0..<4 {
    buffer[index * 4 + byte] = ((bits >> (byte * 8)) & 255U).to_byte()
  }
}

///|
pub fn BatchedDecoderFrame::input_capacity(
  self : Self,
  port : BatchInputPort,
) -> Int32 {
  self.inputs[port.index()].length()
}

///|
/// Startup geometry: rows, active sequences, retained slots, context, vocabulary.
pub fn BatchedDecoderFrame::geometry(
  self : Self,
) -> (Int32, Int32, Int32, Int32, Int32) {
  (self.rows, self.sequences, self.slots, self.context, self.vocabulary)
}

///|
/// No new arrays are allocated during staging or transfer. Consumers use the
/// live counts; copying stale tail bytes is neither required nor permitted.
pub fn BatchedDecoderFrame::copy_input(
  self : Self,
  port : BatchInputPort,
  destination : FixedArray[Byte],
) -> Int32 raise BatchFrameError {
  self.require_staged()
  let bytes = match port {
    Counts => 20
    OutputCount => 4
    TokenIds | Positions | RowSlots | RowSequences => self.active_rows * 4
    SequenceOffsets | PageOffsets => (self.active_sequences + 1) * 4
    PageIds | PageGenerations => self.active_pages * 4
    SelectedRows => self.outputs * 4
    _ => self.active_sequences * 4
  }
  guard destination.length() >= bytes else { raise InvalidCapacity }
  let source = self.inputs[port.index()]
  for index in 0..<bytes {
    destination[index] = source[index]
  }
  bytes
}

///|
pub fn BatchedDecoderFrame::live_rows(
  self : Self,
) -> Int32 raise BatchFrameError {
  self.require_staged()
  self.active_rows
}

///|
pub fn BatchedDecoderFrame::output_rows(
  self : Self,
) -> Int32 raise BatchFrameError {
  self.require_staged()
  self.outputs
}

///|
/// Retains exact request-owned temperature/top-k/top-p/seed/sample-index values
/// through the original wire view. No greedy conversion or new RNG is inserted.
pub fn BatchedDecoderFrame::sampling_plan(
  self : Self,
) -> @wire.ValidatedPlanFrame raise {
  self.require_staged()
  self.completion.plan()
}

///|
/// Output index -> plan row, with prefill rows before decode rows. Non-final
/// prefill chunks have no output row. Use sampling_plan() with this mapping.
pub fn BatchedDecoderFrame::output_entry(
  self : Self,
  output : Int32,
) -> Int32 raise BatchFrameError {
  self.require_staged()
  guard output >= 0 && output < self.outputs else { raise InvalidCapacity }
  self.output_entries[output]
}
