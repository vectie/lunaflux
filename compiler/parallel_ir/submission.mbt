///|
/// Host submission fences do not change the ordered device effect program.
#derive(Eq)
pub(all) enum RetirementPolicy {
  EachCollective
  WholeFrame
}

///|
pub extend RetirementPolicy with Eq::{equal, not_equal}

///|
#derive(Eq)
pub(all) enum ReplayPolicy {
  Eager
  CaptureIntervals
  // Independent-row sums at capacity; active row count remains a device input.
  // Consumers must ignore inactive rows. Padding is not valid for all-gather.
  CapturePaddedCollectives
  // One-row decode and capacity-bounded prefill retain separate effect graphs.
  CaptureBucketedCollectives
  // Whole effect frame for one row; ordinary-count interval replay otherwise.
  CaptureDecodeCollectives
  // Exact one-row and selected-row effect frames; all other row counts retain
  // ordinary-count interval replay. Never round a partial chunk up to a bucket.
  CaptureExactCollectives(Int32)
  // Capture all exact widths up to the proposal envelope, then fall back to intervals.
  CaptureRangeCollectives(Int32)
  // Exact-row replay with a finite collective horizon per ordered graph.
  // Decode retains one graph; unmatched row counts retain interval replay.
  CaptureWindowedCollectives(Int32, Int32)
}

///|
pub extend ReplayPolicy with Eq::{equal, not_equal}

///|
/// Immutable compute intervals separated by communication effects. A frame
/// owns every interval and collective until its terminal completion fence.
pub struct OrderedSubmissionPlan {
  priv ends : ReadOnlyArray[Int32]
  priv retirement : RetirementPolicy
  priv replay : ReplayPolicy
}

///|
pub fn OrderedSubmissionPlan::new(
  kernel_count~ : Int32,
  collective_cuts : ArrayView[Int32],
  retirement~ : RetirementPolicy,
  replay~ : ReplayPolicy = Eager,
) -> Self raise ParallelError {
  guard kernel_count > 0 && !collective_cuts.is_empty() else { raise Capacity }
  guard !(replay
    is (CapturePaddedCollectives
    | CaptureBucketedCollectives
    | CaptureDecodeCollectives
    | CaptureRangeCollectives(_)
    | CaptureExactCollectives(_)
    | CaptureWindowedCollectives(_, _))) ||
    retirement == WholeFrame else {
    raise Capacity
  }
  if replay is (CaptureExactCollectives(rows) | CaptureRangeCollectives(rows)) {
    guard rows > 1 else { raise Capacity }
  }
  if replay is CaptureWindowedCollectives(rows, sites) {
    guard rows > 1 && sites > 0 else { raise Capacity }
  }
  for i, cut in collective_cuts {
    guard cut > 0 &&
      cut < kernel_count &&
      (i == 0 || cut > collective_cuts[i - 1]) else {
      raise Step(i)
    }
  }
  let ends = collective_cuts.to_owned()
  ends.push(kernel_count)
  { ends: ReadOnlyArray::from_array(ends), retirement, replay, }
}

///|
pub fn OrderedSubmissionPlan::interval_count(self : Self) -> Int32 {
  self.ends.length()
}

///|
pub fn OrderedSubmissionPlan::interval(
  self : Self,
  index : Int32,
) -> (Int32, Int32) {
  (if index == 0 { 0 } else { self.ends[index - 1] }, self.ends[index])
}

///|
/// Scalar accessors avoid boxing a tuple in native submission loops.
pub fn OrderedSubmissionPlan::interval_start(
  self : Self,
  index : Int32,
) -> Int32 {
  if index == 0 {
    0
  } else {
    self.ends[index - 1]
  }
}

///|
pub fn OrderedSubmissionPlan::interval_end(self : Self, index : Int32) -> Int32 {
  self.ends[index]
}

///|
pub fn OrderedSubmissionPlan::retirement_policy(
  self : Self,
) -> RetirementPolicy {
  self.retirement
}

///|
pub fn OrderedSubmissionPlan::replay_policy(self : Self) -> ReplayPolicy {
  self.replay
}

///|
pub fn OrderedSubmissionPlan::collective_row_buckets(
  self : Self,
  capacity : Int32,
) -> Array[Int32] raise ParallelError {
  guard capacity > 0 else { raise Capacity }
  match self.replay {
    CaptureDecodeCollectives => [1]
    CaptureRangeCollectives(rows) => {
      guard rows <= capacity else { raise Capacity }
      Array::makei(rows, i => i + 1)
    }
    CaptureExactCollectives(rows) | CaptureWindowedCollectives(rows, _) => {
      guard rows <= capacity else { raise Capacity }
      [1, rows]
    }
    CapturePaddedCollectives => [capacity]
    CaptureBucketedCollectives =>
      if capacity == 1 {
        [1]
      } else {
        [1, capacity]
      }
    _ => []
  }
}

///|
pub fn OrderedSubmissionPlan::has_collective_graphs(self : Self) -> Bool {
  self.replay
  is (CapturePaddedCollectives
  | CaptureBucketedCollectives
  | CaptureDecodeCollectives
  | CaptureRangeCollectives(_)
  | CaptureExactCollectives(_)
  | CaptureWindowedCollectives(_, _))
}

///|
pub fn OrderedSubmissionPlan::captures_interval_graphs(self : Self) -> Bool {
  self.replay
  is (CaptureIntervals
  | CaptureDecodeCollectives
  | CaptureRangeCollectives(_)
  | CaptureExactCollectives(_)
  | CaptureWindowedCollectives(_, _))
}

///|
pub fn OrderedSubmissionPlan::replay_collectives(
  self : Self,
  live : Int32,
) -> Bool {
  live > 0 &&
  (match self.replay {
    CaptureRangeCollectives(rows) => live <= rows
    CaptureExactCollectives(rows) | CaptureWindowedCollectives(rows, _) =>
      live == 1 || live == rows
    CaptureDecodeCollectives => live == 1
    CaptureBucketedCollectives | CapturePaddedCollectives => true
    _ => false
  })
}

///|
pub fn OrderedSubmissionPlan::interval_queue_offset(self : Self) -> Int32 {
  if self.replay is CaptureWindowedCollectives(_, _) {
    1 + self.collective_window_count(1)
  } else if self.replay is CaptureRangeCollectives(rows) {
    rows
  } else if self.replay is CaptureExactCollectives(_) {
    2
  } else if self.replay == CaptureDecodeCollectives {
    1
  } else {
    0
  }
}

///|
pub fn OrderedSubmissionPlan::collective_bucket(
  self : Self,
  live : Int32,
) -> Int32 {
  if self.replay is CaptureRangeCollectives(rows) && live > 0 && live <= rows {
    live - 1
  } else if self.replay
    is (CaptureBucketedCollectives
    | CaptureExactCollectives(_)
    | CaptureWindowedCollectives(_, _)) &&
    live > 1 {
    1
  } else {
    0
  }
}

///|
/// Caller-supplied backend estimates; no CUDA constants in this IR.
pub fn OrderedSubmissionPlan::replay_reserve_bytes(
  self : Self,
  bytes_per_kernel~ : Int64,
  bytes_per_interval~ : Int64,
) -> Int64 raise ParallelError {
  if self.replay == Eager {
    return 0L
  }
  guard bytes_per_kernel > 0L && bytes_per_interval > 0L else { raise Capacity }
  let kernels = self.ends[self.ends.length() - 1].to_int64()
  let intervals = self.ends.length().to_int64()
  guard bytes_per_kernel <= 9223372036854775807L / kernels &&
    bytes_per_interval <=
    (9223372036854775807L - kernels * bytes_per_kernel) / intervals else {
    raise Capacity
  }
  let reserve = kernels * bytes_per_kernel + intervals * bytes_per_interval
  if self.replay is CaptureRangeCollectives(rows) {
    let copies = rows.to_int64() + 1L
    guard reserve <= 9223372036854775807L / copies else { raise Capacity }
    reserve * copies
  } else if self.replay
    is (CaptureExactCollectives(_) | CaptureWindowedCollectives(_, _)) {
    // Two whole effect frames plus interval graphs for unmatched row counts.
    guard reserve <= 3074457345618258602L else { raise Capacity }
    reserve * 3L
  } else if self.replay
    is (CaptureBucketedCollectives | CaptureDecodeCollectives) {
    guard reserve <= 4611686018427387903L else { raise Capacity }
    reserve * 2L
  } else {
    reserve
  }
}
