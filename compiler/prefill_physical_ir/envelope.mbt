///|
/// Single immutable geometry contract shared across AOT kernel compilation,
/// scheduler admission, draft-history ingestion, and collective graph queues.
/// Decouples prefill chunk width from decode verification width by construction.
pub struct ExecutionEnvelope {
  priv decode_max_rows : Int32
  priv prefill_chunk_rows : Int32
  priv context_capacity : Int32
  priv max_active_requests : Int32
}

///|
pub fn ExecutionEnvelope::new(
  decode_max_rows~ : Int32,
  prefill_chunk_rows~ : Int32,
  context_capacity~ : Int32,
  max_active_requests~ : Int32,
) -> Self raise PrefillPlanError {
  guard decode_max_rows > 0 &&
    decode_max_rows <= 64 &&
    prefill_chunk_rows > 0 &&
    prefill_chunk_rows <= 4096 &&
    context_capacity >= prefill_chunk_rows &&
    context_capacity >= decode_max_rows &&
    max_active_requests > 0 &&
    max_active_requests <= 256 else {
    raise InvalidGeometry
  }
  {
    decode_max_rows,
    prefill_chunk_rows,
    context_capacity,
    max_active_requests,
  }
}

///|
pub fn ExecutionEnvelope::decode_max_rows(self : Self) -> Int32 {
  self.decode_max_rows
}

///|
pub fn ExecutionEnvelope::prefill_chunk_rows(self : Self) -> Int32 {
  self.prefill_chunk_rows
}

///|
/// Draft-history ingestion capacity is derived directly from prefill chunk
/// width so prompt ingestion never overflows or silently truncates.
pub fn ExecutionEnvelope::draft_ingest_capacity(self : Self) -> Int32 {
  self.prefill_chunk_rows
}

///|
pub fn ExecutionEnvelope::context_capacity(self : Self) -> Int32 {
  self.context_capacity
}

///|
pub fn ExecutionEnvelope::max_active_requests(self : Self) -> Int32 {
  self.max_active_requests
}

///|
/// Maximum physical rows any AOT kernel or scratch buffer must accommodate.
pub fn ExecutionEnvelope::max_physical_rows(self : Self) -> Int32 {
  Int32::max(self.decode_max_rows, self.prefill_chunk_rows)
}

///|
/// Distinct, strictly ascending row widths that require dedicated collective
/// graph queues. Prevents aliasing width-3 to width-2 or dropping prefill widths.
pub fn ExecutionEnvelope::collective_widths(self : Self) -> Array[Int32] {
  let widths : Array[Int32] = []
  for w = 1; w <= self.decode_max_rows; w = w + 1 {
    widths.push(w)
  }
  if self.prefill_chunk_rows > self.decode_max_rows {
    widths.push(self.prefill_chunk_rows)
  }
  widths
}

///|
pub fn ExecutionEnvelope::prefill_plan(
  self : Self,
  input_tokens~ : Int32,
) -> ContiguousPrefillPlan raise PrefillPlanError {
  ContiguousPrefillPlan::new(
    input_tokens~,
    row_capacity=self.prefill_chunk_rows,
    context_capacity=self.context_capacity,
  )
}
