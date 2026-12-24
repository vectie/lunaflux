///|
/// Paging describes where the live history can spill. Only a fully
/// materialized decoder can supply a reusable ring for future turns.
fn replay_safe(
  length : Int32,
  reused : Int32,
  text_only : Bool,
  cache : Bool,
  ticket : String?,
  checkpoint : Int32,
) -> Bool {
  length > CHUNK &&
  reused == 0 &&
  text_only &&
  !cache &&
  ticket is None &&
  checkpoint == 0
}
