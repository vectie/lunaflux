///|
// The existing two-digest residency record sits inside the top metadata plane.
// Its 64 bytes may replace unused map entries only. Check before both warm
// reuse and cold upload; never overwrite metadata for a valid weight slot.
fn adaptive_resident_map_available(metadata : BytesView) -> Bool {
  if metadata.length() != 1048576 {
    return false
  }
  let first = (record_address - 0x7ff00000UL).to_uint().reinterpret_as_int()
  for index in first..<(first + 64) {
    if metadata[index] != b'\xff' {
      return false
    }
  }
  true
}
