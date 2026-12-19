///|
/// The small deterministic sample exercises both the padded beginning of
/// a text segment and the full lookback. No table is materialized in RAM.
fn sample_table(
  p : @model.Profile,
  map : Bytes,
  file : @fs.ApprovedFile,
  index : Int32,
  lo : Int32,
  hi : Int32,
) -> Unit raise {
  let sample = @buffer.Buffer()
  let mut count = 0
  for tokens in [[0], [0, 128000, 42, 1]] {
    let ids = p.engram_rows(map, index, tokens[:])
    let mut owned = 0
    for row in ids {
      if row >= lo && row < hi {
        let offset = 4096L + (row - lo).to_int64() * 264L
        let data = @model.decode_row(prefix(file, offset, 264))
        sample.write_int_le(row)
        for x in data {
          sample.write_float_le(x)
        }
        owned += 1
      }
    }
    guard owned * 2 == ids.length() else {
      fail("Engram rank does not own half the heads")
    }
    count += owned
  }
  println(
    "layer=\{p.engram_layer_ids[index]} sampled_rows=\{count} decoded_sha256=\{hex(sample.to_bytes())}",
  )
}
