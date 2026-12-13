///|
/// Physical weight slots retain their original extent. Adaptive encoding adds
/// one map plane; expanded FP32 norm copies remain outside this weight counter.
fn weight_upload_total(metadata_bytes : Int32) -> Int64 raise {
  guard metadata_bytes == 0 || metadata_bytes == 1048576 else {
    fail("invalid adaptive metadata upload extent")
  }
  1192099840L + metadata_bytes.to_int64()
}

///|
fn complete_weight_upload(
  uploaded : Int64,
  metadata_bytes : Int32,
) -> Int64 raise {
  assert_eq(uploaded, weight_upload_total(metadata_bytes))
  uploaded
}
