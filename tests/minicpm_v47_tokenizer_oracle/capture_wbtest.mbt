///|
async test "frozen HF capture still covers current prompts without model weights" {
  let model = @model.Spec::parse(
    @fs.read_file("model/minicpm_v47/config.fixture.json").binary()[:],
  )
  let inputs = corpus(model)
  let original : Array[String] = @json.from_json(
    @fs.read_file(Fixture_root + "/corpus.json").json(),
  )
  assert_eq(inputs, original)
  let bytes = @fs.read_file(Fixture_root + "/upstream.jsonl").binary()
  let rows = reference_rows(bytes, inputs)
  assert_eq(rows.length(), 1797)
  assert_eq(rows[1].ids, [9419, 11, 11952, 0])
  let report = @fs.read_file(Fixture_root + "/report.json").json()
  assert_true(
    report
    is {
      "oracle": header,
      "declared_asset_revision": String(revision),
      "cases": 1797,
      "tokens_compared": 28043,
      "passed": True,
      ..
    } &&
    header == expected_header() &&
    revision == Model_id + "\n" + Revision,
  )
  assert_true((Some(reference_rows(b"{}", inputs)) catch { _ => None }) is None)
  inputs[1] = "different"
  assert_true((Some(reference_rows(bytes, inputs)) catch { _ => None }) is None)
}

///|
test "reject fractional vocabulary IDs and separate ID and decoding mismatches" {
  for id in [-1.0, 0.5, 248144.0] {
    let record : Json = { "text": "a", "decoded": "a", "ids": [Json(id)] }
    assert_true((Some(observation(record, "a", 0)) catch { _ => None }) is None)
  }
  let row : Observation = { ids: [64], decoded: "a", }
  compare_row(row, [64], "a", 0)
  assert_true(
    (Some(compare_row(row, [65], "a", 0)) catch { _ => None }) is None,
  )
  assert_true(
    (Some(compare_row(row, [64], "b", 0)) catch { _ => None }) is None,
  )
}
