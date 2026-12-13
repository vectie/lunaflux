///|
const Model_id = "openbmb/MiniCPM-V-4.7-35B-A3B"

///|
const Revision = "98e79ba972b586ac6146d3505771ce1467e199ba"

///|
/// Label from the pinned offline tokenizer. No runtime payload authentication.
const Tokenizer_label = "e4608c5d7b3f4f30ba83be16a82cdac856b2e7191d40f0a08cbacc76c2a926ee"

///|
const Reference_sha256 = "2fd76cc24b7c31e2d90f4f448c4c6a1f44ce5453eeb6bd657053a741cb7635f0"

///|
const Fixture_root = "tests/minicpm_v47_tokenizer_oracle/fixtures"

///|
priv struct Observation {
  ids : Array[Int32]
  decoded : String
}

///|
fn expected_header() -> Json {
  {
    "implementation": "huggingface/tokenizers",
    "version": "0.23.2",
    "add_special_tokens": false,
    "skip_special_tokens": false,
  }
}

///|
fn observation(
  record : Json,
  expected : String,
  index : Int32,
) -> Observation raise {
  guard record
    is {
      "text": String(text),
      "ids": Array(values),
      "decoded": String(decoded),
      ..
    } &&
    text == expected else {
    fail("upstream corpus order or text differs at case \{index}")
  }
  let ids = values.map(value => {
    guard value is Number(n, ..) && n >= 0 && n < 248144 && n == n.trunc() else {
      fail("invalid upstream token ID at case \{index}")
    }
    n.to_int()
  })
  { ids, decoded, }
}

///|
/// This offline fixture is upstream output. Never derive expected tokens from
/// the implementation under test, even if a newly rendered prompt changes.
fn reference_rows(
  bytes : Bytes,
  inputs : Array[String],
) -> Array[Observation] raise {
  guard @crypto.bytes_to_hex_string(@crypto.sha256(bytes)) == Reference_sha256 else {
    fail("Hugging Face reference capture changed")
  }
  let records = @utf8.decode(bytes).trim().split("\n").to_array()
  guard inputs.length() == 1797 &&
    records.length() == inputs.length() + 1 &&
    @json.parse(records[0]) == expected_header() else {
    fail("incomplete upstream corpus or wrong tokenizer settings")
  }
  let rows = []
  let mut count = 0
  for index, input in inputs {
    let row = observation(@json.parse(records[index + 1]), input, index)
    rows.push(row)
    count += row.ids.length()
  }
  guard count == 28043 else { fail("unexpected upstream token count") }
  rows
}

///|
fn compare_row(
  row : Observation,
  ids : Array[Int32],
  decoded : String,
  index : Int32,
) -> Unit raise {
  guard ids == row.ids else { fail("token IDs differ at corpus case \{index}") }
  guard decoded == row.decoded else {
    fail("decoded text differs at corpus case \{index}")
  }
}
