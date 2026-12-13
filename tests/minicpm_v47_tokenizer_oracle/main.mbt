///|
async fn main {
  guard @env.args()[1:] is [assets, output] && !@fs.exists(output) else {
    fail("usage: minicpm_v47_tokenizer_oracle PINNED_ASSETS NEW_OUTPUT")
  }
  let revision = @fs.read_file(assets + "/revision.txt")
    .text()
    .trim()
    .to_owned()
  guard revision == Model_id + "\n" + Revision else {
    fail("expected MiniCPM-V 4.7 at the pinned asset revision")
  }
  let model = @model.Spec::parse(
    @fs.read_file(assets + "/config.json").binary()[:],
  )
  let inputs = corpus(model)
  let captured = @fs.read_file(Fixture_root + "/upstream.jsonl").binary()
  let rows = reference_rows(captured, inputs)
  let spec = @adapter.prepare_tokenizer(
    model,
    @fs.read_file(assets + "/tokenizer.json").binary()[:],
    @tokenizer.TokenizerDigest::parse(Tokenizer_label),
    {
      max_input_bytes: 16384,
      max_output_tokens: 16384,
      max_decoded_bytes: 65536,
      max_vocab_entries: 250000,
      max_merge_rules: 500000,
      max_token_bytes: 2048,
      max_special_tokens: 128,
    },
  )
  let mut compared_tokens = 0
  for index, text in inputs {
    let native = spec.encode_text(
      text,
      special_policy=Allow,
      output_limit=16384,
      truncation=RejectOverflow,
    )
    compare_row(
      rows[index],
      native.token_ids,
      spec.decode_text(native.token_ids, special_policy=Preserve),
      index,
    )
    compared_tokens += native.token_ids.length()
  }
  let report : Json = {
    "passed": true,
    "oracle": expected_header(),
    "reference_mode": "pinned-upstream-replay-v1",
    "reference_sha256": Reference_sha256,
    "model": Model_id,
    "declared_asset_revision": revision,
    "cases": inputs.length(),
    "tokens_compared": compared_tokens,
    "scope": "tokenizer.json encode/decode; raw text and LunaFlux-rendered prompts",
    "upstream_chat_template_compared": false,
    "gpu_execution": false,
  }
  @fs.mkdir(output, recursive=true, allow_exist=false)
  @fs.write_file(
    output + "/corpus.json",
    Json(inputs).stringify(),
    create_mode=CreateNew,
  )
  @fs.write_file(output + "/upstream.jsonl", captured, create_mode=CreateNew)
  @fs.write_file(
    output + "/report.json",
    report.stringify(indent=2),
    create_mode=CreateNew,
  )
  println(report.stringify(indent=2))
}
