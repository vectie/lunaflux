///|
test "inventory paths are safe sorted unique and byte exact" {
  let a = "a".repeat(64)
  let entries = inventory_entries(
    a + "  .metadata\n" + a + "  data/W_1-2.bin\n",
  )
  assert_eq(entries.length(), 2)
  for
    bad in [
      "../x", "dir/../x", "dir//x", "dir/", "dir/.", "dir\\x", "dir x", "", "/abs",
    ] {
    assert_false(safe_relative(bad))
  }
  let line = a + "  a\n"
  for
    bad in [
      "",
      line + line,
      a + "  b\n" + line,
      a + "  b",
      a + "  b\r\n",
      "g".repeat(64) + "  file\n",
    ] {
    assert_true((Some(inventory_entries(bad)) catch { _ => None }) is None)
  }
}

///|
fn receipt_for(root : String) -> String {
  let d = "a".repeat(64)
  let receipt : Json = {
    "campaign_sha256": d,
    "chat_template_sha256": d,
    "config_sha256": d,
    "model_content_sha256": d,
    "model_root": root,
    "schema": "lunaflux.qwen3-model-admission.v1",
    "source_model_inventory": "/inventory",
    "source_model_inventory_sha256": d,
    "tokenizer_config_sha256": d,
    "tokenizer_json_sha256": d,
  }
  receipt.stringify(escape_slash=false) + "\n"
}

///|
test "receipt rejects ambiguity noncanonical representation and wrong root" {
  let doc = receipt_for("/model")
  validate_receipt("/model", doc)
  for
    bad in [
      doc + "\n",
      receipt_for("/other"),
      " " + doc,
      doc.replace(old="aaaa", new="AAA0"),
      doc.replace(old="\"schema\":", new="\"extra\":null,\"schema\":"),
      doc.replace(old="\"schema\":", new="\"schema\":null,\"schema\":"),
    ] {
    assert_true(
      (Some(validate_receipt("/model", bad)) catch { _ => None }) is None,
    )
  }
}

///|
async test "inventory and receipt use pinned local files with different scan boundaries" {
  let dir = @fs.tmpdir(prefix="qwen3-admission")
  let root = dir + "/model"
  @fs.mkdir(root)
  @fs.mkdir(root + "/data")
  @fs.write_file(root + "/data/weights", b"abc")
  let file = dir + "/inventory"
  let record = @utf8.encode(
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  data/weights\n",
  )
  @fs.write_file(file, record)
  inventory(root, file, sha256(record))
  let doc = receipt_for(root)
  @fs.write_file(dir + "/receipt", doc)
  let arg = dir + "/receipt#sha256=" + sha256(@utf8.encode(doc))
  admission(root, arg)
  @fs.write_file(root + "/.extra", "unexpected")
  assert_true(
    (Some(inventory(root, file, sha256(record))) catch { _ => None }) is None,
  )
  admission(root, arg)
  assert_true((Some(admission(root, arg + "a")) catch { _ => None }) is None)
  @fs.rmdir(dir, recursive=true)
}

///|
test "token stream requires ordered terminal and reports first divergence" {
  let token = "data: {\"schema\":\"lunaflux.benchmark-token.v1\",\"token_id\":12,\"text\":\"x\"}\n\n"
  let terminal = "data: {\"schema\":\"lunaflux.benchmark-terminal.v1\",\"text\":\"\"}\n\n"
  let done = "data: [DONE]\n"
  let (ids, ok) = stream_tokens(token + terminal + done)
  assert_true(ok && ids == [12])
  assert_true(!stream_tokens(token + terminal).1)
  for
    bad in [
      terminal + terminal,
      terminal + token,
      token + done,
      terminal + done + done,
      "data: {}\n",
    ] {
    assert_true((Some(stream_tokens(bad)) catch { _ => None }) is None)
  }
  assert_eq(divergence([1, 2, 3], [1, 2, 3]), None)
  assert_eq(divergence([1, 2, 30, 4], [1, 2, 3, 4]), Some(2))
  assert_eq(divergence([1, 2], [1, 2, 3]), Some(2))
  assert_true(
    token_summary([1, 2], [1, 2, 3]).get("first_divergence") == Some(Json(2)),
  )
  assert_eq(percentile([1.0, 2.0, 4.0], 0.5), 2.0)
  let (llama, finished) = stream_tokens(
    "data: {\"tokens\":[42,11],\"stop\":true}\n",
    llama=true,
  )
  assert_true(finished && llama == [42, 11])
}

///|
test "Qwen3 plain chat strips previous reasoning and restores final reasoning" {
  let messages : Array[Json] = [
    { "role": "system", "content": "s" },
    { "role": "user", "content": "a" },
    { "role": "assistant", "content": "<think>\nprivate\n</think>\nanswer" },
    { "role": "user", "content": "b" },
    { "role": "assistant", "content": "<think>\ncurrent\n</think>\nnew" },
  ]
  assert_eq(chat(messages), [
    "system\ns", "user\na", "assistant\nanswer", "user\nb", "assistant\n<think>\ncurrent\n</think>\n\nnew",
  ])
  assert_eq(
    render(["user\nhello"]),
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n",
  )
  assert_true(
    (Some(chat([{ "role": "tool", "content": "x" }])) catch { _ => None })
    is None,
  )
}

///|
test "workload exact IDs distinguish corruption, duplicate case IDs and short profiles" {
  let rows = []
  let digest = identity([1, 2, 3])
  assert_eq(digest, sha256(b"[1,2,3]\n"))
  for profile in ["prefill", "decode"] {
    for i in 0..<32 {
      let row : Json = {
        "schema": "lunaflux.qwen3-tokenized-request.v1",
        "case_id": profile + i.to_string(),
        "profile_class": profile,
        "chat_render_sha256": "b".repeat(64),
        "input_token_ids": [1, 2, 3],
        "input_token_ids_sha256": digest,
        "input_tokens": 3,
      }
      rows.push(row.stringify())
    }
  }
  let valid = rows.join("\n")
  workload(valid)
  for
    index, invalid in [
      valid + "\n" + rows[0],
      valid.replace(old=digest, new="0".repeat(64)),
      valid.replace(
        old="\"profile_class\":\"prefill\"",
        new="\"profile_class\":\"other\"",
      ),
      rows[:63].to_owned().join("\n"),
    ] {
    guard (Some(workload(invalid)) catch { _ => None }) is None else {
      fail("accepted bad row case " + index.to_string())
    }
  }
}

///|
async test "historical four-engine descriptor binds profiles endpoints and identities" {
  let doc = @fs.read_file(
    "benchmarks/qwen3_comparison/config/campaign.template.json",
  ).text()
  let parsed = campaign(@json.parse(doc))
  assert_eq(parsed.engines.length(), 4)
  assert_eq(parsed.profiles.length(), 12)
  for
    pair in [
      ("Qwen3-0.6B", "other"),
      ("i128-o128", "i127-o128"),
      ("c32\"", "c33\""),
      ("/benchmark/v1/token-ids", "/v1/responses"),
      ("127.0.0.1:8200", "127.0.0.1:8100"),
      ("\"mode\": \"greedy\"", "\"mode\": \"sample\""),
      ("\"prefix_reuse\": false", "\"prefix_reuse\": true"),
      ("\"ignore_eos\": true", "\"ignore_eos\": false"),
      ("warmup_rounds_per_profile", "unexpected"),
    ] {
    let (before, after) = pair
    let invalid = doc.replace(old=before, new=after)
    guard invalid != doc &&
      (Some(campaign(@json.parse(invalid))) catch { _ => None }) is None else {
      fail("accepted archive drift in " + before)
    }
  }
}

///|
test "exact input shaping keeps seven suffix IDs and rejects short sources" {
  let tokens = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  let row : Json = {
    "case_id": "example",
    "input_token_ids": Json(tokens),
    "input_token_ids_sha256": identity(tokens),
  }
  assert_eq(
    selected_case(row, 8),
    ("example-i8", identity([0, 3, 4, 5, 6, 7, 8, 9]), 8),
  )
  assert_eq(selected_case(row, 0), ("example", identity(tokens), 10))
  assert_true((Some(selected_case(row, 11)) catch { _ => None }) is None)
}

///|
test "verified request requires matching case, count and timing evidence" {
  let profile : Profile = {
    name: "decode-c1",
    input: 1,
    output: 2,
    requests: 1,
    concurrency: 1,
  }
  let timing : Timings = { ttft: [], latency: [], intervals: [], }
  let digest = identity([42])
  let output = identity([9, 7])
  let row : Json = {
    "schema": "lunaflux.qwen3-comparison-request.v1",
    "engine": "lunaflux",
    "profile": "decode-c1",
    "trial_ordinal": 0,
    "request_ordinal": 0,
    "concurrency": 1,
    "input_tokens": 1,
    "output_tokens": 2,
    "input_token_ids_sha256": digest,
    "case_id": "test",
    "output_token_limit": 2,
    "sampling": "greedy",
    "output_count_consistent": true,
    "ok": true,
    "output_token_ids_sha256": output,
    "server_reported_output_tokens": 2,
    "ttft_millis": 1,
    "e2e_millis": 3,
    "inter_token_latency_millis": [2],
    "token_timing_exact": true,
    "stream_chunk_count": 2,
  }
  assert_eq(
    verify_row(row, profile, "lunaflux", 0, 0, ("test", digest, 1), timing),
    output,
  )
  assert_eq(timing.intervals, [2.0])
  assert_true(
    (Some(verify_row(row, profile, "other", 0, 0, ("test", digest, 1), timing)) catch {
      _ => None
    })
    is None,
  )
  assert_true(
    (Some(
      verify_row(row, profile, "lunaflux", 0, 0, ("test", output, 1), timing),
    ) catch {
      _ => None
    })
    is None,
  )
}
