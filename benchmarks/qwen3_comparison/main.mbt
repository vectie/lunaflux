///|
async fn main {
  match @env.args() {
    [_, "review", document, source, raw] =>
      replay(
        campaign(@json.parse(@utf8.decode(pinned(document)))),
        @utf8.decode(pinned(source)),
        raw,
      )
    [_, "declaration", document] => {
      let matrix = campaign(@json.parse(@utf8.decode(pinned(document))))
      println(
        "archived engines=" +
        matrix.engines.length().to_string() +
        " profiles=" +
        matrix.profiles.length().to_string(),
      )
    }
    [_, "corpus", .. options] => corpus(options)
    [_, "workload", file] => workload(@utf8.decode(pinned(file)))
    [_, "template-digest", config] => {
      guard @json.parse(@utf8.decode(read_document(config)))
        is { "chat_template": String(template), .. } else {
        fail("expected template")
      }
      println(sha256(@utf8.encode(template)))
    }
    [_, "quick", url, file, .. options] => quick(url, file, options)
    [_, "stream", engine, file] => {
      guard engine == "lunaflux" || engine == "llama.cpp" else {
        fail("unknown archived stream format")
      }
      let (ids, ok) = stream_tokens(
        @utf8.decode(read_document(file)),
        llama=engine == "llama.cpp",
      )
      guard ok else { fail("incomplete archive") }
      println(Json(ids).stringify())
    }
    [_, "inventory", root, path, digest] => inventory(root, path, digest)
    [_, "admission", root, receipt] => admission(root, receipt)
    _ =>
      fail(
        "usage: qwen3_comparison inventory | admission | declaration | workload | review | corpus | template-digest | stream | quick (see benchmarks/qwen3_comparison/README.md)",
      )
  }
}
