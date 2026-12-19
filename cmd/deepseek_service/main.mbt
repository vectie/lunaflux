///|
fn load_text(
  root : @root.ApprovedRoot,
  path : String,
  files : Map[String, Entry],
) -> @tokenizer.TokenizerSpec raise {
  let digest = files["tokenizer.json"].sha256
  @text.load_checkpoint_tokenizer(
    root,
    path,
    "cake-store/" + digest,
    digest,
    vocabulary_size=129280,
    maximum_tokens=512,
  )
}

///|
async fn main {
  match @env.args() {
    [_, "export", path] => @fs.write_file(path, @decode.source())
    [_, "text", path] => {
      let root = @root.ApprovedRoot::open_absolute(path)
      defer root.close()
      let spec = load_text(root, path, model_files(root))
      let ids = encode(spec, [
        { role: "user", content: "你好，中国的首都是哪里？ 2+3", },
      ])
      println(spec.decode_text(ids[:], special_policy=Preserve))
    }
    [_, "serve", path, r, addr, port, image, digest] => {
      let rank = @string.parse_int(r)
      guard rank == 0 || rank == 1 else { fail("rank") }
      let root = @root.ApprovedRoot::open_absolute(path)
      defer root.close()
      let files = model_files(root)
      let tables = Tables::open(root, files, rank)
      defer (for f in tables.files {
        f.close()
      })
      let text = if rank == 0 {
        Some(load_text(root, path, files))
      } else {
        None
      }
      let cubin = @fs.read_file(image).binary()
      guard @crypto.bytes_to_hex_string(@crypto.sha256(cubin)) == digest else {
        fail("image digest")
      }
      let ctx = @device.open_context(0)
      let stream = ctx.create_stream()
      let gpu : GPU = {
        ctx,
        stream,
        image: ctx.load_module(cubin),
        memory: [],
        buffers: Map([]),
        shapes: Map([]),
        regions: Map([]),
        functions: Map([]),
      }
      defer gpu.close()
      gpu.load(root, files, rank)
      if text is Some(spec) {
        serve(gpu, tables, spec, addr, port)
      } else {
        worker(gpu, tables, port)
      }
    }
    _ => fail("expected export, text or serve")
  }
}
