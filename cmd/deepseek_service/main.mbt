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
    maximum_tokens=INPUT_LIMIT,
    maximum_bytes=BODY_LIMIT,
  )
}

///|
async fn main {
  match @env.args() {
    [_, "export", path] => @fs.write_file(path, @decode.source())
    // Preflight a real request without loading the GPU or printing its text.
    [_, "count", path, request] => {
      let root = @root.ApprovedRoot::open_absolute(path)
      defer root.close()
      let spec = load_text(root, path, model_files(root))
      let data = @fs.read_file(request).binary()
      guard data.length() <= BODY_LIMIT else { fail("request too large") }
      let chat = parse_chat(@json.parse(@utf8.decode(data)))
      guard chat.model == MODEL && chat.valid_budget() else {
        fail("model or output limit")
      }
      let ids = encode(spec, chat.messages, plan=tool_plan(chat))
      println(
        "prompt_tokens=\{ids.length()} max_output_tokens=\{chat.budget()} total=\{ids.length()+chat.budget()}",
      )
    }
    [_, "text", path] => {
      let root = @root.ApprovedRoot::open_absolute(path)
      defer root.close()
      let spec = load_text(root, path, model_files(root))
      let ids = encode(spec, [
        {
          role: "user",
          tool_calls: None,
          tool_call_id: None,
          content: "你好，中国的首都是哪里？ 2+3",
        },
      ])
      println(spec.decode_text(ids[:], special_policy=Preserve))
    }
    [_, mode, path, r, addr, port, image, digest] if mode == "serve" ||
      mode == "serve-tp" => {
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
      let width = if mode == "serve-tp" {
        @string.parse_int(@env.get_env_var("LUNAFLUX_PARALLEL").unwrap_or("1"))
      } else {
        1
      }
      guard width > 0 && width <= MAX_LANES else {
        fail("Invalid LUNAFLUX_PARALLEL")
      }
      let pf = prefill_plan(mode == "serve-tp")
      let dec = decode_plan(mode == "serve-tp")
      let gpu : GPU = {
        lanes: [Map([])],
        pf,
        dec,
        tier: None,
        large: FixedArray::make(width, false),
        book: None,
        recovery: recovery_domain(
          files,
          if pf.pack {
            digest + dec.kv_domain() + "/packed-e4/\{pf.pack_code()}"
          } else if pf.fp8 {
            digest + dec.kv_domain() + "/e4"
          } else {
            digest + dec.kv_domain()
          },
          width,
          rank,
        ),
        lane: 0,
        step: @async.Mutex(),
        ingress: { pending: false, },
        prefill: PrefillTurns::new(width),
        share: DecodeShare::new(),
        batch: Batch::new(
          width,
          mode == "serve-tp" &&
          width > 1 &&
          @env.get_env_var("LUNAFLUX_NVME") == Some("1") &&
          @env.get_env_var("LUNAFLUX_PREFILL_PAIR") == Some("1"),
        ),
        split_k: mode == "serve-tp" &&
        @env.get_env_var("LUNAFLUX_TP_SPLIT_K") != Some("0"),
        tp: if mode == "serve-tp" {
          rank
        } else {
          -1
        },
        channel: None,
        ctx,
        stream,
        image: ctx.load_module(cubin),
        memory: [],
        buffers: Map([]),
        bits: Map([]),
        launches: [],
        graphs: Map([]),
        rows: 1,
        token: "",
        shard: "",
        layer_id: 0,
        deferred_mix: None,
        collapsed_next: false,
        roce_wait: false,
        roce_since: 0UL,
        peer_healthy: true,
        regions: Map([]),
        functions: Map([]),
      }
      defer gpu.close()
      // Refuse a previous stride before loading weights or opening the link.
      ignore(
        gpu.image.load_function(@utf8.encode("position_capacity_\{CAPACITY}")),
      )
      let pair = if mode == "serve-tp" {
        // Reject a row-major Markov head before starting the peer or loading weights.
        ignore(gpu.image.load_function(@utf8.encode("markov_tiled_bias_0")))
        Some(@nccl.DirectPair::open())
      } else {
        None
      }
      defer (if pair is Some(p) { p.close() })
      gpu.init_scratch(rank)
      gpu.init_lanes(
        width,
        paged=mode == "serve-tp" &&
          @env.get_env_var("LUNAFLUX_NVME") == Some("1"),
      )
      gpu.init_vision()
      if pair is Some(p) {
        let peer = open_peer(gpu, p, port)
        defer peer.close()
        probe_wire(gpu)
        gpu.load(root, files, rank)
        gpu.pack_prefill()
        gpu.prepare_paired_decode()
        gpu.pack_decode()
        gpu.precapture_decode(rank)
        println(
          "runtime plan lanes=\{width} input=\{INPUT_LIMIT} paged=\{gpu.tier is Some(_)} dense=\{pf.dense_tiles} replay=\{pf.replay}",
        )
        peer.write(b"OK")
        guard peer.read_exactly(2) == b"OK" else { fail("TP load failed") }
        gpu.resume_prefixes(peer)
        if text is Some(spec) {
          gpu.channel = Some(peer)
          if gpu.book is Some(book) {
            let hot = book.hottest()
            if hot > 0 {
              ignore(gpu.verify_chain(hot))
            }
          }
          @async.with_task_group(group => {
            if gpu.tier is Some(_) {
              group.spawn_bg(() => gpu.expire_loop(), no_wait=true)
            }
            group.spawn_bg(() => gpu.roce_idle_loop(), no_wait=true)
            serve(gpu, tables, spec, addr, port)
          })
        } else {
          tp_worker(gpu, tables, peer)
        }
      } else {
        gpu.load(root, files, rank)
        if text is Some(spec) {
          serve(gpu, tables, spec, addr, port)
        } else {
          worker(gpu, tables, port)
        }
      }
    }
    _ => fail("expected export, count, text, serve or serve-tp")
  }
}
