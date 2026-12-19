///|
#derive(FromJson)
priv struct Entry {
  path : String
  size : Int64
  sha256 : String
}

///|
#derive(FromJson)
priv struct Source {
  schema_version : String
  model_id : String
  observed_revision : String
  files : Array[Entry]
}

///|
fn read(root : @fs.ApprovedRoot, name : String, limit : Int64) -> Bytes raise {
  let f = root.open_file(@fs.ApprovedRelativeLocator::new(name))
  defer f.close()
  f.read_immutable_snapshot(maximum_bytes=limit)
}

///|
fn prefix(file : @fs.ApprovedFile, at : Int64, length : Int32) -> Bytes raise {
  let buf = FixedArray::make(length, b'\x00')
  file.read_exactly_at(
    buf,
    destination_offset=0,
    byte_count=length,
    position=at,
  )
  Bytes::from_array(buf[:])
}

///|
fn hex(b : Bytes) -> String {
  @crypto.bytes_to_hex_string(@crypto.sha256(b))
}

///|
/// Caller supplies an already verified source manifest, independently from
/// the content store. A ready marker alone cannot authenticate model bytes.
fn open_source(
  manifest : Bytes,
  store : @fs.ApprovedRoot,
  cake : Bool,
) -> Map[String, Entry] raise {
  let doc : Source = @json.from_json(
    @json_guard.parse_bounded(@utf8.decode(manifest), max_depth=16),
  )
  guard doc.schema_version == "lunanexa.modelsource.verified.v1" &&
    doc.model_id == "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw" &&
    !doc.observed_revision.is_empty() else {
    fail("wrong model source")
  }
  let files = Map([])
  let ordered = StringBuilder()
  for f in doc.files {
    guard f.size > 0L && !files.contains(f.path) else {
      fail("invalid source entry")
    }
    ignore(@fs.ApprovedRelativeLocator::new(f.path))
    ignore(@st.StreamingSafetensorsFileDigest::from_sha256(f.sha256))
    ordered.write_string("\{f.sha256}/\{f.size}\n")
    files[f.path] = f
  }
  if cake {
    let id = hex(@utf8.encode(ordered.to_string()))
    guard read(store, id + ".ready", 64L) == @utf8.encode(id) else {
      fail("LunaCake publication missing")
    }
  }
  files
}

///|
fn metadata(
  store : @fs.ApprovedRoot,
  files : Map[String, Entry],
  cake : Bool,
  key : String,
  limit : Int64,
) -> Bytes raise {
  guard files.get(key) is Some(f) else { fail("missing source metadata") }
  let b = read(store, if cake { f.sha256 } else { key }, limit)
  guard b.length().to_int64() == f.size && hex(b) == f.sha256 else {
    fail("modified model metadata")
  }
  b
}

///|
fn main {
  prepare() catch {
    error => {
      println("1214 preparation failed: \{error}")
      @env.exit(1)
    }
  }
}

///|
fn prepare() -> Unit raise {
  guard @env.args() is [_, mode, source, weights, assets, .. rest] &&
    (mode == "map" || mode == "headers" || mode == "cake") else {
    fail(
      "deepseek_1214_prepare map|headers|cake MANIFEST_DIR WEIGHTS_OR_STORE ASSETS [ENGRAM_DIR RANK]",
    )
  }
  let manifest = @fs.ApprovedRoot::open_absolute(source)
  defer manifest.close()
  let data = @fs.ApprovedRoot::open_absolute(weights)
  defer data.close()
  let maps = @fs.ApprovedRoot::open_absolute(assets)
  defer maps.close()
  let cake = mode == "cake"
  let files = open_source(
    read(manifest, "lunanexa-source-manifest.json", 16777216L),
    data,
    cake,
  )
  let config = metadata(data, files, cake, "config.json", 1048576L)
  let profile = @model.parse(config)
  let tokenizer = metadata(data, files, cake, "tokenizer.json", 67108864L)
  let lookup = read(maps, "engram-token-map.bin", 4194304L)
  let split = profile.check_map(
    lookup,
    Bytes::from_array(@crypto.sha256(tokenizer)[:]),
    Bytes::from_array(@crypto.sha256(config)[:]),
  )
  println(
    "DeepSeek-V4.1-1214 EXL3 layers=\{profile.num_hidden_layers} hidden=\{profile.hidden_size} vocabulary=\{profile.vocab_size} splits=\{split[0]},\{split[1]} map=\{hex(lookup)}",
  )
  if rest is [engram, rank] && (rank == "0" || rank == "1") {
    let root = @fs.ApprovedRoot::open_absolute(engram)
    defer root.close()
    let mut size = 0L
    for i, layer in profile.engram_layer_ids {
      let total = profile.engram_num_embeddings[i]
      let (lo, hi) = if rank == "0" { (0, split[i]) } else { (split[i], total) }
      let file = root.open_file(
        @fs.ApprovedRelativeLocator::new("engram-l\{layer}-r\{rank}of2.bin"),
      )
      defer file.close()
      let bytes = file.stamp().byte_count()
      @model.check_table(
        prefix(file, 0L, 48),
        layer~,
        lo~,
        hi~,
        total~,
        size=bytes,
      )
      sample_table(profile, lookup, file, i, lo, hi)
      size += bytes
    }
    let plan = @plans.ExternalEngramPlan::deepseek_v41_flash_1214(
      rank=if rank == "0" { 0 } else { 1 },
      shard_bytes_per_rank=size,
    )
    println(
      "engram rank=\{plan.rank()} bytes=\{plan.shard_bytes_per_rank()} tables=\{plan.layers().length()}",
    )
  } else if rest.length() != 0 || mode != "map" {
    fail("supply the two local Engram tables and rank 0 or 1")
  }
  if mode != "map" {
    let index = metadata(
      data, files, cake, "model.safetensors.index.json", 33554432L,
    )
    inspect(
      profile,
      data,
      files,
      cake,
      @json_guard.parse_bounded(@utf8.decode(index), max_depth=16),
    )
  }
  println("offline metadata check only")
}
