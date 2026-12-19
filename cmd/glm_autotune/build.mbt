///|
fn hash(inputs : ArrayView[String]) -> String {
  let h = @digest.CanonicalSha256::new()
  for s in inputs {
    let b = @utf8.encode(s)
    ignore(h.update_u64_le(b.length().to_uint64()))
    ignore(h.update_bytes(b))
  }
  h.finalize_hex()
}

///|
async fn output(tool : String, args : Array[String]) -> String {
  let r = @shell.Cmd(tool, args).output()
  errdefer eprintln(r.stderr())
  r.check()
  r.stdout().trim().to_owned()
}

///|
async fn file_hash(path : String) -> String {
  let line = output("sha256sum", [path])
  guard line.length() >= 64 else { fail("empty digest") }
  line[:64].to_owned()
}

///|
/// One writer per offline workspace. An interrupted or corrupted entry
/// cannot be reused. Key the link by actual object bytes.
async fn artifact(
  nvcc : String,
  flags : Array[String],
  path : String,
) -> (String, Bool) {
  let seal = path + ".sha256"
  if @fs.exists(seal) && @fs.exists(path) {
    let digest = file_hash(path)
    if digest == @fs.read_file(seal).text() {
      return (digest, true)
    }
  }
  @shell.Cmd(nvcc, flags + ["-o", path + ".partial"], stderr=Inherit).run()
  let digest = file_hash(path + ".partial")
  @fs.rename(path + ".partial", path, replace=true)
  @fs.write_file(seal, digest)
  (digest, false)
}

///|
/// The same two rank sources are exported separately; a shared cubin is
/// permitted only when the complete byte streams are equal. This command is
/// deliberately limited to the paired, three-row BF16 contract.
async fn build(
  plan : @tp.Plan,
  dir : String,
  cache : String,
  nvcc : String,
  portable_object~ : Bool = false,
) -> Json {
  let config = @json.parse(@fs.read_file(dir + "/plan.json").text())
  guard config
    is {
      "expert_transport": "bf16-mma",
      "moe_reduction": "local-combined-f32",
      "verification": {
        "method": "mtp",
        "maximum_rows": 3,
        "dynamic": true,
        "conditional_depth": true,
        "pooled_depth": true,
        "retain_first": true,
        ..
      },
      ..
    } else {
    fail("incompatible numeric or MTP policy")
  }
  let shared = file_hash(dir + "/rank0.cu")
  guard shared == file_hash(dir + "/rank1.cu") else {
    fail("asymmetric TP2 sources")
  }
  let parts = @tp.regions(@fs.read_file(dir + "/rank0.cu").text())
  @fs.mkdir(cache, recursive=true, allow_exist=true)
  let tools = output(nvcc, ["--version"]) + file_hash(nvcc)
  // The loader consumes a device-specific cubin. Reproduce older object
  // builds on request. They also emit virtual targets never used here.
  let target_arch = if portable_object {
    "-arch=sm_121a"
  } else {
    "-gencode=arch=compute_121a,code=sm_121a"
  }
  let common = ["-O3", "-lineinfo", "-std=c++17", target_arch]
  let receipts : Array[Json] = []
  let objects = []
  let content = []
  for (part, kind) in [("body", @tp.Body), ("dsa", @tp.Dsa), ("kda", @tp.Kda)] {
    let source = parts[part]
    let flags = common + plan.defines(kind)
    let input = cache + "/" + hash([source]) + ".cu"
    @fs.write_file(input, source)
    // Include the device headers and preprocessor expansion in the key.
    let pre = input + ".ii"
    @shell.Cmd(nvcc, flags + ["-E", input, "-o", pre], stderr=Inherit).run()
    let key = hash(["dc", tools, source, file_hash(pre)] + flags)
    let obj = cache + "/" + key + ".o"
    let (digest, hit) = artifact(nvcc, flags + ["-dc", input], obj)
    receipts.push({
      "unit": part,
      "key": key,
      "object": digest,
      "hit": hit,
      "flags": ToJson::to_json(flags),
    })
    objects.push(obj)
    content.push(digest)
  }
  let key = hash(["dlink", tools] + common + content)
  let target = cache + "/" + key + ".cubin"
  let (digest, hit) = artifact(
    nvcc,
    common + ["-dlink", "--cubin"] + objects,
    target,
  )
  {
    "plan": plan.name(),
    "source": shared,
    "toolchain": tools,
    "regions": ToJson::to_json(receipts),
    "link": key,
    "link_hit": hit,
    "path": target,
    "sha256": digest,
  }
}
