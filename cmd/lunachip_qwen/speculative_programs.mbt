///|
priv struct TripleRun {
  plans : Array[@qwen.TripleVectorDecode]
  launches : Array[Array[ResidentProgram]]
}

///|
/// Startup only. Each group follows the previous group of chains in the same bounded
/// resident workspace. Their identity is included before DDR publication.
async fn Jtag::upload_verification_programs(
  self : Self,
  source : Source,
  streams : Array[@device.PreparedProgram],
  filename : String,
  singles : Array[Array[ResidentProgram]],
  output : String,
  reuse~ : Bool,
) -> Array[Array[ResidentProgram]] {
  let last = singles.last().unwrap().last().unwrap()
  let mut address = last.address + last.count.to_uint64() * 64UL
  let workspace = source.layout.workspace()
  let result : Array[Array[ResidentProgram]] = []
  for p in streams {
    let chunks : Array[ResidentProgram] = []
    for c in 0..<p.chunk_count() {
      let bytes = p.chunk(c).unwrap()
      assert_true(
        address + bytes.length().to_uint64() <=
        workspace.address + workspace.bytes,
        msg="DUV1 resident programs exceed workspace",
      )
      if !reuse {
        self.write(address, bytes)
      }
      chunks.push({ address, count: bytes.length() / 64, })
      address += bytes.length().to_uint64()
    }
    result.push(speculative_chains(chunks))
  }
  @fs.write_file(
    output + "/" + filename,
    Json(result).stringify(indent=2),
    create_mode=CreateNew,
  )
  result
}
