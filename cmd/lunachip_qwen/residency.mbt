///|
// The final 64 KiB is outside the admitted layout. Keep two SHA-256 digests
// here. The reset-sensitive CSR at 0x29c ties the record to live DDR.
let record_address : UInt64 = 0x7fff0000UL

///|
priv struct ResidentIdentity {
  weights : Bytes
  programs : Bytes
  checkpoint : String
  source_stamp : @approved.ApprovedFileStamp
}

///|
fn resident_identity(
  source : Source,
  plans : Array[@qwen.DecodeStep],
  pairs~ : Array[@qwen.DualVectorDecode]? = None,
  triples~ : Array[@qwen.TripleVectorDecode]? = None,
) -> ResidentIdentity raise {
  let hash = @crypto.SHA256::new()
  let stamp = source.file.stamp()
  let mut offset = 0L
  while offset < stamp.byte_count() {
    let n = (stamp.byte_count() - offset).min(1048576L).to_int()
    hash.update(read_range(source.file, offset, n))
    offset += n.to_int64()
  }
  assert_true(source.file.stamp() == stamp)
  let digest = hash.finalize()
  let weights = @crypto.SHA256::new()
  weights.update(b"LunaFlux PBlaze3 BF16 weights and expanded FP32 norms v1")
  if plans[0].adaptive_weight_plan() is Some(plan) {
    assert_true(
      adaptive_resident_map_available(plan.metadata()),
      msg="adaptive weight metadata overlaps the resident digest record",
    )
    weights.update(@utf8.encode(plan.layout_identity()))
    weights.update(@utf8.encode(plan.to_json().stringify()))
  } else if plans[0].paired_weight_plan() is Some(plan) {
    weights.update(b"e13-e14-context16-k256-subtile64/v1")
    weights.update(@utf8.encode(plan.to_json().stringify()))
  } else if plans[0].uses_subtile_weights() {
    weights.update(b"e14-context16-k256-subtile64/v1")
  } else if plans[0].uses_contiguous_weights() {
    weights.update(b"e14-context16-k256-contiguous/v1")
  } else if plans[0].uses_context16() {
    weights.update(b"e14-context16-k256-pair-half/v1")
  } else if plans[0].uses_lossless_e14() {
    weights.update(b"e14-80-143-slot1024/v1")
  }
  weights.update(digest)
  for t in source.transfers {
    for
      v in [
        t.source_offset.reinterpret_as_uint64(),
        t.source_bytes.reinterpret_as_uint64(),
        t.destination.address,
        match t.expanded_norm {
          Some(r) => r.address
          None => 0UL
        },
      ] {
      weights.update(words_bytes([v.to_uint(), (v >> 32).to_uint()]))
    }
  }
  let program = @crypto.SHA256::new()
  program.update(b"LunaFlux packed resident program v1")
  if plans[0].adaptive_weight_plan() is Some(plan) && plan.uses_stream512() {
    program.update(b"S512 128-slot request geometry/v1")
  }
  let workspace = source.layout.workspace()
  assert_true(
    source.layout.reserve().address + source.layout.reserve().bytes <=
    record_address,
  )
  program.update(
    words_bytes([
      workspace.address.to_uint(),
      plans.length().reinterpret_as_uint(),
    ]),
  )
  for plan in plans {
    program.update(words_bytes([plan.program_count().reinterpret_as_uint()]))
    for layer in 0..<plan.program_count() {
      let p = plan.program(layer).unwrap()
      program.update(words_bytes([p.chunk_count().reinterpret_as_uint()]))
      for c in 0..<p.chunk_count() {
        let bytes = p.chunk(c).unwrap()
        program.update(words_bytes([bytes.length().reinterpret_as_uint()]))
        program.update(bytes)
      }
    }
  }
  if pairs is Some(pairs) {
    program.update(b"DUV1 appended pair chains, context-bit15, dual-argmax/v1")
    if pairs[0].uses_shared_load() {
      program.update(b"SLD1 shared FP32 LOAD and context-local scheduling/v1")
    }
    if pairs[0].uses_gemv_rows2() {
      program.update(
        b"G2R1 independent scratch FP32 rows, ordered accumulation/v1",
      )
    }
    program.update(words_bytes([pairs.length().reinterpret_as_uint()]))
    for pair in pairs {
      let p = pair.program()
      program.update(words_bytes([p.chunk_count().reinterpret_as_uint()]))
      for c in 0..<p.chunk_count() {
        let bytes = p.chunk(c).unwrap()
        program.update(words_bytes([bytes.length().reinterpret_as_uint()]))
        program.update(bytes)
      }
    }
  }
  if triples is Some(triples) {
    program.update(
      b"TV31 appended three-position S512 chains, three observers/v1",
    )
    program.update(words_bytes([triples.length().reinterpret_as_uint()]))
    for item in triples {
      let p = item.program()
      program.update(words_bytes([p.chunk_count().reinterpret_as_uint()]))
      for c in 0..<p.chunk_count() {
        let bytes = p.chunk(c).unwrap()
        program.update(words_bytes([bytes.length().reinterpret_as_uint()]))
        program.update(bytes)
      }
    }
  }
  {
    weights: Bytes::from_array(weights.finalize()[:]),
    programs: Bytes::from_array(program.finalize()[:]),
    checkpoint: @crypto.bytes_to_hex_string(digest),
    source_stamp: stamp,
  }
}

///|
async fn Jtag::resident_matches(
  self : Self,
  id : ResidentIdentity,
) -> (Bool, Bool) {
  assert_eq(
    self.request("DIGEST"),
    id.checkpoint,
    msg="bridge checkpoint payload differs",
  )
  if self.word(0x8010029cUL) != 1U {
    return (false, false)
  }
  let weights = self.read(record_address, 32) == id.weights
  (weights, weights && self.read(record_address + 32UL, 32) == id.programs)
}
