///|
fn inspect(
  profile : @model.Profile,
  root : @fs.ApprovedRoot,
  files : Map[String, Entry],
  cake : Bool,
  index : Json,
) -> Unit raise {
  let inputs = []
  let names = []
  for name, f in files {
    if name.has_suffix(".safetensors") {
      let locator = @fs.ApprovedRelativeLocator::new(
        if cake {
          f.sha256
        } else {
          name
        },
      )
      inputs.push(
        @st.StreamingSafetensorsShardInput::new(
          locator~,
          expected_digest=@st.StreamingSafetensorsFileDigest::from_sha256(
            f.sha256,
          ),
        ),
      )
      names.push(name)
    }
  }
  let limits = @st.StreamingSafetensorsLimits::new(
    maximum_shards=512,
    maximum_file_bytes=17179869184L,
    maximum_header_bytes=33554432,
    maximum_tensors_per_shard=500000,
    maximum_total_tensors=500000,
    maximum_rank=8,
    maximum_name_bytes=512,
    maximum_dtype_specs=5,
    maximum_copy_requests=1,
    maximum_copy_bytes=4L,
  )
  let dtype_specs = [
    @st.StreamingSafetensorsDTypeSpec::bfloat16(),
    @st.StreamingSafetensorsDTypeSpec::float32(),
    @st.StreamingSafetensorsDTypeSpec::opaque_fixed_width(
      "I16",
      bytes_per_element=2L,
    ),
    @st.StreamingSafetensorsDTypeSpec::opaque_fixed_width(
      "F16",
      bytes_per_element=2L,
    ),
    @st.StreamingSafetensorsDTypeSpec::opaque_fixed_width(
      "I32",
      bytes_per_element=4L,
    ),
  ]
  let headers = @st.inspect_shards(
    root,
    inputs[:],
    limits~,
    dtype_specs=dtype_specs[:],
  )
  for i, name in names {
    guard headers.shard(i).unwrap().file_byte_count() == files[name].size else {
      fail("shard length mismatch")
    }
  }
  let inventory = profile.bind(headers, names, index)
  let groups : Array[Array[Int64]] = Array::makei(inputs.length(), _ => [])
  let histogram : Map[Int32, Int32] = Map([])
  for _, p in inventory.projections {
    groups[p.marker.file].push(p.marker.at)
    histogram[p.words] = histogram.get(p.words).unwrap_or(0) + 1
  }
  // Sparse reads of thousands of markers are reserved for the local NVMe
  // store. The shared origin needs only sequential reads of each header.
  if cake {
    for i, offsets in groups {
      let file = root.open_file(inputs[i].locator())
      defer file.close()
      offsets.sort()
      for at in offsets {
        guard prefix(file, at, 4) == b"\x2d\xd1\xdc\x83" else {
          fail("EXL3 mul1 marker mismatch")
        }
      }
    }
  }
  println(
    "files=\{names.length()} tensors=\{inventory.tensors.length()} payload_bytes=\{inventory.payload} mul1_groups=\{inventory.projections.length()} markers_checked=\{cake}",
  )
  println(
    "decoder_expert_packed_bytes_per_rank=\{inventory.expert_bytes_per_rank}",
  )
  for words, count in histogram {
    println("bits_per_weight=\{words.to_double()/16.0} groups=\{count}")
  }
}
