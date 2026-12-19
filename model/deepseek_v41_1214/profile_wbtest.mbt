///|
test "actual TP2 format, span, length, endian order and 64-bit offsets" {
  let data = b"DSV1EN41\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xcc\xb6\x71\x0b\x00\x00\x00\x00\x18\x78\xe3\x16\x00\x00\x00\x00\x08\x01\x00\x00\x00\x00\x00\x00"
  let size = 4096L + 192001740L * 264L
  check_table(data, layer=1, lo=0, hi=192001740, total=384006168, size~)
  try
    check_table(
      data,
      layer=1,
      lo=192001740,
      hi=384006168,
      total=384006168,
      size~,
    )
  catch {
    _ => ()
  } noraise {
    _ => fail("unexpected acceptance")
  }
  try
    check_table(
      data,
      layer=1,
      lo=0,
      hi=192001740,
      total=384006168,
      size=size - 1L,
    )
  catch {
    _ => ()
  } noraise {
    _ => fail("unexpected acceptance")
  }
  try
    check_table(data, layer=14, lo=0, hi=192001740, total=384006168, size~)
  catch {
    _ => ()
  } noraise {
    _ => fail("unexpected acceptance")
  }
  try
    check_table(b"", layer=1, lo=0, hi=192001740, total=384006168, size~)
  catch {
    _ => ()
  } noraise {
    _ => fail("unexpected acceptance")
  }
}

///|
test "keep the older FP8 profile outside the 1214 path" {
  try parse(b"{\"model_type\":\"deepseek_v4\",\"hidden_size\":4096}") catch {
    _ => ()
  } noraise {
    _ => fail("unexpected acceptance")
  }
  try parse(b"{\"text_config\":{},\"text_config\":{}}") catch {
    _ => ()
  } noraise {
    _ => fail("unexpected acceptance")
  }
}

///|
test "Engram E4M3 blocks use separate trailing UE8M0 scales" {
  let valid = Bytes::makei(264, i => {
    if i < 256 {
      b'\x38'
    } else {
      (127 + i - 256).to_byte()
    }
  })
  let values = decode_row(valid)
  assert_eq(values.length(), 256)
  assert_eq(values[0], 1.0F)
  assert_eq(values[31], 1.0F)
  assert_eq(values[32], 2.0F)
  assert_eq(values[255], 128.0F)
  for
    invalid in [
      b"",
      Bytes::makei(264, i => if i == 0 { b'\x7f' } else { valid[i] }),
      Bytes::makei(264, i => if i == 263 { b'\xff' } else { valid[i] }),
    ] {
    try decode_row(invalid) catch {
      _ => ()
    } noraise {
      _ => fail("accepted a corrupt row")
    }
  }
}

///|
test "Engram heads hash the latest contiguous token suffix with mapped padding" {
  let p : Profile = {
    hidden_size: 5120,
    vocab_size: 4,
    num_hidden_layers: 40,
    n_routed_experts: 384,
    num_experts_per_tok: 6,
    moe_intermediate_size: 2304,
    engram_layer_ids: [1],
    engram_num_embeddings: [24 * 7],
    engram_compressed_vocab_size: 4,
    engram_n_heads: 8,
    engram_max_ngram_size: 4,
    engram_pad_token_id: 2,
  }
  let data = Bytes::makei(96 + 232 + 16, i => {
    if i >= 328 {
      if i % 4 == 0 {
        ((i - 328) / 4).to_byte()
      } else {
        b'\x00'
      }
    } else if i >= 232 && i % 4 == 0 {
      ((i - 232) / 4 * 7).to_byte()
    } else if i >= 136 && i % 4 == 0 {
      b'\x07'
    } else if i >= 104 && i < 136 && i % 8 == 0 {
      (1 << ((i - 104) / 8)).to_byte()
    } else {
      b'\x00'
    }
  })
  let padded = p.engram_rows(data, 0, [1][:])
  let normal = p.engram_rows(data, 0, [3, 0, 2, 1][:])
  assert_eq(padded[0], 5)
  assert_eq(padded[8], 8 * 7 + 13 % 7)
  assert_eq(padded[23], 23 * 7 + 29 % 7)
  assert_eq(normal[23], padded[23])
  assert_eq(normal[8], 8 * 7 + 5)
  assert_eq(normal, p.engram_rows(data, 0, [1, 3, 0, 2, 1][:]))
  for history in [[], [-1], [4]] {
    try p.engram_rows(data, 0, history[:]) catch {
      _ => ()
    } noraise {
      _ => fail("accepted invalid history")
    }
  }
}
