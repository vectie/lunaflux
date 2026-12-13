///|
fn paired_operations(plan : @transfer.DecodeStep) -> Array[Array[UInt32]] {
  let out : Array[Array[UInt32]] = []
  for p in 0..<plan.program_count() {
    let program = plan.program(p).unwrap()
    for c in 0..<program.chunk_count() {
      let bytes = program.chunk(c).unwrap()
      for i in 0..<(bytes.length() / 64) {
        if word(bytes, i * 16) == 0U {
          continue
        }
        out.push(Array::makei(16, f => word(bytes, i * 16 + f)))
      }
    }
  }
  out
}

///|
test "paired encoding splits complete Qwen matrices without reordering or rereading any weight" {
  let device = @device.parse_contract(contract_text())
  let layout = @layout.prepare(
    device,
    metadata(),
    context=4,
    align_matrices_2k=true,
  )
  let groups : Array[@transfer.PairedWeightGroup] = []
  for ordinal in 0..<layout.weight_count() {
    let shape = layout.dimensions(ordinal).unwrap()
    if shape.length() != 2 {
      continue
    }
    let region = layout.weight(ordinal).unwrap()
    assert_eq(region.address % 2048UL, 0UL)
    let rows = shape[0].to_int()
    let columns = shape[1].to_int()
    let mut first = 0
    while first < rows {
      let count = (rows - first).min(4096)
      let group = @transfer.context16_group_rows(count)
      for g in 0..<(count / group) {
        groups.push(
          @transfer.PairedWeightGroup::new(
            region.address +
            (first + g * group).to_uint64() * columns.to_uint64() * 2UL,
            group,
            columns,
            if groups.length() % 3 == 0 {
              E14
            } else {
              E13
            },
          ),
        )
      }
      first += count
    }
  }
  let encoding = @transfer.PairedWeightPlan::new(groups[:])
  for position in [0, 3] {
    let a = @transfer.prepare_decode_step(
      device,
      layout,
      position,
      resident=true,
      fused_swiglu=true,
      lossless_e14=true,
      context16=true,
      contiguous_weights=true,
      subtile_weights=true,
    )
    let b = @transfer.prepare_decode_step(
      device,
      layout,
      position,
      resident=true,
      fused_swiglu=true,
      lossless_e14=true,
      context16=true,
      contiguous_weights=true,
      subtile_weights=true,
      paired_weights=Some(encoding),
    )
    assert_eq(a.constants(), b.constants())
    let original = paired_operations(a)
    let changed = paired_operations(b)
    let mut at = 0
    let mut logical = 0UL
    let mut physical = 0UL
    let mut merged = 0
    for op in original {
      if op[0] != 4U {
        assert_eq(changed[at], op)
        at += 1
        continue
      }
      let mut row = 0U
      while row < op[4] {
        let sub = changed[at]
        at += 1
        assert_eq(sub[0], 4U)
        assert_eq(sub[1], op[1] + row)
        assert_eq(sub[8], op[8] + row * op[5] * 2U)
        assert_true(sub[4] > 0U && sub[4] <= 2048U && sub[4] + row <= op[4])
        for i in 0..<16 {
          if [1, 4, 8, 10].contains(i) {
            continue
          }
          assert_eq(sub[i], op[i])
        }
        let group_rows = @transfer.context16_group_rows(
          sub[4].reinterpret_as_int(),
        )
        if sub[4] > 1024U {
          assert_eq(sub[4], 2048U)
          assert_eq(group_rows, 1024)
          assert_eq(sub[10], 7U)
          merged += 1
        }
        for g in 0..<(sub[4].reinterpret_as_int() / group_rows) {
          let selected = encoding.encoding(
            sub[8].to_uint64() +
            g.to_uint64() * group_rows.to_uint64() * sub[5].to_uint64() * 2UL,
            group_rows,
            sub[5].reinterpret_as_int(),
          )
          assert_eq(sub[10], if selected == E13 { 7U } else { 6U })
          logical += group_rows.to_uint64() * sub[5].to_uint64() * 2UL
          physical += group_rows.to_uint64() *
            sub[5].to_uint64() *
            (if selected == E13 { 13UL } else { 14UL }) /
            8UL
        }
        row += sub[4]
      }
    }
    assert_eq(at, changed.length())
    assert_eq(logical, 1191968768UL)
    assert_eq(physical, encoding.physical_bytes())
    assert_true(merged > 0)
    assert_true(b.paired_weight_plan() is Some(_))
    assert_true(a.paired_weight_plan() is None)
    println(
      "PAIRED_E13_COMPLETE_PLAN_EXACT_ORDER_UNIQUE_WEIGHTS_PASS position=\{position}",
    )
  }
}
