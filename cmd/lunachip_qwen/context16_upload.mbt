///|
// Cold preparation only. Read each group once from the original checkpoint,
// pack once, and upload disjoint bounded chunks. No packing in token timing.
async fn Jtag::upload_context16(
  self : Self,
  source : Source,
  ordinal : Int32,
  source_offset : Int64,
  destination : UInt64,
  rows : Int32,
  columns : Int32,
  verify~ : Bool,
  contiguous~ : Bool = false,
  subtile~ : Bool = false,
  paired_weights~ : @qwen.PairedWeightPlan? = None,
  adaptive_weights~ : @qwen.AdaptiveWeightPlan? = None,
) -> Int64 {
  let mut first = 0
  while first < rows {
    let descriptor_rows = (rows - first).min(4096)
    let group = if adaptive_weights is Some(plan) {
      plan.group_rows(descriptor_rows)
    } else {
      @qwen.context16_group_rows(descriptor_rows)
    }
    for g in 0..<(descriptor_rows / group) {
      let offset = (first + g * group).to_int64() * columns.to_int64() * 2L
      let raw = read_range(
        source.file,
        source.payload + source_offset + offset,
        group * columns * 2,
      )
      let packed = if adaptive_weights is Some(plan) {
        plan.pack(
          destination + offset.reinterpret_as_uint64(),
          group,
          columns,
          raw[:],
        )
      } else if paired_weights is Some(plan) {
        let encoding = plan.encoding(
          destination + offset.reinterpret_as_uint64(),
          group,
          columns,
        )
        @qwen.pack_paired_group(raw[:], group, columns, encoding)
      } else {
        @qwen.pack_context16_group(
          raw[:],
          group,
          columns,
          contiguous~,
          subtile~,
        )
      }
      let mut part = 0
      while part < packed.length() {
        let count = (packed.length() - part).min(1048576)
        let chunk = Bytes::from_array(packed[part:part + count].to_array()[:])
        let address = destination +
          offset.reinterpret_as_uint64() +
          part.to_uint64()
        self.write(address, chunk)
        if verify {
          assert_eq(
            self.read(address, count),
            chunk,
            msg="E142 physical readback",
          )
        }
        part += count
      }
    }
    first += descriptor_rows
  }
  println("E142 tensor \{ordinal}: packed/uploaded \{rows} x \{columns}")
  rows.to_int64() * columns.to_int64() * 2L
}
