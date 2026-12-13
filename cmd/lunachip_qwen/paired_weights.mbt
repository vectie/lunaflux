///|
// Source admission belongs to preparation, once before all position plans.
fn Source::prepare_paired_weights(self : Self) -> @qwen.PairedWeightPlan raise {
  let groups : Array[@qwen.PairedWeightGroup] = []
  for t in self.transfers {
    let dimensions = self.layout.dimensions(t.ordinal).unwrap()
    if dimensions.length() != 2 {
      continue
    }
    let rows = dimensions[0].to_int()
    let columns = dimensions[1].to_int()
    let mut first = 0
    while first < rows {
      let descriptor = (rows - first).min(4096)
      let group = @qwen.context16_group_rows(descriptor)
      for i in 0..<(descriptor / group) {
        let offset = (first + i * group).to_int64() * columns.to_int64() * 2L
        let raw = read_range(
          self.file,
          self.payload + t.source_offset + offset,
          group * columns * 2,
        )
        let encoding = @qwen.admit_paired_group(raw[:], group, columns)
        groups.push(
          @qwen.PairedWeightGroup::new(
            t.destination.address + offset.reinterpret_as_uint64(),
            group,
            columns,
            encoding,
          ),
        )
      }
      first += descriptor
    }
  }
  @qwen.PairedWeightPlan::new(groups[:])
}

///|
fn Source::prepare_adaptive_weights(
  self : Self,
  dual_vector~ : Bool = false,
  stream512~ : Bool = false,
) -> @qwen.AdaptiveWeightPlan raise {
  let groups : Array[@qwen.AdaptiveWeightGroup] = []
  for t in self.transfers {
    let dimensions = self.layout.dimensions(t.ordinal).unwrap()
    if dimensions.length() != 2 {
      continue
    }
    let rows = dimensions[0].to_int()
    let columns = dimensions[1].to_int()
    let mut first = 0
    while first < rows {
      let descriptor = (rows - first).min(4096)
      let group = if dual_vector {
        @qwen.dual_vector_group_rows(descriptor)
      } else {
        @qwen.context16_group_rows(descriptor)
      }
      for i in 0..<(descriptor / group) {
        let offset = (first + i * group).to_int64() * columns.to_int64() * 2L
        let raw = read_range(
          self.file,
          self.payload + t.source_offset + offset,
          group * columns * 2,
        )
        groups.push(
          @qwen.AdaptiveWeightGroup::new(
            t.destination.address + offset.reinterpret_as_uint64(),
            group,
            columns,
            raw[:],
          ),
        )
      }
      first += descriptor
    }
  }
  @qwen.AdaptiveWeightPlan::new(groups[:], dual_vector~, stream512~)
}
