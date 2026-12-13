///|
/// Row-major BF16 weights, FP32 activations, separate RNE FP32 products and
/// increasing-column FP32 accumulation from +0. No bias or fused multiply-add.
/// Scratch input/output must be disjoint, including exact aliases.
pub fn Instruction::bf16_gemv(
  device : DeviceContract,
  dst : Int32,
  input : Int32,
  weights : UInt64,
  rows : Int32,
  columns : Int32,
  lossless_e14~ : Bool = false,
  context16~ : Bool = false,
  contiguous_weights~ : Bool = false,
  subtile_weights~ : Bool = false,
  paired_e13~ : Bool = false,
  adaptive_weights~ : Bool = false,
) -> Self raise AdapterError {
  scratch(dst, rows)
  if adaptive_weights &&
    (
      paired_e13 ||
      !subtile_weights ||
      weights % 2048UL != 0UL ||
      weights >= 0x7ff00000UL ||
      rows.to_uint64() * columns.to_uint64() * 2UL > 0x7ff00000UL - weights
    ) {
    raise InvalidInstruction
  }
  if paired_e13 && (!subtile_weights || weights % 2048UL != 0UL) {
    raise InvalidInstruction
  }
  if subtile_weights && !contiguous_weights {
    raise InvalidInstruction
  }
  if contiguous_weights && !context16 {
    raise InvalidInstruction
  }
  if context16 && (!lossless_e14 || rows > 4096) {
    raise InvalidInstruction
  }
  scratch(input, columns)
  if columns % 64 != 0 || (dst < input + columns && input < dst + rows) {
    raise InvalidInstruction
  }
  device.check_range(weights, rows.to_uint64() * columns.to_uint64() * 2UL)
  if weights % 128UL != 0UL {
    raise InvalidRange
  }
  if lossless_e14 &&
    (
      weights % 1024UL != 0UL ||
      rows % 64 != 0 ||
      ![1024, 2048, 3072].contains(columns)
    ) {
    raise InvalidInstruction
  }
  {
    words: ReadOnlyArray::from_array([
      4U,
      dst.reinterpret_as_uint(),
      input.reinterpret_as_uint(),
      0U,
      rows.reinterpret_as_uint(),
      columns.reinterpret_as_uint(),
      1U,
      0U,
      weights.to_uint(),
      0U,
      if adaptive_weights {
        8U
      } else if paired_e13 {
        7U
      } else if subtile_weights {
        6U
      } else if contiguous_weights {
        5U
      } else if context16 {
        4U
      } else if lossless_e14 {
        2U
      } else {
        0U
      },
      0U,
      0U,
      0U,
      0U,
      0U,
    ]),
  }
}
