///|
/// Optional SWG1 instruction. The launch adapter must verify CSR 0x2a4 is
/// 0x53574731 before installing this program. Multiplication is separately
/// rounded at every stage; this is not a contracted FMA or native BF16 SiLU.
pub fn Instruction::fused_swiglu(
  dst : Int32,
  gate : Int32,
  up : Int32,
  count : Int32,
) -> Self raise AdapterError {
  scratch(dst, count)
  scratch(gate, count)
  scratch(up, count)
  no_partial_alias(dst, gate, count)
  no_partial_alias(dst, up, count)
  fields(13U, dst, gate, up, count, flags=1U)
}
