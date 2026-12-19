///|
/// Shared layout identity binding KDA weight preparation (`*_pack`) to its
/// consumer kernel so mismatched banks are unrepresentable.
#derive(Debug, Eq)
pub(all) enum KdaWeightLayout {
  K32ColMajor4
  /// Decode-first 128-bit coalesced layout: 8 contiguous BF16s (uint4) per lane
  /// across `live <= 8` narrow decode rows, eliminating strided 32-bit loads.
  NarrowVec128
}

///|
/// Decode specialization for KDA output projection. Replaces `#ifdef LF_FIXED_TRIPLE`,
/// `#ifdef LF_PAIR_DECODE`, and `#ifdef LF_PAIR_FP32`.
#derive(Debug, Eq)
pub(all) enum KdaDecodeLowering {
  SingleRowOnly
  PairedDynamic(Bool)
  FixedTriple(Bool)
}

///|
/// Coupled lowering specification for KDA recurrent output projection and
/// optional fused conv+delta step.
#derive(Debug, Eq)
pub struct KdaLowering {
  priv weight_layout : KdaWeightLayout
  priv decode_lowering : KdaDecodeLowering
  priv fused_conv_delta : Bool
}

///|
pub fn KdaLowering::new(
  weight_layout~ : KdaWeightLayout = K32ColMajor4,
  decode_lowering~ : KdaDecodeLowering = FixedTriple(true),
  fused_conv_delta~ : Bool = false,
) -> KdaLowering {
  { weight_layout, decode_lowering, fused_conv_delta, }
}

///|
pub fn KdaLowering::weight_layout(self : Self) -> KdaWeightLayout {
  self.weight_layout
}

///|
pub fn KdaLowering::decode_lowering(self : Self) -> KdaDecodeLowering {
  self.decode_lowering
}

///|
pub fn KdaLowering::fused_conv_delta(self : Self) -> Bool {
  self.fused_conv_delta
}

///|
/// Maximum narrow decode row width handled before switching to MMA stripes.
pub fn KdaLowering::narrow_max_rows(self : Self) -> Int32 {
  match self.decode_lowering {
    SingleRowOnly => 1
    PairedDynamic(_) | FixedTriple(_) => 3
  }
}

///|
pub fn KdaLowering::uses_pair_fp32(self : Self) -> Bool {
  match self.decode_lowering {
    SingleRowOnly => false
    PairedDynamic(pair) | FixedTriple(pair) => pair
  }
}

///|
pub fn KdaLowering::uses_fixed_triple(self : Self) -> Bool {
  match self.decode_lowering {
    FixedTriple(_) => true
    SingleRowOnly | PairedDynamic(_) => false
  }
}

///|
pub fn KdaLowering::packer_symbol(self : Self, base : String) -> String {
  match self.weight_layout {
    K32ColMajor4 => base + "_pack"
    NarrowVec128 => base + "_pack_v128"
  }
}
