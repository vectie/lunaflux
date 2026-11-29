///|
const ABSOLUTE_MAX_CONFIG_BYTES : Int64 = 67108864L

///|
const ABSOLUTE_MAX_JSON_DEPTH : Int32 = 64

///|
/// Supplied lowercase SHA-256-format configuration label. File loading does
/// not verify this value against configuration bytes.
#derive(Debug, Eq)
pub struct ModelConfigDigest {
  priv hex : String
}

///|
/// Exact startup allocation and parser ceilings for one model configuration.
pub struct ModelConfigFileLimits {
  priv maximum_bytes : Int64
  priv maximum_depth : Int32
}

///|
pub fn ModelConfigDigest::from_sha256(
  value : String,
) -> ModelConfigDigest raise ModelConfigFileError {
  if value.length() != 64 ||
    !value.all(unit => unit.is_ascii_digit() || ('a' <= unit && unit <= 'f')) {
    raise InvalidExpectedDigest
  }
  { hex: value, }
}

///|
pub fn ModelConfigDigest::as_hex(self : ModelConfigDigest) -> String {
  self.hex
}

///|
pub fn ModelConfigFileLimits::new(
  maximum_bytes~ : Int64,
  maximum_depth~ : Int32,
) -> ModelConfigFileLimits raise ModelConfigFileError {
  if maximum_bytes <= 0L || maximum_bytes > ABSOLUTE_MAX_CONFIG_BYTES {
    raise InvalidLimit(ConfigBytes)
  }
  if maximum_depth <= 0 || maximum_depth > ABSOLUTE_MAX_JSON_DEPTH {
    raise InvalidLimit(JsonDepth)
  }
  { maximum_bytes, maximum_depth, }
}

///|
pub fn ModelConfigFileLimits::maximum_bytes(
  self : ModelConfigFileLimits,
) -> Int64 {
  self.maximum_bytes
}

///|
pub fn ModelConfigFileLimits::maximum_depth(
  self : ModelConfigFileLimits,
) -> Int32 {
  self.maximum_depth
}
