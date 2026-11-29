///|
#derive(Debug, Eq, Hash)
pub struct LunaTileTensorId(Int32)

///|
#derive(Debug, Eq, Hash)
pub struct LunaTileStageId(Int32)

///|
#derive(Debug, Eq, Hash)
pub struct LunaTileConstraintId(Int32)

///|
/// Stable, source-safe identity used to derive a CUDA entry-point symbol.
/// Caller text is never accepted as source or as a symbol fragment.
#derive(Debug, Eq, Hash)
pub struct LunaTileEntryPointId(Int32)

///|
pub fn LunaTileTensorId::from_stable_int(
  value : Int32,
) -> LunaTileTensorId raise LunaTileError {
  if value <= 0 {
    raise InvalidProgram(Identifier)
  }
  LunaTileTensorId(value)
}

///|
pub fn LunaTileTensorId::as_int(self : LunaTileTensorId) -> Int32 {
  self.0
}

///|
pub fn LunaTileStageId::from_stable_int(
  value : Int32,
) -> LunaTileStageId raise LunaTileError {
  if value <= 0 {
    raise InvalidProgram(Identifier)
  }
  LunaTileStageId(value)
}

///|
pub fn LunaTileStageId::as_int(self : LunaTileStageId) -> Int32 {
  self.0
}

///|
pub fn LunaTileConstraintId::from_stable_int(
  value : Int32,
) -> LunaTileConstraintId raise LunaTileError {
  if value <= 0 {
    raise InvalidProgram(Identifier)
  }
  LunaTileConstraintId(value)
}

///|
pub fn LunaTileConstraintId::as_int(self : LunaTileConstraintId) -> Int32 {
  self.0
}

///|
pub fn LunaTileEntryPointId::from_stable_int(
  value : Int32,
) -> LunaTileEntryPointId raise LunaTileError {
  if value <= 0 {
    raise InvalidProgram(Identifier)
  }
  LunaTileEntryPointId(value)
}

///|
pub fn LunaTileEntryPointId::as_int(self : LunaTileEntryPointId) -> Int32 {
  self.0
}
