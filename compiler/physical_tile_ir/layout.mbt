///|
/// Compact row-preserving XOR layout. All parameters are device-independent;
/// selecting them for bank geometry is a backend responsibility. A producer
/// and consumer must bind the same value, not separate address formulas.
#derive(Eq, Debug)
pub struct OperandLayout {
  priv columns : Int32
  priv vector : Int32
  priv rotations : Int32
  priv row_group : Int32
  priv row_stride : Int32
}

///|
pub extend OperandLayout with Eq::{equal, not_equal}

///|
pub extend OperandLayout with @debug.Debug::{to_repr}

///|
pub fn OperandLayout::new(
  columns~ : Int32,
  vector~ : Int32,
  rotations~ : Int32,
  row_group~ : Int32,
  row_stride~ : Int32 = columns,
) -> OperandLayout? {
  guard columns > 0 &&
    vector > 0 &&
    rotations > 0 &&
    row_group > 0 &&
    row_stride >= columns &&
    row_stride % vector == 0 &&
    (vector & (vector - 1)) == 0 &&
    (rotations & (rotations - 1)) == 0 &&
    vector.to_int64() * rotations.to_int64() <= columns.to_int64() &&
    columns.to_int64() % (vector.to_int64() * rotations.to_int64()) == 0L else {
    return None
  }
  Some({ columns, vector, rotations, row_group, row_stride, })
}

///|
/// Physical distance between rows. Padding has no logical ownership and is
/// never included in copy coverage or numerical reductions.
pub fn OperandLayout::row_stride(self : OperandLayout) -> Int32 {
  self.row_stride
}

///|
pub fn OperandLayout::geometry(
  self : OperandLayout,
) -> (Int32, Int32, Int32, Int32) {
  (self.columns, self.vector, self.rotations, self.row_group)
}

///|
pub fn OperandLayout::offset(
  self : OperandLayout,
  row : Int32,
  column : Int32,
) -> Int32? {
  guard row >= 0 && column >= 0 && column < self.columns else { return None }
  let mask = row / self.row_group % self.rotations * self.vector
  let offset = row.to_int64() * self.row_stride.to_int64() +
    (column ^ mask).to_int64()
  if offset > 2147483647L {
    None
  } else {
    Some(offset.to_int())
  }
}

///|
pub fn OperandLayout::canonical(self : OperandLayout) -> String {
  let base = "tile-operand-layout-v1;columns=\{self.columns};vector=\{self.vector};rotations=\{self.rotations};row-group=\{self.row_group}"
  if self.row_stride == self.columns {
    base
  } else {
    base + ";row-stride=\{self.row_stride}"
  }
}
