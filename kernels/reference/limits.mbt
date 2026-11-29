///|
/// Allocation ceiling for correctness-only reference evaluation.
///
/// Every matrix created by this package is checked against all three limits
/// before allocation. These limits are deliberately caller-owned; this package
/// has no global execution policy.
#derive(Debug, Eq)
pub struct ReferenceLimits {
  max_rows : Int32
  max_columns : Int32
  max_elements : Int32
}

///|
pub fn ReferenceLimits::new(
  max_rows~ : Int32,
  max_columns~ : Int32,
  max_elements~ : Int32,
) -> ReferenceLimits raise ReferenceKernelError {
  if max_rows <= 0 {
    raise InvalidLimit(MaxRows)
  }
  if max_columns <= 0 {
    raise InvalidLimit(MaxColumns)
  }
  if max_elements <= 0 {
    raise InvalidLimit(MaxElements)
  }
  { max_rows, max_columns, max_elements, }
}

///|
pub fn ReferenceLimits::max_rows(self : ReferenceLimits) -> Int32 {
  self.max_rows
}

///|
pub fn ReferenceLimits::max_columns(self : ReferenceLimits) -> Int32 {
  self.max_columns
}

///|
pub fn ReferenceLimits::max_elements(self : ReferenceLimits) -> Int32 {
  self.max_elements
}

///|
fn checked_element_count(
  rows : Int32,
  columns : Int32,
  limits : ReferenceLimits,
) -> Int32 raise ReferenceKernelError {
  if rows <= 0 || columns <= 0 {
    raise InvalidShape(PositiveDimensions)
  }
  if rows > limits.max_rows {
    raise LimitExceeded(MaxRows)
  }
  if columns > limits.max_columns {
    raise LimitExceeded(MaxColumns)
  }
  let rows64 = rows.to_int64()
  let columns64 = columns.to_int64()
  if rows64 > 9223372036854775807L / columns64 {
    raise ArithmeticOverflow
  }
  let elements = rows64 * columns64
  if elements > limits.max_elements.to_int64() {
    raise LimitExceeded(MaxElements)
  }
  if elements > 2147483647L {
    raise ArithmeticOverflow
  }
  elements.to_int()
}

///|
fn checked_sum(left : Int32, right : Int32) -> Int32 raise ReferenceKernelError {
  if left < 0 || right < 0 || left > 2147483647 - right {
    raise ArithmeticOverflow
  }
  left + right
}

///|
fn checked_product(
  left : Int32,
  right : Int32,
) -> Int32 raise ReferenceKernelError {
  if left < 0 || right < 0 || (right != 0 && left > 2147483647 / right) {
    raise ArithmeticOverflow
  }
  left * right
}

///|
pub extend ReferenceLimits with @moonbitlang/core/debug.Debug::{to_repr}

///|
pub extend ReferenceLimits with Eq::{not_equal, equal}
