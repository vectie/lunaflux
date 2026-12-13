///|
fn retire_warmup(available_kib : Int64) -> Bool {
  available_kib < 19398656L
}

///|
fn retire_dummy(available_kib : Int64) -> Bool {
  available_kib < 19922944L
}

///|
fn valid_header(length : Int64, header : Int64) -> Bool {
  length >= 8 && header > 0 && header <= 100000000 && header <= length - 8
}

///|
fn mapping(offset : Int64, size : Int64, unit : Int64) -> (Int64, Int64, Int64) {
  let base = offset / unit * unit
  (base, offset - base + size, offset - base)
}
