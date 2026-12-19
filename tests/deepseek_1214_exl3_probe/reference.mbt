///|
/// CPU reference for a single EXL3 matrix. This is not a serving path.
/// Model format reference: TensorFold 83b5b7f1, core/exl3_format.zig.
fn u16(bytes : Bytes, offset : Int32) -> Int32 {
  bytes[offset].to_int() | (bytes[offset + 1].to_int() << 8)
}

///|
fn u32(bytes : Bytes, offset : Int32) -> Int32 {
  u16(bytes, offset) | (u16(bytes, offset + 2) << 16)
}

///|
fn fp16(bits : Int32) -> Double {
  let sign = if (bits & 32768) != 0 { -1.0 } else { 1.0 }
  let e = (bits >> 10) & 31
  let f = (bits & 1023).to_double()
  if e == 0 {
    sign * f / 16777216.0
  } else {
    sign * (1024.0 + f) * (1 << e).to_double() / 33554432.0
  }
}

///|
/// Both constants are exact binary fractions. Round the one multiply-add
/// to 11 significant binary digits, nearest even.
fn mul1(s : Int32) -> Double {
  let z = s.reinterpret_as_uint() * 0x83dcd12dU
  let h = 1024U +
    (z & 255U) +
    ((z >> 8) & 255U) +
    ((z >> 16) & 255U) +
    (z >> 24)
  let scaled = h.reinterpret_as_int() * 1774 - 1329 * 2048
  let mut v = scaled.abs()
  let mut quantum = 1
  while v >= 2048 * quantum {
    quantum *= 2
  }
  if quantum > 1 {
    let base = v / quantum
    let remainder = v % quantum
    let above = remainder * 2 > quantum ||
      (remainder * 2 == quantum && base % 2 != 0)
    v = (base + (if above { 1 } else { 0 })) * quantum
  }
  (if scaled < 0 { -v } else { v }).to_double() / 262144.0
}

///|
fn state(data : Bytes, tile : Int32, words : Int32, p : Int32) -> Int32 {
  let ring = words * 16
  let end = (p + 1) * words / 16
  let mut acc = 0
  for i in 0..<16 {
    let bit = (end + ring - 16 + i) % ring
    let byte = tile + 4 * (bit / 32) + 3 - bit % 32 / 8
    acc = (acc << 1) | ((data[byte].to_int() >> (7 - bit % 8)) & 1)
  }
  acc
}

///|
fn mix(x : Array[Double]) -> Unit {
  for block in 0..<(x.length() / 128) {
    let at = block * 128
    let mut d = 1
    while d < 128 {
      for j in 0..<128 {
        if (j & d) == 0 {
          let a = x[at + j]
          let b = x[at + j + d]
          x[at + j] = a + b
          x[at + j + d] = a - b
        }
      }
      d *= 2
    }
  }
}

///|
fn bf16(b : Bytes, i : Int32) -> Double {
  Float::reinterpret_from_uint((u16(b, 2 * i) << 16).reinterpret_as_uint()).to_double()
}

///|
fn reference(input : Bytes, w : Bytes, su : Bytes, sv : Bytes) -> Array[Double] {
  let k_tiles = su.length() / 32
  let n_tiles = sv.length() / 32
  let words = w.length() / (k_tiles * n_tiles * 2)
  let table = Array::makei(65536, mul1)
  let x = Array::makei(k_tiles * 16, i => bf16(input, i) * fp16(u16(su, 2 * i)))
  mix(x)
  let y = Array::make(n_tiles * 16, 0.0)
  for tk in 0..<k_tiles {
    for tn in 0..<n_tiles {
      let base = (tk * n_tiles + tn) * words * 2
      for p in 0..<256 {
        let lane = p / 8
        let j = p % 8
        let k = tk * 16 + lane % 4 * 2 + j % 2 + j / 2 % 2 * 8
        let n = tn * 16 + lane / 4 + j / 4 * 8
        y[n] += table[state(w, base, words, p)] * x[k]
      }
    }
  }
  mix(y)
  for i in 0..<y.length() {
    y[i] *= fp16(u16(sv, 2 * i)) / 128.0
  }
  y
}

///|
fn oracle(b : Bytes) -> Unit raise {
  guard b[:8] == b"EXL3ORAC"[:] else { fail("unknown reference") }
  let mut at = 16
  let mut checked = 0
  for _ in 0..<u32(b, 8) {
    let words = u16(b, at) * 8
    let book = b[at + 2]
    let tiles = u32(b, at + 4) * u32(b, at + 8)
    at += 12
    let values = at + words * 2 * tiles
    if book == b'\x02' {
      for i in 0..<tiles {
        for p in 0..<256 {
          guard state(b, at + i * words * 2, words, p) ==
            u32(b, values + (i * 256 + p) * 4) else {
            fail("state mismatch")
          }
          checked += 1
        }
      }
    }
    at = values + 1024 * tiles
  }
  let spots = u32(b, at)
  at += 4
  let mut matches = 0
  for _ in 0..<spots {
    if u16(b, at) == 2 {
      guard mul1(u16(b, at + 2)) == fp16(u16(b, at + 4)) else {
        fail("codebook mismatch")
      }
      matches += 1
    }
    at += 6
  }
  guard checked > 0 && matches > 0 else { fail("empty comparison") }
  println("states=\{checked} values=\{matches}")
}
