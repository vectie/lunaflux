///|
/// Byte ranges in the checkpoint, before expanding the FP16 scales.
/// An EXL3 tile has 16 input rows and 16 output columns. Keep the 128
/// element rotation blocks intact on both sides of the expert activation.
pub struct ExpertSlice {
  k : Int32
  n : Int32
  start : Int32
  length : Int32
  stride : Int32
  count : Int32
  suh_start : Int32
  svh_start : Int32
}

///|
/// W1/W3 take the same columns from every tile row. W2 takes the matching
/// contiguous rows. Each rank needs every expert ID, including the shared one.
pub fn expert_slice(
  k : Int32,
  n : Int32,
  words : Int32,
  rank : Int32,
) -> ExpertSlice raise {
  guard (rank == 0 || rank == 1) &&
    ((k == 5120 && n == 2304) || (k == 2304 && n == 5120)) &&
    words >= 16 &&
    words <= 128 &&
    words % 8 == 0 else {
    fail("invalid 1214 TP2 expert")
  }
  let down = k == 2304
  let count = if down { 1 } else { k / 16 }
  let stride = k / 16 * (n / 16) * 2 * words / count
  let length = stride / 2
  {
    k: if down {
      k / 2
    } else {
      k
    },
    n: if down {
      n
    } else {
      n / 2
    },
    start: rank * length,
    length,
    stride,
    count,
    suh_start: if down {
      rank * k
    } else {
      0
    },
    svh_start: if down {
      0
    } else {
      rank * n
    },
  }
}

///|
test "TP2 covers the whole expert without splitting a rotation or a scale" {
  for words in [40, 48, 64, 80, 96] {
    for (k, n) in [(5120, 2304), (2304, 5120)] {
      let a = expert_slice(k, n, words, 0)
      let b = expert_slice(k, n, words, 1)
      let end = b.start + (b.count - 1) * b.stride + b.length
      assert_eq(end, k / 16 * (n / 16) * words * 2)
      assert_eq(a.start + a.length, b.start)
      assert_eq(b.start + b.length, a.stride)
      assert_eq(a.length * a.count + b.length * b.count, end)
      assert_eq(b.suh_start + 2 * b.k, 2 * k)
      assert_eq(b.svh_start + 2 * b.n, 2 * n)
      assert_eq(a.k % 128 + a.n % 128, 0)
    }
  }
  try expert_slice(5120, 2304, 48, 2) catch {
    _ => ()
  } noraise {
    _ => fail("accepted a non-TP2 rank")
  }
}
