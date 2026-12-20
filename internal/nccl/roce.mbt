///|
/// Single-owner RoCE endpoint. Exchange hello only on the private rank link.
/// The device layout remains valid until all captured graphs are closed.
pub struct DirectPair {
  priv handle : FixedArray[UInt64]
  hello : Bytes
}

///|
#borrow(handle, hello)
extern "c" fn direct_open(
  handle : FixedArray[UInt64],
  hello : FixedArray[Byte],
) -> Int32 = "lf_roce_open_direct"

///|
#borrow(handle, peer, layout)
extern "c" fn direct_link(
  handle : FixedArray[UInt64],
  peer : Bytes,
  layout : FixedArray[Byte],
) -> Int32 = "lf_roce_link_direct"

///|
#borrow(handle)
extern "c" fn direct_close(handle : FixedArray[UInt64]) -> Unit = "lf_roce_close_direct"

///|
pub fn DirectPair::open() -> DirectPair raise {
  let handle = FixedArray::make(1, 0UL)
  let hello = FixedArray::make(64, b'\x00')
  guard direct_open(handle, hello) == 1 else {
    fail("RoCE endpoint unavailable")
  }
  { handle, hello: Bytes::from_array(hello[:]), }
}

///|
pub fn DirectPair::connect(self : DirectPair, peer : Bytes) -> Bytes raise {
  let layout = FixedArray::make(24, b'\x00')
  guard peer.length() == 64 && direct_link(self.handle, peer, layout) == 1 else {
    fail("RoCE peer handshake failed")
  }
  Bytes::from_array(layout[:])
}

///|
pub fn DirectPair::close(self : DirectPair) -> Unit {
  direct_close(self.handle)
}
