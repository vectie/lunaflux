///|
priv type Handle

///|
pub struct Volume {
  priv handle : Handle
}

///|
extern "c" fn create(pages : Int32) -> Handle = "lf_kv_open"

///|
#borrow(handle, data)
extern "c" fn run(
  handle : Handle,
  op : Int32,
  offset : Int32,
  n : Int32,
  data : FixedArray[Byte],
) -> Int32 = "lf_kv_run"

///|
#borrow(handle)
extern "c" fn close_handle(handle : Handle) -> Unit = "lf_kv_close"

///|
#borrow(data)
extern "c" fn random_ticket(data : FixedArray[Byte]) -> Int32 = "lf_kv_ticket"

///|
pub fn ticket() -> FixedArray[Byte] raise {
  let b = FixedArray::make(32, b'\x00')
  guard random_ticket(b) == 0 else { fail("cache ticket unavailable") }
  b
}

///|
pub fn Volume::open(pages : Int32) -> Volume raise {
  let handle = create(pages)
  guard run(handle, 3, 0, 0, []) == 0 else {
    close_handle(handle)
    fail("LunaCake NVMe provider unavailable")
  }
  { handle, }
}

///|
pub fn Volume::io(
  self : Volume,
  write : Bool,
  offset : Int32,
  n : Int32,
  data : FixedArray[Byte],
) -> Unit raise {
  guard run(self.handle, if write { 1 } else { 0 }, offset, n, data) == 0 else {
    fail("KV page transfer failed")
  }
}

///|
pub fn Volume::hint(self : Volume, offset : Int32, n : Int32) -> Unit {
  if n > 0 {
    ignore(run(self.handle, 2, offset, n, []))
  }
}

///|
pub fn Volume::close(self : Volume) -> Unit {
  close_handle(self.handle)
}
