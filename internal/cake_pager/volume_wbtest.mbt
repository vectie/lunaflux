///|
test "LCKV1 provider round trip and explicit release" {
  if @env.get_env_var("LUNACAKE_KV_PROVIDER") is None {
    return
  }
  let v = Volume::open(8)
  defer v.close()
  let bytes = FixedArray::make(131072, b'\x5a')
  let read = FixedArray::make(131072, b'\x00')
  assert_true((Some(v.io(false, 2, 2, read)) catch { _ => None }) is None)
  v.io(true, 2, 2, bytes)
  v.hint(2, 2)
  v.io(false, 2, 2, read)
  assert_true(bytes == read)
  assert_true((Some(v.io(false, 7, 2, read)) catch { _ => None }) is None)
  v.close()
  assert_true((Some(v.io(false, 2, 2, read)) catch { _ => None }) is None)
}
