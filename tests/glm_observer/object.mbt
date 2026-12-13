// These handles are valid only within a single callback. To retain an object,
// put it into a Python-owned collection or bind it with functools.partial.
///|
priv struct Obj(UInt64)

///|
priv suberror Failure {
  Upstream
}

///|
extern "C" fn mark() -> UInt64 = "lf_mark"

///|
extern "C" fn pop(n : UInt64) -> Unit = "lf_pop"

///|
extern "C" fn none_ptr() -> UInt64 = "lf_none"

///|
extern "C" fn bool_ptr(b : Bool) -> UInt64 = "lf_bool"

///|
#borrow(data)
extern "C" fn text_ptr(data : Bytes, n : Int32) -> UInt64 = "lf_text"

///|
extern "C" fn int_ptr(n : Int64) -> UInt64 = "lf_int"

///|
extern "C" fn double_ptr(n : Double) -> UInt64 = "lf_double"

///|
#borrow(name)
extern "C" fn module_ptr(name : Bytes) -> UInt64 = "lf_import"

///|
#borrow(name)
extern "C" fn attr_ptr(obj : UInt64, name : Bytes) -> UInt64 = "lf_attr"

///|
extern "C" fn get_ptr(obj : UInt64, key : UInt64) -> UInt64 = "lf_get"

///|
extern "C" fn set_ptr(obj : UInt64, key : UInt64, value : UInt64) -> UInt64 = "lf_set"

///|
extern "C" fn truth_ptr(obj : UInt64) -> UInt64 = "lf_truth"

///|
#borrow(out)
extern "C" fn number_ptr(obj : UInt64, out : FixedArray[Int64]) -> UInt64 = "lf_number"

///|
#borrow(message)
extern "C" fn error_ptr(message : Bytes) -> UInt64 = "lf_error"

///|
#borrow(args)
extern "C" fn invoke_ptr(
  fn_ : UInt64,
  args : FixedArray[UInt64],
  n : Int32,
  kw : UInt64,
) -> UInt64 = "lf_invoke"

///|
extern "C" fn trim_heap() -> Unit = "lf_trim"

///|
extern "C" fn mallinfo() -> UInt64 = "lf_mallinfo"

///|
fn check(p : UInt64) -> Obj raise Failure {
  if p == 0 {
    raise Upstream
  }
  Obj(p)
}

///|
fn error(message : String) -> Unit raise Failure {
  ignore(error_ptr(@utf8.encode(message + "\u0000")))
  raise Upstream
}

///|
fn text(s : String) -> Obj raise Failure {
  let b = @utf8.encode(s)
  check(text_ptr(b, b.length()))
}

///|
fn num(i : Int64) -> Obj raise Failure {
  check(int_ptr(i))
}

///|
fn flag(b : Bool) -> Obj {
  Obj(bool_ptr(b))
}

///|
fn none() -> Obj {
  Obj(none_ptr())
}

///|
fn lib(name : String) -> Obj raise Failure {
  check(module_ptr(@utf8.encode(name + "\u0000")))
}

///|
fn Obj::attr(self : Obj, name : String) -> Obj raise Failure {
  check(attr_ptr(self.0, @utf8.encode(name + "\u0000")))
}

///|
fn Obj::get(self : Obj, key : Obj) -> Obj raise Failure {
  check(get_ptr(self.0, key.0))
}

///|
fn Obj::idx(self : Obj, i : Int32) -> Obj raise Failure {
  self.get(num(i.to_int64()))
}

///|
fn Obj::field(self : Obj, name : String) -> Obj raise Failure {
  self.get(text(name))
}

///|
fn Obj::put(self : Obj, name : String, value : Obj) -> Unit raise Failure {
  ignore(check(set_ptr(self.0, text(name).0, value.0)))
}

///|
fn Obj::truth(self : Obj) -> Bool raise Failure {
  check(truth_ptr(self.0)).0 == bool_ptr(true)
}

///|
fn Obj::integer(self : Obj) -> Int64 raise Failure {
  let out : FixedArray[Int64] = [0L]
  ignore(check(number_ptr(self.0, out)))
  out[0]
}

///|
fn Obj::invoke(
  self : Obj,
  args : Array[Obj],
  kw~ : Obj = Obj(0UL),
) -> Obj raise Failure {
  let values = FixedArray::makei(args.length(), i => args[i].0)
  check(invoke_ptr(self.0, values, values.length(), kw.0))
}

///|
fn Obj::call(
  self : Obj,
  name : String,
  args : Array[Obj],
  kw~ : Obj = Obj(0UL),
) -> Obj raise Failure {
  self.attr(name).invoke(args, kw~)
}

///|
fn Obj::add(self : Obj, next : Obj) -> Obj raise Failure {
  self.call("__add__", [next])
}

///|
fn builtin(name : String, args : Array[Obj]) -> Obj raise Failure {
  lib("builtins").call(name, args)
}

///|
fn dict(fields : Array[(String, Obj)]) -> Obj raise Failure {
  let result = builtin("dict", [])
  for item in fields {
    result.put(item.0, item.1)
  }
  result
}

///|
fn partial(callable : Obj, args : Array[Obj]) -> Obj raise Failure {
  lib("functools").call("partial", [callable, ..args])
}

///|
fn all(seq : Obj) -> Array[Obj] raise Failure {
  let items = builtin("list", [seq])
  let n = builtin("len", [items]).integer().to_int()
  let out = []
  for i in 0..<n {
    out.push(items.idx(i))
  }
  out
}

///|
extern "C" fn error_obj(kind : Int32, message : UInt64) -> UInt64 = "lf_error_obj"

///|
fn reject(kind : Int32, message : String) -> Unit raise Failure {
  ignore(error_obj(kind, text(message).0))
  raise Upstream
}
