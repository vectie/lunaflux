///|
/// Save retires before model submission. A full snapshot restores the old
/// frontier. With retain_first, execution checkpoints each proper prefix
/// inline and restores the longest validated one. The peers agree
/// on this choice in the rollback command. No restored frontier may be
/// acknowledged until the device effects retire. The enclosing owner budgets
/// and releases the state. Neither restore nor commit publishes a request.
pub struct StageStateTransaction {
  priv retain_first : Bool
  priv max_prefix : Int32
  priv choose : (Int32) -> Unit
  priv mut retained : Int32
  priv begin_save : () -> Unit raise
  priv poll_save : () -> Bool raise
  priv commit : () -> Unit raise
  priv begin_restore : () -> Unit raise
  priv poll_restore : () -> Bool raise
}

///|
pub fn StageStateTransaction::new(
  retain_first~ : Bool = false,
  prefixes? : (Int32, (Int32) -> Unit),
  begin_save~ : () -> Unit raise,
  poll_save~ : () -> Bool raise,
  commit~ : () -> Unit raise,
  begin_restore~ : () -> Unit raise,
  poll_restore~ : () -> Bool raise,
) -> Self {
  let (max_prefix, choose) = prefixes.unwrap_or((1, _ => ()))
  {
    retain_first,
    max_prefix,
    choose,
    retained: 0,
    begin_save,
    poll_save,
    commit,
    begin_restore,
    poll_restore,
  }
}

///|
pub fn StageStateTransaction::retains_first(self : Self) -> Bool {
  self.retain_first
}

///|
pub fn StageStateTransaction::save(self : Self) -> Unit raise {
  (self.begin_save)()
}

///|
pub fn StageStateTransaction::saved(self : Self) -> Bool raise {
  (self.poll_save)()
}

///|
pub fn StageStateTransaction::keep(self : Self) -> Unit raise {
  (self.commit)()
}

///|
pub fn StageStateTransaction::supports(self : Self, proposals : Int32) -> Bool {
  !self.retain_first || (proposals > 0 && proposals <= self.max_prefix)
}

///|
pub fn StageStateTransaction::restore(
  self : Self,
  retained~ : Int32 = 0,
) -> Unit raise {
  guard (if self.retain_first {
    retained > 0 && retained <= self.max_prefix
  } else {
    retained == 0
  }) else {
    raise StageControlError::InvalidMessage
  }
  self.retained = retained
  if self.retain_first {
    (self.choose)(retained)
  }
  (self.begin_restore)()
}

///|
pub fn StageStateTransaction::restored(self : Self) -> Bool raise {
  (self.poll_restore)()
}

///|
test "the requested prefix selects a private copy before device restore" {
  let mut slot = 0
  let restored = []
  let checkpoint = StageStateTransaction::new(
    retain_first=true,
    prefixes=(2, n => slot = n),
    begin_save=() => (),
    poll_save=() => true,
    commit=() => (),
    begin_restore=() => restored.push(slot),
    poll_restore=() => true,
  )
  assert_true(checkpoint.supports(2))
  assert_false(checkpoint.supports(3))
  for n in [2, 1] {
    checkpoint.restore(retained=n)
    assert_true(checkpoint.restored())
    assert_eq(checkpoint.retained, n)
  }
  for n in [-1, 0, 3] {
    try checkpoint.restore(retained=n) catch {
      StageControlError::InvalidMessage => ()
      e => raise e
    } noraise {
      _ => fail("accepted missing or out-of-range checkpoint")
    }
  }
  assert_eq(restored, [2, 1])
}
