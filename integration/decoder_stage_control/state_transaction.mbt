///|
/// Save retires before model submission. A full snapshot restores the old
/// frontier. With retain_first, execution checkpoints the first row inline
/// and restore keeps exactly that row of a two-row frame. The peers agree
/// on this choice in the rollback command. No restored frontier may be
/// acknowledged until the device effects retire. The enclosing owner budgets
/// and releases the state. Neither restore nor commit publishes a request.
pub struct StageStateTransaction {
  priv retain_first : Bool
  priv begin_save : () -> Unit raise
  priv poll_save : () -> Bool raise
  priv commit : () -> Unit raise
  priv begin_restore : () -> Unit raise
  priv poll_restore : () -> Bool raise
}

///|
pub fn StageStateTransaction::new(
  retain_first~ : Bool = false,
  begin_save~ : () -> Unit raise,
  poll_save~ : () -> Bool raise,
  commit~ : () -> Unit raise,
  begin_restore~ : () -> Unit raise,
  poll_restore~ : () -> Bool raise,
) -> Self {
  { retain_first, begin_save, poll_save, commit, begin_restore, poll_restore, }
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
pub fn StageStateTransaction::restore(self : Self) -> Unit raise {
  (self.begin_restore)()
}

///|
pub fn StageStateTransaction::restored(self : Self) -> Bool raise {
  (self.poll_restore)()
}
