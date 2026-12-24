///|
/// Directory records are only hints. Both workers must verify every
/// occupied page against the indexed grant before lending the archive.
fn GPU::validate_local(
  g : GPU,
  id : Int32,
  parent : Int32,
  rows : Int32,
  digest : Bytes,
) -> Bool {
  g.tier.unwrap().recover(id, GRANT_PAGE, parent~, inherited=rows) is Some(raw) &&
  raw.length() > g.recovery.length() &&
  raw[:g.recovery.length()].to_owned() == g.recovery &&
  fingerprint(raw[g.recovery.length():].to_owned()) == digest
}

///|
async fn GPU::verify_chain(g : GPU, id : Int32) -> Bool {
  let book = g.book.unwrap()
  let (base, _) = book.parent(id)
  for target in [base, id] {
    if target == 0 || !book.pending(target) {
      continue
    }
    let begin = @env.now()
    let (parent, rows) = book.parent(target)
    let digest = fingerprint(book.grant(target))
    let c = g.channel.unwrap()
    let msg = @buffer.Buffer()
    msg.write_int_le(VERIFY)
    msg.write_int_le(lane_word(0, g.lane))
    msg.write_int_le(target)
    msg.write_int_le(rows)
    msg.write_int_le(parent)
    msg.write_bytesview(digest)
    g.exit_roce_wait()
    c.write(msg.to_bytes())
    let valid = g.validate_local(target, parent, rows, digest)
    let peer = c.read_exactly(2) == b"OK"
    book.count("verify_ms", amount=(@env.now() - begin).to_int())
    if !valid || !peer {
      for victim in book.invalidate(target) {
        g.control(FORGET, victim, 0)
      }
      return false
    }
    book.confirm(target)
  }
  true
}
