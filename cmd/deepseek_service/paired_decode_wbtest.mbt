///|
test "paired verification follows the issuing lane across reuse and cancellation" {
  for turn in 0..<32 {
    let lane = turn * 5 % 8
    let pos = 1000 + turn
    let seed = 1214 + turn
    let rows = 1 + turn % 6
    let msg = @buffer.Buffer()
    msg.write_int_le(pos)
    msg.write_int_le(lane_word(0x10000 | rows, lane))
    for i in 0..<6 {
      msg.write_int_le(seed + i)
    }
    let packet = msg.to_bytes()
    let ids = verify_followup(packet, lane, pos, seed)
    assert_eq(ids.length(), rows)
    assert_eq(ids[rows - 1], seed + rows - 1)
    assert_true(
      (Some(verify_followup(packet, (lane + 1) % 8, pos, seed)) catch {
        _ => None
      })
      is None,
    )
    assert_true(
      (Some(verify_followup(packet, lane, pos + 1, seed)) catch { _ => None })
      is None,
    )
    assert_true(
      (Some(verify_followup(packet, lane, pos, seed + 1)) catch { _ => None })
      is None,
    )
  }
}

///|
test "paired verification rejects malformed rows, prefill and control frames" {
  for flags in [0, 6, 0x10000, 0x10007, 0x20001, 0x18001] {
    let msg = @buffer.Buffer()
    msg.write_int_le(10)
    msg.write_int_le(lane_word(flags, 3))
    for i in 0..<6 {
      msg.write_int_le(i)
    }
    assert_true(
      (Some(verify_followup(msg.to_bytes(), 3, 10, 0)) catch { _ => None })
      is None,
    )
  }
  assert_true((Some(verify_followup(b"", 0, 0, 0)) catch { _ => None }) is None)
}
