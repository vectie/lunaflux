///|
test "oversized speculative chains preserve every segment and aperture boundary" {
  for total in [1, 2048, 65535, 65536, 65537, 131072] {
    let base = 0x80000000UL - total.to_uint64() * 64UL
    let chunks = Array::makei((total + 2047) / 2048, i => ResidentProgram::{
      address: base + i.to_uint64() * 131072UL,
      count: (total - i * 2048).min(2048),
    })
    let groups = speculative_chains(chunks)
    assert_eq(groups[0].address, base)
    assert_eq(groups.fold(init=0, (n, g) => n + g.count), total)
    assert_eq(
      groups.last().unwrap().address +
      groups.last().unwrap().count.to_uint64() * 64UL,
      0x80000000UL,
    )
    for i, g in groups {
      assert_true(g.count >= 1 && g.count <= 65535)
      if i + 1 < groups.length() {
        assert_eq(g.count % 2048, 0)
        assert_eq(g.address + g.count.to_uint64() * 64UL, groups[i + 1].address)
      }
    }
    if total <= 65535 {
      assert_eq(groups.length(), 1)
    }
  }
  let chunks = Array::makei(32, i => ResidentProgram::{
    address: 0x60000000UL + i.to_uint64() * 131072UL,
    count: 2048,
  })
  for
    altered in [
      [{ ..chunks[0], count: 1, }, ..chunks[1:]],
      [..chunks[0:31], { ..chunks[31], address: chunks[31].address + 64UL, }],
      [{ address: 0x7fffffc0UL, count: 2, }],
      [],
    ] {
    try ignore(speculative_chains(altered)) catch {
      _ => ()
    } noraise {
      _ => fail("invalid multi-chain program")
    }
  }
}

///|
async test "multi-chain target validates each generation and stops on failed continuation" {
  for valid in [true, false] {
    let server = @socket.TcpServer(@socket.Addr::parse("127.0.0.1:0"))
    defer server.close()
    @async.with_timeout(3000, () => {
      @async.with_task_group(group => {
        let programs = [
          ResidentProgram::{ address: 0x60000000UL, count: 63488, },
          ResidentProgram::{ address: 0x603e0000UL, count: 2048, },
        ]
        group.spawn_bg(() => {
          let c = server.accept().0
          defer c.close()
          for i, p in programs {
            let before = if i == 0 { 0xffffffffU } else { 0U }
            assert_eq(
              c.read_until("\n"),
              Some("\{i+1} C \{p.address} \{p.count} \{before}"),
            )
            let seq = before + 1U
            let n = p.count.reinterpret_as_uint()
            let segments = (n + 2047U) / 2048U
            let words = [
              seq,
              5U,
              0U,
              n,
              n - segments,
              14U,
              0U,
              14U,
              0U,
              n - segments,
              1U,
              2U,
              1000U,
              if !valid && i == 1 {
                seq + 1U
              } else {
                seq
              },
              segments,
              1014U + 2U * segments + 1U,
            ]
            c.write("\{i+1} OK \{encode_hex(words_bytes(words[:])[:])}\n")
          }
        })
        let connection = @socket.Tcp::connect(server.addr)
        defer connection.close()
        let jtag = Jtag::{
          connection,
          sequence: 0,
          owner: @device.LaunchOwner::new(),
        }
        let result = try jtag.speculative_execute(programs, 0xffffffffU) catch {
          _ => None
        } noraise {
          xs => Some(xs)
        }
        assert_eq(result is Some(_), valid)
        if result is Some(xs) {
          assert_eq(xs.length(), 2)
          assert_eq(xs[0].sequence, 0U)
          assert_eq(xs[1].sequence, 1U)
          let total = speculative_cycles(xs)
          assert_eq(total.core_cycles, 28UL)
          assert_eq(total.loader_cycles, 2000UL)
          assert_eq(total.chain_cycles, 2094UL)
        } else {
          try ignore(jtag.owner.begin(1U, 1, chain=true)) catch {
            _ => ()
          } noraise {
            _ => fail("failed continuation must poison owner")
          }
        }
      })
    })
  }
}
