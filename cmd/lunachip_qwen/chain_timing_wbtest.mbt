///|
async test "resident transport keeps raw elapsed cycles for both controller pipelines" {
  for registered in [false, true] {
    let server = @socket.TcpServer(@socket.Addr::parse("127.0.0.1:0"))
    defer server.close()
    @async.with_timeout(3000, () => {
      @async.with_task_group(group => {
        group.spawn_bg(() => {
          let c = server.accept().0
          defer c.close()
          for i, count in [2049U, 1U] {
            assert_eq(
              c.read_until("\n"),
              Some("\{i + 1} C 1610612736 \{count} \{i}"),
            )
            let sequence = (i + 1).reinterpret_as_uint()
            let segments = (count + 2047U) / 2048U
            let total = 1014U +
              (if registered { 2U * segments + 1U } else { segments })
            let words = [
              sequence,
              5U,
              0U,
              count,
              0U,
              0U,
              0U,
              14U,
              0U,
              count - segments,
              100U,
              200U,
              1000U,
              sequence,
              segments,
              total,
            ]
            c.write("\{sequence} OK \{encode_hex(words_bytes(words[:])[:])}\n")
          }
        })
        let connection = @socket.Tcp::connect(server.addr)
        defer connection.close()
        let jtag = Jtag::{
          connection,
          sequence: 0,
          owner: @device.LaunchOwner::new(),
        }
        for i, count in [2049, 1] {
          let snapshot = jtag.resident_execute(
            { address: 0x60000000UL, count, },
            i.reinterpret_as_uint(),
            chain=true,
          )
          let segments = ((count + 2047) / 2048).reinterpret_as_uint()
          assert_eq(
            snapshot.chain_cycles,
            Some(
              1014U + (if registered { 2U * segments + 1U } else { segments }),
            ),
          )
          assert_eq(snapshot.core_cycles, 14UL)
          assert_eq(snapshot.loader_cycles, 1000UL)
        }
      })
    })
  }
}
