///|
test "reference grids include row breaks and both delimiters" {
  let square = vision_grid(2, 2)
  assert_eq((square.w, square.h, square.slots()), (39, 39, 184))
  let high = vision_grid(1678, 937)
  assert_eq(high.slots(), 945)
  for
    (w, h) in [
      (14, 28),
      (800, 600),
      (1024, 1024),
      (42, 512),
      (1440, 1920),
      (17280, 1),
      (1, 17280),
    ] {
    let grid = vision_grid(w, h)
    assert_true(grid.slots() <= 1024)
    assert_true(grid.h * grid.w <= 9 * 1024)
    assert_true(grid.h > 0 && grid.w > 0)
  }
}

///|
test "a mixed turn keeps inline images between text fragments" {
  let msg : Message = @json.from_json({
    "role": "user",
    "content": [
      { "type": "text", "text": "before" },
      {
        "type": "image_url",
        "image_url": {
          "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAGUlEQVR4AQEOAPH/AAAA/wAA/wAAAP8AAP8X9gP9z4n3RAAAAABJRU5ErkJggg==",
        },
      },
      { "type": "text", "text": "after" },
    ],
  })
  let parts = content_parts(msg)
  assert_true(parts[0] is Words("before"))
  assert_true(parts[2] is Words("after"))
  guard parts[1] is Inline(s) else { fail("lost image") }
  let img = prepare_image(s, 9, [])
  assert_eq(img.image.data()[:3].to_owned(), b"\x00\x00\xff")
  assert_eq(img.start, 9)
  assert_eq(img.grid.slots(), 184)
}

///|
test "inline admission rejects paths, URLs, malformed images and assistant images" {
  for
    url in [
      "file:///tmp/img.png", "http://localhost/x", "data:image/png;base64,AAAA",
      "data:image/png;base64,?",
    ] {
    let failed = try {
      ignore(prepare_image(url, 0, []))
      false
    } catch {
      _ => true
    }
    assert_true(failed)
  }
  let msg : Message = @json.from_json({
    "role": "assistant",
    "content": [{ "type": "image_url", "image_url": { "url": "bad" } }],
  })
  let failed = try {
    ignore(content_parts(msg))
    false
  } catch {
    _ => true
  }
  assert_true(failed)
}

///|
test "packed rows resume inside images and skip intervening text" {
  let a = Bytes::makei(3 * ROW_BYTES, i => (1 + i / ROW_BYTES).to_byte())
  let b = Bytes::makei(ROW_BYTES, _ => b'\x04')
  let spans = [(CHUNK - 1, a), (CHUNK + 4, b)]
  let first = image_chunk(spans, 0, CHUNK)
  let second = image_chunk(spans, CHUNK, 5)
  assert_eq(first.length(), ROW_BYTES)
  assert_eq(first[0], b'\x01')
  assert_eq(second.length(), ROW_BYTES * 3)
  assert_eq(second[0], b'\x02')
  assert_eq(second[ROW_BYTES], b'\x03')
  assert_eq(second[ROW_BYTES * 2], b'\x04')
  assert_eq(image_chunk(spans, CHUNK + 5, 1), b"")
}
