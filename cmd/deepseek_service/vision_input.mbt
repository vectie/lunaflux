///|
/// Out-of-vocabulary internal marker. Text (including a generated raw 129264)
/// cannot select a row of the request's visual payload.
const VISUAL_ROW = 129280

///|
const ROW_BYTES = 10240

///|
priv enum ContentPart {
  Words(String)
  Inline(String)
}

///|
fn content_parts(msg : Message) -> Array[ContentPart] raise {
  match msg.content {
    String(s) => [Words(s)]
    Array(parts) if !parts.is_empty() => {
      let out = []
      for part in parts {
        match part {
          { "type": "text", "text": String(s), .. } => out.push(Words(s))
          { "type": "image_url", "image_url": { "url": String(data), .. }, .. } if msg.role ==
            "user" => out.push(Inline(data))
          _ => fail("unsupported message part")
        }
      }
      out
    }
    _ => fail("invalid content")
  }
}

///|
priv struct VisionGrid {
  h : Int32
  w : Int32
}

///|
fn VisionGrid::slots(grid : VisionGrid) -> Int32 {
  (grid.h + 2) / 3 * ((grid.w + 2) / 3 + 1) + 2
}

///|
fn vision_grid(w : Int32, h : Int32) -> VisionGrid raise {
  guard w > 0 && h > 0 else { fail("empty image") }
  let scale = (295936.0 / (w.to_double() * h.to_double())).sqrt().max(1.0)
  let width = (w.to_double() * scale).to_int()
  let height = (h.to_double() * scale).to_int()
  let direct : VisionGrid = { w: (width + 13) / 14, h: (height + 13) / 14, }
  if direct.slots() <= 1024 {
    return direct
  }
  let r = height.to_double() / width.to_double()
  let cols = (1022.0 / r + 0.25).sqrt() - 0.5
  let rows = cols * r
  if cols < 1.0 {
    return { w: 3, h: 1533, }
  }
  if rows < 1.0 {
    return { w: 3063, h: 3, }
  }
  let beta = (cols.to_int().to_double() * 42.0 / width.to_double()).min(
    rows.to_int().to_double() * 42.0 / height.to_double(),
  )
  let grid : VisionGrid = {
    w: (width.to_double() * beta / 14.0).to_int(),
    h: (height.to_double() * beta / 14.0).to_int(),
  }
  guard grid.w > 0 && grid.h > 0 && grid.slots() <= 1024 else {
    fail("image grid")
  }
  grid
}

///|
priv struct VisionInput {
  start : Int32
  grid : VisionGrid
  image : @rgb8.Image
}

///|
fn prepare_image(
  data : String,
  start : Int32,
  prior : Array[VisionInput],
) -> VisionInput raise {
  let mut pixels = 16777216
  let mut left = 4096
  for item in prior {
    pixels -= item.image.width() * item.image.height()
    left -= item.grid.slots()
  }
  guard pixels > 0 && left > 0 else { fail("image budget") }
  let mut prefix = None
  for
    p in [
      "data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,",
    ] {
    if data.has_prefix(p) {
      prefix = Some(p)
      break
    }
  }
  guard prefix is Some(tag) else { fail("inline data required") }
  let bytes = @base64.decode(data[tag.length():])
  let image = @rgb8.Image::decode_oriented(
    bytes,
    maximum_encoded_bytes=BODY_LIMIT,
    maximum_pixels=pixels,
  )
  let grid = vision_grid(image.width(), image.height())
  guard grid.slots() <= left else { fail("visual token budget") }
  { start, grid, image, }
}

///|
/// Keep row numbers local to each prefill chunk on both ranks.
fn image_chunk(spans : Array[(Int32, Bytes)], pos : Int32, n : Int32) -> Bytes {
  let b = @buffer.Buffer()
  for item in spans {
    let (start, data) = item
    let lo = pos.max(start)
    let hi = (pos + n).min(start + data.length() / ROW_BYTES)
    if hi > lo {
      b.write_bytesview(data[(lo - start) * ROW_BYTES:(hi - start) * ROW_BYTES])
    }
  }
  b.to_bytes()
}
