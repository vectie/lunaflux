///|
fn test_catalog(port : Int32, worker : Int32) -> Catalog raise {
  parse_catalog({
    "version": 1,
    "port": port,
    "routes": [
      {
        "id": "chat",
        "backend": "cuda-session",
        "port": worker,
        "model": "model-x",
        "apis": ["chat"],
      },
      {
        "id": "vision",
        "backend": "cuda",
        "port": worker,
        "model": "model-x",
        "apis": ["chat", "responses"],
      },
      {
        "id": "transcription",
        "backend": "metal",
        "port": worker,
        "model": "speech",
        "apis": ["transcription"],
      },
    ],
  })
}

///|
test "configuration rejects loops, duplicates, unsupported APIs and unknown fields" {
  for
    bad in ["{}", "{\"version\":2}", "{\"version\":1,\"port\":5,\"routes\":[]}"] {
    try parse_catalog(@json.parse(bad)) catch {
      _ => ()
    } noraise {
      _ => fail("invalid catalog accepted")
    }
  }
  try test_catalog(5000, 5000) catch {
    _ => ()
  } noraise {
    _ => fail("recursive port")
  }
  let route : Json = {
    "id": "a",
    "model": "m",
    "port": 12,
    "backend": "metal",
    "apis": ["chat"],
  }
  let invalid_entries : Array[Json] = [
    [route, route],
    [
      {
        "id": "a",
        "model": "m",
        "port": 12,
        "backend": "cuda-session",
        "apis": ["responses"],
      },
    ],
    [
      {
        "id": "a",
        "model": "m",
        "port": 12,
        "backend": "metal",
        "apis": ["chat"],
        "url": "unknown",
      },
    ],
  ]
  for invalid in invalid_entries {
    try parse_catalog({ "port": 10, "version": 1, "routes": invalid }) catch {
      _ => ()
    } noraise {
      _ => fail("invalid route")
    }
  }
}

///|
test "multipart changes only the model part and rejects missing delimiters" {
  let catalog = test_catalog(1000, 1001)
  let mime = "multipart/form-data; boundary=abc"
  let before = b"--abc\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.wav\"\r\nContent-Type: audio/wav\r\n\r\n\x00\xfftranscription\r\n--abc\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n"
  let ending = b"\r\n--abc--\r\n"
  let (_, body, _) = multipart(
    catalog,
    mime,
    before + b"transcription" + ending,
  )
  assert_eq(body, before + b"speech" + ending)
  try multipart(catalog, mime, before + b"transcription") catch {
    Reject(400) => ()
    e => raise e
  } noraise {
    _ => fail("truncated")
  }
}
