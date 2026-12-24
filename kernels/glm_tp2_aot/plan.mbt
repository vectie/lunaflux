///|
/// One layout is shared by packing, Gate/Up and Down. The striped schedule
/// cannot be requested without its bank. The graph keeps its original widths.
#derive(Eq)
priv enum ExpertBank {
  Interleaved
  Striped
}

///|
#derive(Eq)
priv enum Scores {
  Recompute
  RetainExp
}

///|
#derive(Eq)
priv enum Projection {
  Predicated
  Triple
}

///|
/// The packer and its reader are indivisible recipes. There is no
/// representation for waves without striped addresses, or overlapping HC
/// controls without narrow publication.
priv enum Prompt {
  Standard
  LocalBallot
}

///|
priv enum Partial {
  Generic
  DirectK32
}

///|
priv enum Connections {
  Standard
  NarrowOverlap
}

///|
pub struct Plan {
  priv bank : ExpertBank
  priv scores : Scores
  priv projection : Projection
  priv prompt : Prompt
  priv partial : Partial
  priv connections : Connections
  priv stage : Bool
  priv pairs : Bool
}

///|
pub fn Plan::frozen() -> Plan {
  incumbent
}

///|
pub fn Plan::with_numerator(self : Plan) -> Plan {
  { ..self, scores: RetainExp, }
}

///|
pub fn Plan::with_triple(self : Plan) -> Plan {
  { ..self, projection: Triple, }
}

///|
pub fn Plan::uses_triple(self : Plan) -> Bool {
  self.projection == Triple
}

///|
#derive(Eq)
pub(all) enum UnitKind {
  Whole
  Body
  Dsa
  Kda
}

///|
let incumbent : Plan = {
  bank: Interleaved,
  scores: Recompute,
  projection: Predicated,
  prompt: LocalBallot,
  partial: DirectK32,
  connections: NarrowOverlap,
  stage: false,
  pairs: false,
}

///|
pub fn Plan::name(self : Plan) -> String {
  (if self.bank == Striped { "stripe" } else { "packed" }) +
  (if self.scores == RetainExp { "-exp" } else { "-serial" }) +
  (if self.projection == Triple { "-three" } else { "-masked" }) +
  (if self.prompt is Standard { "-basic-prompt" } else { "" }) +
  (if self.partial is Generic { "-generic" } else { "" }) +
  (if self.connections is Standard { "-serial-hc" } else { "" }) +
  (if self.stage { "-staged" } else { "" }) +
  (if self.pairs { "-pairs" } else { "" })
}

///|
/// Coupled layout identity tying weight preparation and kernel readers together.
#derive(Debug, Eq)
pub(all) enum ExpertLayoutTag {
  InterleavedK32
  StripedCtaBankK32
  StripedSectorDownPairsK32
}

///|
pub fn Plan::expert_layout_tag(self : Plan) -> ExpertLayoutTag {
  match self.bank {
    Interleaved => InterleavedK32
    Striped => StripedSectorDownPairsK32
  }
}

///|
/// Direct IR lowering for DSA — replaces `#ifdef LF_DENSE_RETAIN`,
/// `#ifdef LF_REUSE_NUMERATOR`, and `#ifdef LF_STAGE_SPARSE`.
pub fn Plan::dsa_lowering(self : Plan) -> @attention.SparseAttentionLowering {
  let score_lowering : @attention.RetainedScoreLowering = if self.stage {
    StagedShortWindow(512)
  } else {
    SinglePassOrdered
  }
  @attention.SparseAttentionLowering::new(
    regime=SparseIndexed(512),
    score_lowering~,
    reuse_numerator=self.scores == RetainExp,
    dense_retain=true,
  ).unwrap()
}

///|
/// Direct IR lowering for KDA — replaces `#ifdef LF_FIXED_TRIPLE`,
/// `#ifdef LF_PAIR_DECODE`, and `#ifdef LF_PAIR_FP32`.
pub fn Plan::kda_lowering(self : Plan) -> @recurrent.KdaLowering {
  let decode : @recurrent.KdaDecodeLowering = match self.projection {
    Triple => FixedTriple(self.pairs)
    Predicated => PairedDynamic(self.pairs)
  }
  @recurrent.KdaLowering::new(
    weight_layout=K32ColMajor4,
    decode_lowering=decode,
  )
}

///|
/// Legacy flag view retained only for offline observation cache keying.
/// New codegen lowers directly via `dsa_lowering()`, `kda_lowering()`, and `expert_layout_tag()`.
pub fn Plan::defines(self : Plan, part : UnitKind) -> Array[String] {
  let defs : Array[String] = []
  let whole = part == Whole
  if part == Body || whole {
    defs.append([
      "LF_K32_INTERLEAVE", "LF_GATE_TRANSPOSE", "LF_K32_DOUBLE_BUFFER", "LF_RESIDENT_GRID",
    ])
    if self.prompt is LocalBallot {
      defs.append(["LF_PROMPT_BALLOT", "LF_PROMPT_LOCAL"])
    }
    if self.partial is DirectK32 {
      defs.push("LF_DIRECT_PARTIAL")
    }
  }
  if part == Dsa || whole {
    defs.push("LF_DENSE_RETAIN")
  }
  if part == Body || whole {
    if self.connections is NarrowOverlap {
      defs.push("LF_HC_NARROW")
    }
    if self.partial is DirectK32 {
      defs.push("LF_K32_STAGE")
    }
    if self.connections is NarrowOverlap {
      defs.push("LF_HC_OVERLAP")
    }
    defs.push("LF_COMPACT_WORD")
    if self.bank == Striped {
      defs.append([
        "LF_CTA_BANK", "LF_CTA_WAVES", "LF_DOWN_PAIRS", "LF_SECTOR_BANK",
      ])
    }
  }
  if (part == Dsa || whole) && self.scores == RetainExp {
    defs.push("LF_REUSE_NUMERATOR")
  }
  if (part == Kda || whole) && self.projection == Triple {
    defs.push("LF_FIXED_TRIPLE")
  }
  if (part == Dsa || whole) && self.stage {
    defs.push("LF_STAGE_SPARSE")
  }
  if (part == Kda || whole) && self.pairs {
    defs.push("LF_PAIR_FP32")
  }
  defs.map(s => "-D" + s)
}

///|
/// The producer, not a regular expression over function names, declares
/// separable translation units. Both rank images must declare the same ABI.
pub fn regions(source : String) -> Map[String, String] raise {
  let header = "#define LF_PAIR_DECODE 1\n"
  guard source.has_prefix(header) else {
    fail("paired decode preamble missing")
  }
  let out = {
    "body": StringBuilder(),
    "kda": StringBuilder(),
    "dsa": StringBuilder(),
  }
  let mut active = "body"
  for line in source.split("\n") {
    if line.has_prefix("// LF_REGION_BEGIN ") {
      guard active == "body" else { fail("nested region") }
      active = line.strip_prefix("// LF_REGION_BEGIN ").unwrap().to_owned()
      guard active == "dsa" || active == "kda" else { fail("unknown region") }
    } else if line == "// LF_REGION_END" {
      guard active != "body" else { fail("unmatched region") }
      active = "body"
    } else {
      out[active].write_stringview(line)
      out[active].write_char('\n')
    }
  }
  guard active == "body" else { fail("unterminated region") }
  let result : Map[String, String] = Map([])
  for key, buf in out {
    let text = buf.to_string()
    guard !text.trim().is_empty() else { fail("missing region " + key) }
    result[key] = if key == "body" { text } else { header + text }
  }
  result
}
