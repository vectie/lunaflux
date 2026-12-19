///|
/// Each axis changes one indivisible implementation decision. New plans
/// inherit every other choice from their parent, including prior wins.
#derive(Eq)
pub(all) enum Axis {
  Scores
  Output
  Experts
  Prefill
  Partial
  Connections
  StageAttention
  PairArithmetic
}

///|
pub fn Plan::alternate(self : Plan, axis : Axis) -> Plan {
  match axis {
    StageAttention => { ..self, stage: !self.stage, }
    PairArithmetic => { ..self, pairs: !self.pairs, }
    Scores =>
      {
        ..self,
        scores: if self.scores == Recompute {
          RetainExp
        } else {
          Recompute
        },
      }
    Output =>
      {
        ..self,
        projection: if self.projection == Predicated {
          Triple
        } else {
          Predicated
        },
      }
    Experts =>
      {
        ..self,
        bank: if self.bank == Interleaved {
          Striped
        } else {
          Interleaved
        },
      }
    Prefill =>
      {
        ..self,
        prompt: if self.prompt is LocalBallot {
          Standard
        } else {
          LocalBallot
        },
      }
    Partial =>
      {
        ..self,
        partial: if self.partial is DirectK32 {
          Generic
        } else {
          DirectK32
        },
      }
    Connections =>
      {
        ..self,
        connections: if self.connections is NarrowOverlap {
          Standard
        } else {
          NarrowOverlap
        },
      }
  }
}

///|
/// Enumerate legal recipes without exposing raw flag combinations.
pub fn catalog() -> Array[Plan] {
  let plans = [incumbent]
  for
    axis in [
      Scores,
      Output,
      Experts,
      Prefill,
      Partial,
      Connections,
      StageAttention,
      PairArithmetic,
    ] {
    plans.append(plans.map(p => p.alternate(axis)))
  }
  plans
}

///|
pub fn Plan::parse(name : String) -> Plan raise {
  for plan in catalog() {
    if plan.name() == name {
      return plan
    }
  }
  fail("unknown plan " + name)
}
