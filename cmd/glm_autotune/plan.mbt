///|
let incumbent : @tp.Plan = @tp.Plan::frozen()

///|
fn describe(plan : @tp.Plan) -> Json {
  { "id": plan.name(), "defines": ToJson::to_json(plan.defines(Whole)) }
}
