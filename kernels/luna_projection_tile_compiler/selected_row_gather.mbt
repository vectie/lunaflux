///|
/// A selected-row matrix value with one consumer group can be gathered into
/// that group's operand fragments. No local-memory materialization is shared
/// with another consumer. This changes value placement, not the ordered fold.
#derive(Debug, Eq)
pub struct ProjectionSelectedRowGather {
  rows : Int32
  columns : Int32
  reduction : Int32
  prefetch_fragments : Int32
}

///|
pub extend ProjectionSelectedRowGather with @debug.Debug::{to_repr}

///|
pub extend ProjectionSelectedRowGather with Eq::{equal, not_equal}

///|
pub fn projection_selected_row_gather(
  dispatch : @luna_projection_strategy.ProjectionDispatchPlan,
  demand : ProjectionResultDemand,
) -> ProjectionSelectedRowGather? {
  let strategy = dispatch.prefill()
  let (rows, columns, reduction) = strategy.tile().dimensions()
  let (input_width, output_width, _) = dispatch.shape().dimensions()
  if demand != QueryRowEnds ||
    dispatch.shape().family() != LanguageModelHead ||
    strategy.kernel_class() != MatrixTile ||
    strategy.output_tiles_per_workgroup() != 1 ||
    strategy.input_residency() == SelectedRowTileResidency ||
    rows != 16 ||
    columns != 16 ||
    reduction != 16 ||
    input_width % reduction != 0 ||
    output_width % columns != 0 {
    None
  } else {
    // Operand values may be evaluated ahead of their use. The bounded window
    // does not change which reduction is consumed next, or reassociate it.
    let fragments = input_width / reduction
    let prefetch_fragments = if fragments < 8 { fragments } else { 8 }
    Some({ rows, columns, reduction, prefetch_fragments, })
  }
}

///|
pub fn ProjectionSelectedRowGather::dimensions(
  self : ProjectionSelectedRowGather,
) -> (Int32, Int32, Int32) {
  (self.rows, self.columns, self.reduction)
}

///|
/// Number of immutable operand fragments kept ahead of the ordered fold.
/// The window is bounded independently of the full reduction extent.
pub fn ProjectionSelectedRowGather::prefetch_fragments(
  self : ProjectionSelectedRowGather,
) -> Int32 {
  self.prefetch_fragments
}

///|
pub fn ScheduledProjectionTileCompilation::selected_row_gather(
  self : ScheduledProjectionTileCompilation,
) -> ProjectionSelectedRowGather? {
  let request = self.optimized.semantic.selected.request
  projection_selected_row_gather(request.dispatch, request.demand)
}
