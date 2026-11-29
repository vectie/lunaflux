///|
/// Fully bound producer/storage/consumer program. Construction happens before
/// terminal emission; no consumer may independently reconstruct the ring.
#derive(Debug, Eq)
pub struct ProjectionPhysicalPipeline {
  schedule : ProjectionFoldPipeline
  operands : @physical_tile_ir.OperandStorage
  fragments : @physical_tile_ir.FragmentProgram
  row_domain : @physical_tile_ir.FragmentRowDomain
  effects : ProjectionFoldEffectPlan
  distribution : ProjectionProductFoldDistribution
  sibling_reuse : Bool
  sibling_transport : ProjectionSiblingTransport
  owners_per_group : Int32
  transfer_segments : ReadOnlyArray[ProjectionTransferSegment]
}

///|
pub extend ProjectionPhysicalPipeline with @debug.Debug::{to_repr}

///|
pub extend ProjectionPhysicalPipeline with Eq::{equal, not_equal}

///|
pub fn ProjectionPhysicalPipeline::new(
  schedule : ProjectionFoldPipeline,
  layout : @physical_tile_ir.OperandLayout,
  consumer_groups~ : Int32,
  owners_per_group~ : Int32,
  products~ : Int32,
  execution : ProjectionTransferExecution,
  columns? : Int32,
  output_tiles? : Int32,
  sibling_ownership~ : ProjectionSiblingOwnership = SplitSiblingPlanes,
  sibling_transport~ : ProjectionSiblingTransport = BaselineSiblingTransport,
) -> ProjectionPhysicalPipeline? {
  guard products == 1 || products == 2 else { return None }
  let output_tiles = output_tiles.unwrap_or(schedule.output_tiles())
  guard output_tiles > 0 && output_tiles <= schedule.output_tiles() else {
    return None
  }
  let reuse = if products == 2 && sibling_ownership != CoownedSiblingValues {
    partition_projection_sibling_reuse(
      row_tiles=schedule.row_width() / schedule.tile_width(),
      output_tiles~,
      consumer_groups~,
    )
  } else {
    None
  }
  guard (if columns is Some(_) {
      partition_projection_column_fold(
        schedule.row_width() / schedule.tile_width(),
        output_tiles,
        consumer_groups,
      )
    } else {
      partition_projection_product_fold(
        row_tiles=schedule.row_width() / schedule.tile_width(),
        output_tiles~,
        consumer_groups~,
      )
    })
    is Some(ordinary) else {
    return None
  }
  let distribution = reuse.unwrap_or(ordinary)
  let transport = if products != 2 {
    BaselineSiblingTransport
  } else if sibling_transport == BaselineSiblingTransport {
    if reuse is Some(_) {
      SegmentedSiblingTransport
    } else {
      IndependentSiblingTransport
    }
  } else {
    sibling_transport
  }
  let weight_rows = output_tiles * schedule.tile_width()
  guard owners_per_group > 0 && consumer_groups <= 2147483647 / owners_per_group else {
    return None
  }
  guard @physical_tile_ir.OperandStorage::new(
      layout,
      if products == 2 {
        [schedule.row_width(), weight_rows, weight_rows]
      } else {
        [schedule.row_width(), weight_rows]
      },
      owners=consumer_groups * owners_per_group,
      stages=schedule.stage_count(),
    )
    is Some(operands) else {
    return None
  }
  guard layout.geometry().0 == schedule.transfer_width() else { return None }
  guard transport != SegmentedSiblingTransport ||
    operands.has_concatenated_layout() else {
    return None
  }
  let fragment_rows = distribution.rows_per_group()
  guard fragment_rows > 0 &&
    fragment_rows <= schedule.row_width() / schedule.tile_width() else {
    return None
  }
  let fragment_columns = columns.unwrap_or(
    if reuse is Some(_) {
      1
    } else {
      products
    },
  )
  guard columns is None ||
    (fragment_columns > 0 && fragment_columns <= schedule.output_tiles()) else {
    return None
  }
  guard schedule.fragment_program(rows=fragment_rows, columns=fragment_columns)
    is Some(fragments) else {
    return None
  }
  let transfer_segments = if products == 2 {
    guard partition_projection_transfer_segments(
        [
          operands.region(0).unwrap().ownership().geometry().0,
          operands.region(1).unwrap().ownership().geometry().0,
          operands.region(2).unwrap().ownership().geometry().0,
        ],
        workers=consumer_groups * owners_per_group,
      )
      is Some(segments) else {
      return None
    }
    segments
  } else {
    []
  }
  Some({
    schedule,
    operands,
    fragments,
    row_domain: fragments.row_domain(quantum=schedule.tile_width()).unwrap(),
    distribution,
    effects: schedule.effect_plan(execution),
    sibling_reuse: reuse is Some(_),
    sibling_transport: transport,
    owners_per_group,
    transfer_segments: ReadOnlyArray::from_array(transfer_segments),
  })
}
