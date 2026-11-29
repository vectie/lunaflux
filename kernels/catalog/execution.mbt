///|
/// Complete semantic ABI attached to one catalog-v3 operation entry.
///
/// The decoder-layer identity is semantic. Persistent KV is passed as exact
/// per-layer Key and Value component bases; ordered page metadata indexes the
/// bound layout without specializing on total physical page count.
#derive(Debug, Eq)
pub struct KernelExecutionSemantics {
  priv kv_layer : @plan.KvLayerId?
  priv runtime_inputs : ReadOnlyArray[@plan.OperationRuntimeInput]
  priv persistent_state : @plan.PersistentStateAccess
  priv kv_layout : PagedKvLayoutContract?
}

///|
/// Capacity-independent physical KV indexing contract for catalog v3.
///
/// Total physical page count is deliberately absent: it sizes admitted
/// component spans but must not specialize kernel indexing.
#derive(Debug, Eq)
pub struct PagedKvLayoutContract {
  priv layout : @plan.KvCacheLayout
  priv stable_version : Int32
  priv tokens_per_page : Int32
}

///|
pub fn PagedKvLayoutContract::new(
  layout~ : @plan.KvCacheLayout,
  stable_version~ : Int32,
  tokens_per_page~ : Int32,
) -> PagedKvLayoutContract raise CatalogError {
  if stable_version <= 0 ||
    stable_version != layout.stable_version() ||
    tokens_per_page <= 0 {
    raise InvalidCatalog(InvalidExecutionSemantics)
  }
  { layout, stable_version, tokens_per_page, }
}

///|
pub fn PagedKvLayoutContract::layout(
  self : PagedKvLayoutContract,
) -> @plan.KvCacheLayout {
  self.layout
}

///|
pub fn PagedKvLayoutContract::stable_version(
  self : PagedKvLayoutContract,
) -> Int32 {
  self.stable_version
}

///|
pub fn PagedKvLayoutContract::tokens_per_page(
  self : PagedKvLayoutContract,
) -> Int32 {
  self.tokens_per_page
}

///|
/// Defensively owns one catalog-v3 live-input contract.
///
/// Operation-specific legality is checked by `CatalogEntry::new_paged_v3`.
pub fn KernelExecutionSemantics::paged_v3(
  kv_layer~ : @plan.KvLayerId?,
  runtime_inputs~ : ArrayView[@plan.OperationRuntimeInput],
  persistent_state~ : @plan.PersistentStateAccess,
  kv_layout~ : PagedKvLayoutContract?,
) -> KernelExecutionSemantics raise CatalogError {
  match persistent_state {
    NoPersistentState =>
      if kv_layout is Some(_) {
        raise InvalidCatalog(InvalidExecutionSemantics)
      }
    KvCacheReadWrite(state_layer) => {
      guard kv_layer is Some(operation_layer) && operation_layer == state_layer else {
        raise InvalidCatalog(InvalidExecutionSemantics)
      }
      if kv_layout is None {
        raise InvalidCatalog(InvalidExecutionSemantics)
      }
    }
  }
  {
    kv_layer,
    runtime_inputs: ReadOnlyArray::from_array(runtime_inputs),
    persistent_state,
    kv_layout,
  }
}

///|
pub fn KernelExecutionSemantics::kv_layer(
  self : KernelExecutionSemantics,
) -> @plan.KvLayerId? {
  self.kv_layer
}

///|
pub fn KernelExecutionSemantics::runtime_inputs(
  self : KernelExecutionSemantics,
) -> ReadOnlyArray[@plan.OperationRuntimeInput] {
  self.runtime_inputs
}

///|
pub fn KernelExecutionSemantics::persistent_state(
  self : KernelExecutionSemantics,
) -> @plan.PersistentStateAccess {
  self.persistent_state
}

///|
pub fn KernelExecutionSemantics::kv_layout(
  self : KernelExecutionSemantics,
) -> PagedKvLayoutContract? {
  self.kv_layout
}

///|
fn runtime_inputs_match(
  actual : ReadOnlyArray[@plan.OperationRuntimeInput],
  expected : ArrayView[@plan.OperationRuntimeInput],
) -> Bool {
  if actual.length() != expected.length() {
    return false
  }
  for index, value in actual {
    if value != expected[index] {
      return false
    }
  }
  true
}

///|
fn paged_semantics_are_legal(
  kind : @plan.OperationKind,
  semantics : KernelExecutionSemantics,
) -> Bool {
  match kind {
    RotaryEmbedding =>
      semantics.kv_layer is Some(_) &&
      runtime_inputs_match(semantics.runtime_inputs, [
        StepCounts,
        QueryPositions,
      ]) &&
      semantics.persistent_state == NoPersistentState &&
      semantics.kv_layout is None
    CausalAttention =>
      match semantics.kv_layer {
        Some(layer) =>
          runtime_inputs_match(semantics.runtime_inputs, [
            StepCounts,
            QueryPositions,
            QueryRowOffsets,
            SequenceLengths,
            PageTableOffsets,
            PageTablePageIndices,
          ]) &&
          semantics.persistent_state == KvCacheReadWrite(layer) &&
          (match semantics.kv_layout {
            Some(contract) =>
              contract.layout == LayerMajorSplitKeyValueV1 &&
              contract.stable_version == 1
            None => false
          })
        None => false
      }
    LanguageModelHead =>
      semantics.kv_layer is None &&
      (
        runtime_inputs_match(semantics.runtime_inputs, [StepCounts]) ||
        runtime_inputs_match(semantics.runtime_inputs, [
          StepCounts,
          QueryRowOffsets,
        ])
      ) &&
      semantics.persistent_state == NoPersistentState &&
      semantics.kv_layout is None
    _ =>
      semantics.kv_layer is None &&
      runtime_inputs_match(semantics.runtime_inputs, [StepCounts]) &&
      semantics.persistent_state == NoPersistentState &&
      semantics.kv_layout is None
  }
}
