///|
/// Typed operator projection constructed only from admitted topology and
/// capacity evidence.
#derive(Debug, Eq)
pub struct TensorParallelCapacityReport {
  priv admission : @tensor_parallel_admission.TensorParallelRuntimeAdmission
}
