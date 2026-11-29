///|
/// Bounded CUDA loader state. Numeric driver codes and vendor messages never
/// enter this representation.
#derive(Debug, Eq)
pub(all) enum DriverAvailability {
  Available
  UnsupportedPlatform
  DriverLibraryMissing
  DriverAbiIncomplete
  DriverInitializationFailed
  NoDevices
  InventoryFailed
}

///|
#derive(Debug, Eq)
pub struct DriverInventory {
  availability : DriverAvailability
  driver_version : Int32
  device_count : Int32
  cublas_lt_available : Bool
}

///|
pub fn DriverInventory::availability(
  self : DriverInventory,
) -> DriverAvailability {
  self.availability
}

///|
pub fn DriverInventory::driver_version(self : DriverInventory) -> Int32 {
  self.driver_version
}

///|
pub fn DriverInventory::device_count(self : DriverInventory) -> Int32 {
  self.device_count
}

///|
pub fn DriverInventory::cublas_lt_available(self : DriverInventory) -> Bool {
  self.cublas_lt_available
}

///|
#derive(Debug, Eq)
pub struct RawDeviceInfo {
  total_memory_bytes : Int64
  compute_major : Int32
  compute_minor : Int32
  supports_bf16 : Bool
  cublas_lt_available : Bool
  name : String
  uuid : String
  pci : String
}

///|
pub fn RawDeviceInfo::total_memory_bytes(self : RawDeviceInfo) -> Int64 {
  self.total_memory_bytes
}

///|
pub fn RawDeviceInfo::compute_major(self : RawDeviceInfo) -> Int32 {
  self.compute_major
}

///|
pub fn RawDeviceInfo::compute_minor(self : RawDeviceInfo) -> Int32 {
  self.compute_minor
}

///|
pub fn RawDeviceInfo::supports_bf16(self : RawDeviceInfo) -> Bool {
  self.supports_bf16
}

///|
pub fn RawDeviceInfo::cublas_lt_available(self : RawDeviceInfo) -> Bool {
  self.cublas_lt_available
}

///|
pub fn RawDeviceInfo::name(self : RawDeviceInfo) -> String {
  self.name
}

///|
pub fn RawDeviceInfo::uuid(self : RawDeviceInfo) -> String {
  self.uuid
}

///|
pub fn RawDeviceInfo::pci(self : RawDeviceInfo) -> String {
  self.pci
}

///|
#derive(Debug, Eq)
pub(all) enum CudaOperation {
  DeviceInventory
  DevicePeerAccess
  ContextCreate
  ContextClose
  StreamCreate
  StreamClose
  StreamSynchronize
  EventCreate
  EventClose
  EventRecord
  StreamWaitEvent
  EventSynchronize
  EventElapsed
  AllocationCreate
  AllocationClose
  AllocationLeaseCreate
  AllocationLeaseClose
  AllocationRegionValidate
  CopyToDevice
  CopyToHost
  DeviceCopyCreate
  DeviceCopySubmit
  DeviceCopyPoll
  DeviceCopyWait
  DeviceCopyClose
  StreamingTransfer
  ModuleLoad
  ModuleClose
  FunctionLoad
  FunctionClose
  AotKernelLaunch
  OrderedExecutorCreate
  OrderedExecutorEnqueue
  OrderedExecutorGraphLaunch
  OrderedExecutorRecord
  OrderedExecutorPoll
  OrderedExecutorWait
  OrderedExecutorAbort
  OrderedExecutorReset
  OrderedExecutorClose
  CublasLtCreate
  CublasLtClose
  Bf16GemmPlanCreate
  Bf16GemmPlanClose
  Bf16GemmRun
}

///|
/// Startup-only policy for one already authenticated immutable launch list.
/// The native executor never changes nodes, pointers, or dimensions after
/// construction.
#derive(Debug, Eq)
pub(all) enum OrderedExecutorPolicy {
  OrderedExecutorEagerOnly
  OrderedExecutorCaptureRequired
  OrderedExecutorCaptureWithEagerFallback
}

///|
/// Actual immutable execution mode selected during native construction.
#derive(Debug, Eq)
pub(all) enum OrderedExecutorMode {
  OrderedExecutorEager
  OrderedExecutorCaptured
}

///|
/// Payload-safe internal failure. It deliberately omits CUDA result numbers,
/// native pointers, library paths, and vendor-provided strings.
#derive(Debug, Eq)
pub(all) suberror CudaError {
  Unavailable(CudaOperation)
  InvalidArgument(CudaOperation)
  Closed(CudaOperation)
  Busy(CudaOperation)
  DriverFailure(CudaOperation)
  HostAllocationFailed(CudaOperation)
  SizeOverflow(CudaOperation)
  Unsupported(CudaOperation)
  InvalidOutput(CudaOperation)
}
