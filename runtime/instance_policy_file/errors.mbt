///|
/// Bounded policy-file limit categories.
#derive(Debug, Eq)
pub(all) enum InstancePolicyLimit {
  PolicyBytes
  JsonDepth
}

///|
/// Stable schema sections; no field names or payload text escape.
#derive(Debug, Eq)
pub(all) enum InstancePolicyArea {
  Root
  Tokenizer
  Scheduler
  Cache
  Service
  ExternalProtocol
  OpenAiService
  WorkerProcess
  Restart
  Transport
  Preparation
  Telemetry
}

///|
/// Payload-safe structural failure categories.
#derive(Debug, Eq)
pub(all) enum InstancePolicyIssue {
  ExpectedObject
  ExpectedString
  ExpectedInteger
  ExpectedBoolean
  UnsupportedValue
}

///|
/// Payload-safe approved-file operation categories.
#derive(Debug, Eq)
pub(all) enum InstancePolicyFileOperation {
  BindRoot
  Open
  Snapshot
  Close
}

///|
/// Fail-closed policy snapshot and strict-schema failures.
#derive(Debug, Eq)
pub(all) suberror InstancePolicyFileError {
  InvalidExpectedDigest
  InvalidLimit(InstancePolicyLimit)
  FileUnavailable
  UnsupportedFileType
  FileTooLarge(maximum~ : Int64)
  FileTruncated
  FileChangedDuringRead
  FileBusy(InstancePolicyFileOperation)
  FileOperationFailed(InstancePolicyFileOperation)
  DigestMismatch
  InvalidUtf8
  MalformedJson
  JsonDepthExceeded(maximum~ : Int32)
  DuplicateField(depth~ : Int32, index~ : Int32)
  UnknownField(area~ : InstancePolicyArea, index~ : Int32)
  MissingField(area~ : InstancePolicyArea, index~ : Int32)
  InvalidField(
    area~ : InstancePolicyArea,
    issue~ : InstancePolicyIssue,
    index~ : Int32,
  )
}
