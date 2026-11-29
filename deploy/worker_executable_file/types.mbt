///|
/// Deployment-supplied worker label; does not authenticate executable bytes.
#derive(Debug, Eq)
pub struct WorkerExecutableDigest(String)

///|
/// Startup file-size ceiling, checked without reading the executable payload.
pub struct WorkerExecutableFileLimits {
  priv maximum_bytes : Int64
}

///|
/// Opaque identity plus the exact pinned executable object used by process
/// activation. The path label is retained only for deployment evidence; it is
/// never reopened to authorize a child.
pub struct WorkerExecutableAdmission {
  priv activation_path : Bytes
  priv digest : WorkerExecutableDigest
  priv handle : @cap.ApprovedExecutableHandle
}

///|
/// Root-free evidence for an offline materialized executable. It deliberately
/// cannot be passed to any live activation API.
pub struct MaterializedWorkerExecutableEvidence {
  priv activation_path : Bytes
  priv digest : WorkerExecutableDigest
}

///|
/// Payload-safe executable admission failures.
#derive(Debug, Eq)
pub(all) suberror WorkerExecutableFileError {
  InvalidPath
  InvalidDigest
  InvalidLimit
  FileUnavailable
  UnsupportedFileType
  FileTooLarge
  FileTruncated
  FileChangedDuringRead
  FileBusy
  FileOperationFailed
  DigestMismatch
  UnsupportedPlatform
}
