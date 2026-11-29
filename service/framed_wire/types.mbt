///|
const ABSOLUTE_MAX_FRAME_BYTES : Int32 = 16777216

///|
const REQUEST_HEADER_BYTES : Int32 = 256

///|
const EVENT_HEADER_BYTES : Int32 = 208

///|
#derive(Debug, Eq)
pub(all) enum FramedWireFrameKind {
  RequestFrame
  EventFrame
}

///|
#derive(Debug, Eq)
pub(all) enum FramedWireRule {
  Magic
  Version
  Kind
  Length
  Checksum
  Flags
  Reserved
  Identity
  Scalar
  Input
  StopTable
  Payload
  CanonicalEncoding
}

///|
#derive(Debug, Eq)
pub(all) enum FramedWireLimitRule {
  FrameBytes
  LunaFramedRequestWorkUnits
  LunaFramedEventWorkUnits
  LunaFramedTextRequestWorkUnits
}

///|
#derive(Debug, Eq)
pub(all) suberror FramedWireError {
  InvalidLimit(FramedWireLimitRule)
  InvalidFrame(frame~ : FramedWireFrameKind, rule~ : FramedWireRule)
  FrameTooLarge(frame~ : FramedWireFrameKind)
  DestinationTooSmall
  EventCreditUnavailable
  RequestReaderIncomplete
  RequestReaderPoisoned
  LunaFramedRequestBusy
  LunaFramedRequestNotReady
  LunaFramedRequestFailed
  LunaFramedRequestStale
  LunaFramedEventBusy
  LunaFramedEventNotReady
  LunaFramedEventFailed
  LunaFramedEventStale
  LunaFramedEventInvalidRange
  LunaFramedTextRequestBusy
  LunaFramedTextRequestNotReady
  LunaFramedTextRequestFailed
  LunaFramedTextRequestStale
  LunaFramedTextRequestInvalidRange
  StaleFrame
}

///|
#derive(Debug, Eq)
pub struct FramedWireLimits {
  priv inference : @inference.InferenceLimits
  priv max_frame_bytes : Int32
}

///|
pub fn FramedWireLimits::new(
  inference : @inference.InferenceLimits,
  max_frame_bytes~ : Int32,
) -> FramedWireLimits raise FramedWireError {
  if max_frame_bytes < REQUEST_HEADER_BYTES ||
    max_frame_bytes > ABSOLUTE_MAX_FRAME_BYTES {
    raise InvalidLimit(FrameBytes)
  }
  { inference, max_frame_bytes, }
}

///|
pub fn FramedWireLimits::inference_limits(
  self : FramedWireLimits,
) -> @inference.InferenceLimits {
  self.inference
}

///|
pub fn FramedWireLimits::max_frame_bytes(self : FramedWireLimits) -> Int32 {
  self.max_frame_bytes
}

///|
pub struct RequestFrameBuffer {
  priv limits : FramedWireLimits
  priv storage : FixedArray[Byte]
  priv scratch : FixedArray[Byte]
  priv request_workspace : LunaFramedRequestWorkspace
  priv mut request : @inference.GenerateRequest?
  priv mut epoch : UInt64
  priv mut length : Int32
}

///|
#valtype
pub struct ValidatedRequestFrame {
  priv owner_ref : RequestFrameBuffer
  priv epoch : UInt64
}

///|
/// One fixed-capacity incremental owner for exactly one canonical request
/// frame. Prefix or frame rejection permanently poisons the owner.
pub struct IncrementalRequestReader {
  priv frame_buffer : RequestFrameBuffer
  priv mut frame : ValidatedRequestFrame?
  priv mut length : Int32
  priv mut declared_length : Int32
  priv mut state : Int32
}

///|
pub struct EventFrameBuffer {
  priv limits : FramedWireLimits
  priv storage : FixedArray[Byte]
  priv scratch : FixedArray[Byte]
  priv mut event : @inference.StreamEvent?
  priv mut epoch : UInt64
  priv mut length : Int32
}

///|
#valtype
pub struct ValidatedEventFrame {
  priv owner_ref : EventFrameBuffer
  priv epoch : UInt64
}
