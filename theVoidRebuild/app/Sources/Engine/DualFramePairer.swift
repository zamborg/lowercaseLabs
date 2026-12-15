import Foundation

/// The decision of when two camera streams have produced one photo pair, kept free
/// of AVFoundation so it can be tested with the timings real hardware produces.
/// Times are seconds on the session's host clock; `Frame` is whatever the caller keeps.
///
/// The front and back sensors free-run with their own frame timing, so frames are
/// collected per camera as they arrive (never only from one combined delivery) and
/// the freshest pair taken once both are close enough to count as one moment.
struct DualFramePairer<Frame> {
    enum Camera: String { case back, front }
    struct Sample { let time: Double; let frame: Frame; let dropped: Bool }
    enum Outcome {
        case pair(back: Frame, front: Frame, skew: Double)
        case failed(PhotoCaptureError)
    }

    /// Both photos must come from the same moment: well under a blink.
    static var maxSkew: Double { 0.05 }
    /// A camera that has sent nothing for this long after the tap is stalled.
    static var stallAfter: Double { 1.0 }
    /// Frames from both cameras that never line up give up here, never later.
    static var giveUpAfter: Double { 1.5 }

    private var requestedAt: Double?
    private var latestBack: Sample?
    private var latestFront: Sample?
    private(set) var received: [Camera: Int] = [:]
    private(set) var dropped: [Camera: Int] = [:]

    var isWaiting: Bool { requestedAt != nil }

    mutating func begin(at now: Double) {
        requestedAt = now
        latestBack = nil; latestFront = nil // Never a frame from before the tap.
        received = [:]; dropped = [:]
    }
    mutating func cancel() { requestedAt = nil; latestBack = nil; latestFront = nil }

    /// One delivery: it may carry either camera or both.
    mutating func receive(back: Sample?, front: Sample?) -> Outcome? {
        guard requestedAt != nil else { return nil }
        if let back { note(.back, back) }
        if let front { note(.front, front) }
        guard let b = latestBack, let f = latestFront else { return nil }
        let skew = abs(b.time - f.time)
        guard skew <= Self.maxSkew else { return nil } // The next frame from the older side will be closer.
        cancel()
        return .pair(back: b.frame, front: f.frame, skew: skew)
    }

    /// Called periodically while waiting.
    mutating func tick(now: Double) -> Outcome? {
        guard let requestedAt else { return nil }
        let waited = now - requestedAt
        if waited >= Self.stallAfter, latestBack == nil || latestFront == nil {
            let error: PhotoCaptureError = switch (latestBack != nil, latestFront != nil) {
            case (true, false): .frontCameraStalled
            case (false, true): .backCameraStalled
            default: .timedOut
            }
            cancel()
            return .failed(error)
        }
        if waited >= Self.giveUpAfter { cancel(); return .failed(.timedOut) }
        return nil
    }

    private mutating func note(_ camera: Camera, _ sample: Sample) {
        if sample.dropped { dropped[camera, default: 0] += 1; return }
        received[camera, default: 0] += 1
        if camera == .back { latestBack = sample } else { latestFront = sample }
    }
}
