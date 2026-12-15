import Foundation

/// The decision of when two camera streams have produced one photo pair, kept free
/// of AVFoundation so it can be tested with the timings real hardware produces.
/// Times are seconds on the session's host clock; `Frame` is whatever the caller keeps.
struct DualFramePairer<Frame> {
    enum Camera: String { case back, front }
    struct Sample { let time: Double; let frame: Frame; let dropped: Bool }
    enum Outcome {
        case pair(back: Frame, front: Frame, skew: Double)
        case failed(PhotoCaptureError)
    }

    private var requestedAt: Double?

    var isWaiting: Bool { requestedAt != nil }

    mutating func begin(at now: Double) { requestedAt = now }
    mutating func cancel() { requestedAt = nil }

    /// One delivery: a synchronized collection may carry either camera or both.
    mutating func receive(back: Sample?, front: Sample?) -> Outcome? {
        guard requestedAt != nil, let back, let front, !back.dropped, !front.dropped else { return nil }
        let skew = abs(back.time - front.time)
        guard skew <= 1.0 / 30 else { return nil }
        requestedAt = nil
        return .pair(back: back.frame, front: front.frame, skew: skew)
    }

    /// Called periodically while waiting.
    mutating func tick(now: Double) -> Outcome? {
        guard let requestedAt, now - requestedAt >= 3 else { return nil }
        self.requestedAt = nil
        return .failed(.timedOut)
    }
}
