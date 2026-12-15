import AVFoundation
import XCTest
@testable import TheVoid

/// Hardware timings the device produced but the simulator never could. Frames are
/// labelled "b<n>"/"f<n>" so a test can see exactly which frames were paired.
final class DualFramePairerTests: XCTestCase {
    typealias Pairer = DualFramePairer<String>

    /// Front and back sensors free-run on their own timing, so a delivery usually
    /// carries one camera's frame, offset from the other's by part of a frame.
    func testPairsFreeRunningCamerasDeliveredOneAtATime() {
        var pairer = Pairer()
        pairer.begin(at: 10.0)
        var outcome: Pairer.Outcome?
        for k in 0..<30 where outcome == nil {
            let t = 10.0 + Double(k) / 30
            outcome = pairer.receive(back: .init(time: t, frame: "b\(k)", dropped: false), front: nil)
                ?? pairer.receive(back: nil, front: .init(time: t + 0.012, frame: "f\(k)", dropped: false))
                ?? pairer.tick(now: t + 0.02)
        }
        guard case .pair(let back, let front, let skew) = outcome else {
            return XCTFail("Free-running cameras must still produce a pair, got \(String(describing: outcome))")
        }
        XCTAssertEqual(back, "b0"); XCTAssertEqual(front, "f0")
        XCTAssertLessThanOrEqual(skew, 0.05, "The two photos must come from the same moment")
    }

    /// One camera delivering nothing must fail fast and say which one, not hang
    /// for seconds behind a generic timeout.
    func testStalledCameraFailsWithinOneAndAHalfSecondsAndIsNamed() {
        for stalled in [Pairer.Camera.front, .back] {
            var pairer = Pairer()
            pairer.begin(at: 0)
            var outcome: Pairer.Outcome?
            var failedAt: Double?
            for k in 1...90 where outcome == nil {
                let t = Double(k) / 30
                let sample = Pairer.Sample(time: t, frame: "\(k)", dropped: false)
                outcome = stalled == .front ? pairer.receive(back: sample, front: nil) : pairer.receive(back: nil, front: sample)
                if outcome == nil { outcome = pairer.tick(now: t); if outcome != nil { failedAt = t } }
            }
            guard case .failed(let error) = outcome else { return XCTFail("\(stalled) stall must fail, got \(String(describing: outcome))") }
            XCTAssertEqual(error, stalled == .front ? .frontCameraStalled : .backCameraStalled)
            XCTAssertLessThanOrEqual(failedAt ?? .infinity, 1.5, "A stalled camera must be reported fast")
        }
    }

    /// A frame from before the shutter tap is never used, and a dropped frame never is either.
    func testOnlyFreshUndroppedFramesArePaired() {
        var pairer = Pairer()
        _ = pairer.receive(back: nil, front: .init(time: 4.99, frame: "stale", dropped: false))
        pairer.begin(at: 5.0)
        XCTAssertNil(pairer.receive(back: .init(time: 5.01, frame: "b1", dropped: false), front: nil))
        XCTAssertNil(pairer.receive(back: nil, front: .init(time: 5.02, frame: "dropped", dropped: true)))
        let outcome = pairer.receive(back: nil, front: .init(time: 5.04, frame: "f2", dropped: false))
        guard case .pair(let back, let front, _) = outcome else { return XCTFail("Expected a fresh pair, got \(String(describing: outcome))") }
        XCTAssertEqual(back, "b1"); XCTAssertEqual(front, "f2")
    }

    /// The person sees which camera failed instead of a generic message.
    @MainActor func testStalledCameraHintNamesTheCamera() async {
        let source = StallingSource()
        let controller = PhotoCaptureController(source: source, authorization: { .authorized }, supportsMultiCam: { true })
        await controller.start()
        await controller.capture()
        XCTAssertEqual(controller.state, .failed)
        XCTAssertEqual(controller.hintMessage, "The front camera didn't respond. Try again.")
    }
}

@MainActor private final class StallingSource: PhotoCaptureSource {
    let requiresCameraPermission = true
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    var fixturePreviewPair: CapturedPhotoPair? { nil }
    func start() async throws {}
    func capture() async throws -> CapturedPhotoPair { throw PhotoCaptureError.frontCameraStalled }
    func stop() async {}
}
