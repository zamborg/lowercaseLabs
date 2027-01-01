import AVFoundation
import UIKit
import XCTest
@testable import TheVoid

final class PhotoCaptureTests: XCTestCase {
    func testVirtualZoomPresetsUseWideLensAsOneTimes() {
        let zoom = PhotoZoom(switchOvers: [2, 10], hasUltraWide: true, range: 1...24)
        XCTAssertEqual(zoom.presets, [1, 2, 10])
        XCTAssertEqual(zoom.wideFactor, 2)
        XCTAssertEqual(zoom.presets.map(zoom.label(for:)), ["0.5×", "1×", "5×"])
    }

    func testWideZoomUsesDigitalPresetAndClampsToDeviceRange() {
        let zoom = PhotoZoom(switchOvers: [], hasUltraWide: false, range: 1...1.5)
        XCTAssertEqual(zoom.presets, [1, 1.5])
        XCTAssertEqual(zoom.clamp(0.5), 1)
        XCTAssertEqual(zoom.clamp(5), 1.5)
        XCTAssertEqual(PhotoZoom(switchOvers: [], hasUltraWide: false, range: 1...1).presets, [1])
        XCTAssertEqual(PhotoZoom(switchOvers: [], hasUltraWide: false, range: 1...8).presets, [1, 2])
    }

    @MainActor func testFixtureZoomStartsWideAndAcceptsClampedSelection() async {
        let controller = PhotoCaptureController(source: FixturePhotoCaptureSource())
        await controller.start()
        XCTAssertEqual(controller.currentZoom, 2)
        await controller.setZoom(4, animated: true)
        XCTAssertEqual(controller.currentZoom, 4)
        await controller.setZoom(0, animated: false)
        XCTAssertEqual(controller.currentZoom, 1)
    }

    @MainActor func testCaptureSnapsZoomToSelectedTargetBeforeRequestingFrames() async {
        let source = InjectedPhotoSource(pair: CapturedPhotoPair(backData: Data(), frontData: Data()))
        source.zoom = PhotoZoom(switchOvers: [2, 4], hasUltraWide: true, range: 1...4)
        let controller = PhotoCaptureController(source: source)
        await controller.start()
        await controller.setZoom(8, animated: true)
        XCTAssertEqual(source.zoomChanges.map(\.animated), [true])

        await controller.capture()

        XCTAssertEqual(source.zoomChanges.map(\.factor), [4, 4])
        XCTAssertEqual(source.zoomChanges.map(\.animated), [true, false])
        XCTAssertEqual(source.zoomChangeCountAtCapture, 2)
        XCTAssertEqual(controller.state, .captured)
    }

    @MainActor func testDeniedAndRestrictedCameraDoNotStartHardware() async {
        for status in [AVAuthorizationStatus.denied, .restricted] {
            let source = InjectedPhotoSource(pair: CapturedPhotoPair(backData: Data(), frontData: Data()), requiresCameraPermission: true)
            var requests = 0
            let controller = PhotoCaptureController(source: source, authorization: { status }, requestPermission: { requests += 1; return true }, supportsMultiCam: { true })
            await controller.start()
            XCTAssertEqual(controller.state, status == .denied ? .permissionDenied : .restricted)
            XCTAssertEqual(source.starts, 0)
            XCTAssertEqual(requests, 0)
            XCTAssertFalse(controller.hintMessage?.isEmpty ?? true)
            await controller.stop()
        }
    }
    @MainActor func testFirstPermissionRequestStartsOnlyOnceAndRetryRecoversFromDenial() async {
        let source = InjectedPhotoSource(pair: CapturedPhotoPair(backData: Data(), frontData: Data()), requiresCameraPermission: true)
        var allowed = false, requests = 0
        let controller = PhotoCaptureController(source: source, authorization: { .notDetermined }, requestPermission: { requests += 1; return allowed }, supportsMultiCam: { true })
        await controller.start()
        XCTAssertEqual(controller.state, .permissionDenied)
        XCTAssertEqual(source.starts, 0)
        allowed = true
        await controller.start(); await controller.start()
        XCTAssertEqual(controller.state, .ready)
        XCTAssertEqual(source.starts, 1)
        XCTAssertEqual(requests, 2)
        await controller.stop()
    }
    @MainActor func testUnsupportedHardwareDoesNotAskForCameraPermission() async {
        let source = InjectedPhotoSource(pair: CapturedPhotoPair(backData: Data(), frontData: Data()), requiresCameraPermission: true)
        var asked = false
        let controller = PhotoCaptureController(source: source, authorization: { .notDetermined }, requestPermission: { asked = true; return true }, supportsMultiCam: { false })
        await controller.start()
        XCTAssertEqual(controller.state, .unsupported)
        XCTAssertEqual(source.starts, 0)
        XCTAssertFalse(asked)
    }
    @MainActor func testCaptureStopsSourceAndDoubleTapProducesOnePair() async {
        let source = InjectedPhotoSource(pair: CapturedPhotoPair(backData: Data([1]), frontData: Data([2])))
        source.captureDelay = .milliseconds(80)
        let controller = PhotoCaptureController(source: source)
        await controller.start()
        let first = Task { await controller.capture() }
        try? await Task.sleep(for: .milliseconds(10))
        await controller.capture(); await first.value
        XCTAssertEqual(source.captures, 1)
        XCTAssertEqual(source.stops, 1)
        XCTAssertEqual(controller.state, .captured)
        XCTAssertEqual(controller.photo, source.pair)
        await controller.stop()
        XCTAssertEqual(controller.photo, source.pair, "Leaving the screen cannot erase an accepted capture")
    }
    @MainActor func testStopDuringSlowStartCannotRestoreReady() async {
        let source = InjectedPhotoSource(pair: CapturedPhotoPair(backData: Data(), frontData: Data()))
        source.startDelay = .milliseconds(80)
        let controller = PhotoCaptureController(source: source)
        let start = Task { await controller.start() }
        try? await Task.sleep(for: .milliseconds(10))
        await controller.stop(); await start.value
        XCTAssertEqual(controller.state, .idle)
        XCTAssertGreaterThan(source.stops, 0)
    }
    @MainActor func testBackgroundStopsBothCamerasWithoutRestarting() async {
        let source = InjectedPhotoSource(pair: CapturedPhotoPair(backData: Data(), frontData: Data()))
        let controller = PhotoCaptureController(source: source)
        await controller.start()
        NotificationCenter.default.post(name: UIApplication.didEnterBackgroundNotification, object: nil)
        try? await Task.sleep(for: .milliseconds(40))
        XCTAssertEqual(source.stops, 1)
        XCTAssertEqual(controller.state, .idle)
        NotificationCenter.default.post(name: UIApplication.didBecomeActiveNotification, object: nil)
        try? await Task.sleep(for: .milliseconds(10))
        XCTAssertEqual(source.starts, 1)
        await controller.stop()
    }

    @MainActor func testFixtureStopPreventsAnotherCaptureAndLeavesAudioSessionAlone() async throws {
        let audio = AVAudioSession.sharedInstance()
        let category = audio.category, mode = audio.mode
        let source = FixturePhotoCaptureSource()
        try await source.start()
        let pair = try await source.capture()
        XCTAssertFalse(pair.backData.isEmpty)
        XCTAssertFalse(pair.frontData.isEmpty)
        await source.stop()
        do { _ = try await source.capture(); XCTFail("Stopped source cannot capture another pair") }
        catch { XCTAssertEqual(error as? PhotoCaptureError, .unavailable) }
        XCTAssertEqual(audio.category, category)
        XCTAssertEqual(audio.mode, mode)
    }
    @MainActor func testRealDualCameraPairOnlyOnSupportedAuthorizedHardware() async throws {
        print("PHOTO_RIG multicam_supported=\(AVCaptureMultiCamSession.isMultiCamSupported) camera_authorization=\(AVCaptureDevice.authorizationStatus(for: .video).rawValue)")
        let devices = AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInWideAngleCamera], mediaType: .video, position: .unspecified).devices
        let back = devices.first { $0.position == .back }
        let front = devices.first { $0.position == .front }
        print("PHOTO_RIG discovered_back=\(back != nil) discovered_front=\(front != nil)")
        guard let back, let front, back.uniqueID != front.uniqueID else {
            throw XCTSkip("Discovery found no distinct back/front camera pair. No real capture was run; fixture capture is not hardware evidence.")
        }
        guard AVCaptureMultiCamSession.isMultiCamSupported else { throw XCTSkip("These cameras do not support simultaneous capture. No real capture was run.") }
        guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else { throw XCTSkip("Camera not already authorized. No real capture was run.") }
        let source = LivePhotoCaptureSource()
        try await source.start()
        do {
            let pair = try await source.capture()
            await source.stop()
            XCTAssertFalse(pair.backData.isEmpty)
            XCTAssertFalse(pair.frontData.isEmpty)
            XCTAssertNotEqual(pair.backData, pair.frontData)
        } catch { await source.stop(); throw error }
    }
}
