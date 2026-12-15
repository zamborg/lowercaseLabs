import AVFoundation
import Foundation

@MainActor protocol PhotoCaptureSource: AnyObject {
    var requiresCameraPermission: Bool { get }
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { get }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { get }
    var fixturePreviewPair: CapturedPhotoPair? { get }
    func start() async throws
    func capture() async throws -> CapturedPhotoPair
    func stop() async
}

enum PhotoCaptureError: Error, Equatable { case unsupported, unavailable, cancelled, timedOut, invalidImage }

@MainActor final class FixturePhotoCaptureSource: PhotoCaptureSource {
    let requiresCameraPermission = false
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    private(set) var fixturePreviewPair: CapturedPhotoPair?
    func start() async throws {
        guard let back = Bundle.main.url(forResource: "photo-back", withExtension: "jpg"),
              let front = Bundle.main.url(forResource: "photo-front", withExtension: "jpg") else { throw PhotoCaptureError.invalidImage }
        fixturePreviewPair = CapturedPhotoPair(backData: try Data(contentsOf: back), frontData: try Data(contentsOf: front))
    }
    func capture() async throws -> CapturedPhotoPair {
        guard let fixturePreviewPair else { throw PhotoCaptureError.unavailable }
        return fixturePreviewPair
    }
    func stop() async { }
}

@MainActor final class LivePhotoCaptureSource: PhotoCaptureSource {
    let requiresCameraPermission = true
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    var fixturePreviewPair: CapturedPhotoPair? { nil }
    func start() async throws { throw PhotoCaptureError.unsupported }
    func capture() async throws -> CapturedPhotoPair { throw PhotoCaptureError.unsupported }
    func stop() async { }
}

@MainActor @Observable final class PhotoCaptureController {
    enum State: Equatable { case idle, requestingPermission, starting, ready, capturing, captured, permissionDenied, restricted, unsupported, failed }
    private(set) var state: State = .idle
    private(set) var photo: CapturedPhotoPair?
    private(set) var hintMessage: String?
    private let source: any PhotoCaptureSource
    private let authorization: () -> AVAuthorizationStatus
    private let requestPermission: () async -> Bool
    private let supportsMultiCam: () -> Bool
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { source.backPreviewLayer }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { source.frontPreviewLayer }
    var fixturePreviewPair: CapturedPhotoPair? { source.fixturePreviewPair }

    init(source: (any PhotoCaptureSource)? = nil,
         authorization: @escaping () -> AVAuthorizationStatus = { AVCaptureDevice.authorizationStatus(for: .video) },
         requestPermission: @escaping () async -> Bool = { await AVCaptureDevice.requestAccess(for: .video) },
         supportsMultiCam: @escaping () -> Bool = { AVCaptureMultiCamSession.isMultiCamSupported }) {
        self.source = source ?? (ProcessInfo.processInfo.arguments.contains("-photoFixtures") ? FixturePhotoCaptureSource() : LivePhotoCaptureSource())
        self.authorization = authorization
        self.requestPermission = requestPermission
        self.supportsMultiCam = supportsMultiCam
    }
    func start() async {
        state = .starting
        do { try await source.start(); state = .ready }
        catch { state = .unsupported; hintMessage = "Both cameras aren't available on this device." }
    }
    func capture() async {
        state = .capturing
        do { photo = try await source.capture(); state = .captured }
        catch { state = .failed; hintMessage = "Couldn't take both photos. Try again." }
    }
    func retake() async { photo = nil; await start() }
    func stop() async { await source.stop(); state = .idle }
}
