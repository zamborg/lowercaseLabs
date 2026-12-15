import AVFoundation
import Foundation
import UIKit

@MainActor protocol PhotoCaptureSource: AnyObject {
    var requiresCameraPermission: Bool { get }
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { get }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { get }
    var fixturePreviewPair: CapturedPhotoPair? { get }
    func start() async throws
    func capture() async throws -> CapturedPhotoPair
    func stop() async
}

enum PhotoCaptureError: Error, Equatable { case unsupported, unavailable, cancelled, timedOut, invalidImage, backCameraStalled, frontCameraStalled }

enum PhotoFixtureImages {
    static func load() throws -> CapturedPhotoPair {
        guard let back = Bundle.main.url(forResource: "photo-back", withExtension: "jpg"),
              let front = Bundle.main.url(forResource: "photo-front", withExtension: "jpg") else { throw PhotoCaptureError.invalidImage }
        return CapturedPhotoPair(backData: try Data(contentsOf: back), frontData: try Data(contentsOf: front))
    }
}

@MainActor final class FixturePhotoCaptureSource: PhotoCaptureSource {
    let requiresCameraPermission = false
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { nil }
    private(set) var fixturePreviewPair: CapturedPhotoPair?
    private var running = false
    func start() async throws {
        fixturePreviewPair = try PhotoFixtureImages.load()
        running = true
    }
    func capture() async throws -> CapturedPhotoPair {
        guard running, let fixturePreviewPair else { throw PhotoCaptureError.unavailable }
        return fixturePreviewPair
    }
    func stop() async { running = false }
}

@MainActor final class LivePhotoCaptureSource: PhotoCaptureSource {
    let requiresCameraPermission = true
    static var isSupported: Bool { AVCaptureMultiCamSession.isMultiCamSupported }
    private var worker: MultiCameraCapture?
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { worker?.backPreview }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { worker?.frontPreview }
    var fixturePreviewPair: CapturedPhotoPair? { nil }
    func start() async throws {
        guard Self.isSupported else { throw PhotoCaptureError.unsupported }
        if worker == nil { worker = MultiCameraCapture() }
        try await worker?.start()
    }
    func capture() async throws -> CapturedPhotoPair {
        guard let worker else { throw PhotoCaptureError.unavailable }
        return try await worker.capture()
    }
    func stop() async { await worker?.stop() }
    deinit { worker?.stopSoon() }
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
    private var generation = 0
    private var lifecycle: PhotoLifecycleObserver?
    var backPreviewLayer: AVCaptureVideoPreviewLayer? { source.backPreviewLayer }
    var frontPreviewLayer: AVCaptureVideoPreviewLayer? { source.frontPreviewLayer }
    var fixturePreviewPair: CapturedPhotoPair? { source.fixturePreviewPair }

    init(source: (any PhotoCaptureSource)? = nil,
         authorization: @escaping () -> AVAuthorizationStatus = { AVCaptureDevice.authorizationStatus(for: .video) },
         requestPermission: @escaping () async -> Bool = { await AVCaptureDevice.requestAccess(for: .video) },
         supportsMultiCam: @escaping () -> Bool = { LivePhotoCaptureSource.isSupported }) {
        self.source = source ?? (ProcessInfo.processInfo.arguments.contains("-photoFixtures") ? FixturePhotoCaptureSource() : LivePhotoCaptureSource())
        self.authorization = authorization
        self.requestPermission = requestPermission
        self.supportsMultiCam = supportsMultiCam
    }
    func start() async {
        guard state != .ready, state != .starting, state != .requestingPermission, state != .capturing, state != .captured else { return }
        generation += 1
        let session = generation
        hintMessage = nil
        lifecycle = PhotoLifecycleObserver { [weak self] background in
            Task { @MainActor [weak self] in
                guard let self, self.generation == session else { return }
                // The system permission alert resigns activity before any camera runs.
                if !background && self.state == .requestingPermission { return }
                await self.stop()
            }
        }
        if source.requiresCameraPermission {
            guard supportsMultiCam() else { state = .unsupported; hintMessage = "Both cameras aren't available on this device."; return }
            var status = authorization()
            if status == .notDetermined {
                state = .requestingPermission
                status = await requestPermission() ? .authorized : .denied
            }
            guard generation == session, !Task.isCancelled else { return }
            guard status == .authorized else {
                state = status == .restricted ? .restricted : .permissionDenied
                hintMessage = status == .restricted ? "Camera access is restricted on this device." : "Camera access is off. Enable it in Settings to take photos."
                return
            }
        }
        state = .starting
        do {
            try await source.start()
            guard generation == session, !Task.isCancelled else { return }
            state = .ready
        } catch {
            guard generation == session else { return }
            await source.stop()
            state = error as? PhotoCaptureError == .unsupported ? .unsupported : .failed
            hintMessage = state == .unsupported ? "Both cameras aren't available on this device." : "Couldn't open both cameras. Try again."
        }
    }
    func capture() async {
        guard state == .ready else { return }
        let session = generation
        state = .capturing
        do {
            let pair = try await source.capture()
            guard generation == session, !Task.isCancelled else { return }
            photo = pair
            await source.stop()
            guard generation == session else { return }
            state = .captured
        } catch {
            guard generation == session else { return }
            await source.stop()
            state = .failed
            hintMessage = switch error as? PhotoCaptureError {
            case .frontCameraStalled: "The front camera didn't respond. Try again."
            case .backCameraStalled: "The back camera didn't respond. Try again."
            default: "Couldn't take both photos. Try again."
            }
        }
    }
    func retake() async { await stop(); photo = nil; await start() }
    func stop() async {
        generation += 1
        lifecycle = nil
        state = .idle
        await source.stop()
    }
}

private final class PhotoLifecycleObserver: @unchecked Sendable {
    private let tokens: [NSObjectProtocol]
    init(_ pause: @escaping @Sendable (Bool) -> Void) {
        tokens = [UIApplication.didEnterBackgroundNotification, UIApplication.willResignActiveNotification].map { name in
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { _ in pause(name == UIApplication.didEnterBackgroundNotification) }
        }
    }
    deinit { for token in tokens { NotificationCenter.default.removeObserver(token) } }
}
