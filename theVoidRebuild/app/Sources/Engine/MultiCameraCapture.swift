import AVFoundation
import CoreImage
import Foundation
import os

/// Readable from a sysdiagnose or Console: subsystem com.lowercaselabs.void, category camera.
private let cameraLog = Logger(subsystem: "com.lowercaselabs.void", category: "camera")

/// All session mutations run on sessionQueue. Frames and the pending capture belong
/// to frameQueue. Neither queue uses the application's audio session.
/// This class is deliberately nonisolated: AVFoundation invokes its delegate off-main.
/// Each camera has its own sample-buffer delegate (as in Apple's AVMultiCamPiP): the
/// front and back sensors free-run, so frames are paired by DualFramePairer rather
/// than by requiring both in one synchronizer delivery.
final class MultiCameraCapture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureMultiCamSession()
    let backPreview: AVCaptureVideoPreviewLayer
    let frontPreview: AVCaptureVideoPreviewLayer
    private let sessionQueue = DispatchQueue(label: "void.camera.session", qos: .userInitiated)
    private let frameQueue = DispatchQueue(label: "void.camera.frames", qos: .userInitiated)
    private let backOutput = AVCaptureVideoDataOutput()
    private let frontOutput = AVCaptureVideoDataOutput()
    private var observers: [NSObjectProtocol] = []
    private var rearDevice: AVCaptureDevice?
    private var pending: (id: UUID, continuation: CheckedContinuation<CapturedPhotoPair, Error>)?
    private var pairer = DualFramePairer<CMSampleBuffer>()
    private lazy var renderer = CIContext(options: [.useSoftwareRenderer: true, .cacheIntermediates: false])

    override init() {
        session.usesApplicationAudioSession = false
        session.automaticallyConfiguresApplicationAudioSession = false
        backPreview = AVCaptureVideoPreviewLayer(sessionWithNoConnection: session)
        frontPreview = AVCaptureVideoPreviewLayer(sessionWithNoConnection: session)
        super.init()
    }
    func start() async throws -> PhotoZoom {
        try await withCheckedThrowingContinuation { (reply: CheckedContinuation<PhotoZoom, Error>) in
            sessionQueue.async { [self] in
                do {
                    let zoom: PhotoZoom
                    if let rearDevice {
                        if !session.isRunning { session.startRunning() }
                        guard session.isRunning else { cameraLog.error("start: session did not run"); throw PhotoCaptureError.unavailable }
                        zoom = Self.zoom(for: rearDevice)
                        try applyZoom(zoom.wideFactor, to: rearDevice, animated: false)
                    } else {
                        let (device, configuration) = try configureAndStart()
                        rearDevice = device
                        zoom = configuration
                        observeSession()
                    }
                    cameraLog.info("start: running")
                    reply.resume(returning: zoom)
                } catch { reply.resume(throwing: error) }
            }
        }
    }

    func setZoom(_ factor: CGFloat, animated: Bool) async {
        await withCheckedContinuation { (reply: CheckedContinuation<Void, Never>) in
            sessionQueue.async { [self] in
                defer { reply.resume() }
                guard session.isRunning, let rearDevice else { return }
                do { try applyZoom(factor, to: rearDevice, animated: animated) }
                catch { cameraLog.error("zoom: \(error.localizedDescription, privacy: .public)") }
            }
        }
    }

    private static func zoom(for device: AVCaptureDevice) -> PhotoZoom {
        PhotoZoom(
            switchOvers: device.virtualDeviceSwitchOverVideoZoomFactors.map { CGFloat($0.doubleValue) },
            hasUltraWide: device.constituentDevices.contains { $0.deviceType == .builtInUltraWideCamera },
            range: device.minAvailableVideoZoomFactor...device.maxAvailableVideoZoomFactor
        )
    }

    private func applyZoom(_ factor: CGFloat, to device: AVCaptureDevice, animated: Bool) throws {
        try device.lockForConfiguration()
        defer { device.unlockForConfiguration() }
        let factor = min(max(factor, device.minAvailableVideoZoomFactor), device.maxAvailableVideoZoomFactor)
        device.cancelVideoZoomRamp()
        if animated {
            device.ramp(toVideoZoomFactor: factor, withRate: 8)
        } else {
            device.videoZoomFactor = factor
        }
    }
    func stop() async {
        await withCheckedContinuation { reply in
            sessionQueue.async { [self] in
                if session.isRunning { session.stopRunning() }
                frameQueue.async { [self] in finish(.failure(PhotoCaptureError.cancelled)); reply.resume() }
            }
        }
    }
    func stopSoon() { sessionQueue.async { [self] in if session.isRunning { session.stopRunning() }; frameQueue.async { [self] in finish(.failure(PhotoCaptureError.cancelled)) } } }

    func capture() async throws -> CapturedPhotoPair {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { reply in
                frameQueue.async { [self] in
                    guard session.isRunning, pending == nil else { reply.resume(throwing: PhotoCaptureError.unavailable); return }
                    let id = UUID()
                    pending = (id, reply)
                    pairer.begin(at: Self.hostNow())
                    cameraLog.info("capture: requested")
                    scheduleTick(id)
                }
            }
        } onCancel: {
            self.frameQueue.async { self.finish(.failure(PhotoCaptureError.cancelled)) }
        }
    }

    private func configureAndStart() throws -> (AVCaptureDevice, PhotoZoom) {
        guard let front = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) else {
            throw PhotoCaptureError.unsupported
        }
        let types: [AVCaptureDevice.DeviceType] = [.builtInTripleCamera, .builtInDualWideCamera, .builtInDualCamera, .builtInWideAngleCamera]
        let discovery = AVCaptureDevice.DiscoverySession(deviceTypes: types, mediaType: .video, position: .unspecified)
        var lastError: any Error = PhotoCaptureError.unsupported
        for type in types {
            guard let back = AVCaptureDevice.default(type, for: .video, position: .back) else { continue }
            if back.isVirtualDevice && !discovery.supportedMultiCamDeviceSets.contains(where: { $0.contains(back) && $0.contains(front) }) { continue }
            for width in [1920, 1280, 640] {
                do {
                    try configure(back: back, front: front, maxWidth: width)
                    guard session.hardwareCost <= 1, session.systemPressureCost <= 1 else { continue }
                    session.startRunning()
                    guard session.isRunning else { lastError = PhotoCaptureError.unavailable; continue }
                    let zoom = Self.zoom(for: back)
                    try applyZoom(zoom.wideFactor, to: back, animated: false)
                    cameraLog.info("start: configured hardwareCost=\(self.session.hardwareCost, privacy: .public) systemPressureCost=\(self.session.systemPressureCost, privacy: .public)")
                    return (back, zoom)
                } catch {
                    if session.isRunning { session.stopRunning() }
                    lastError = error
                }
            }
        }
        cameraLog.error("start: no usable multi-cam configuration")
        throw lastError
    }

    private func configure(back: AVCaptureDevice, front: AVCaptureDevice, maxWidth: Int) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        backOutput.setSampleBufferDelegate(nil, queue: nil)
        frontOutput.setSampleBufferDelegate(nil, queue: nil)
        for connection in session.connections { session.removeConnection(connection) }
        for input in session.inputs { session.removeInput(input) }
        for output in session.outputs { session.removeOutput(output) }
        try connect(back, output: backOutput, preview: backPreview, maxWidth: maxWidth)
        try connect(front, output: frontOutput, preview: frontPreview, maxWidth: maxWidth)
        backOutput.setSampleBufferDelegate(self, queue: frameQueue)
        frontOutput.setSampleBufferDelegate(self, queue: frameQueue)
    }
    private func connect(_ device: AVCaptureDevice, output: AVCaptureVideoDataOutput, preview: AVCaptureVideoPreviewLayer, maxWidth: Int) throws {
        let formats = device.formats.filter {
            let d = CMVideoFormatDescriptionGetDimensions($0.formatDescription)
            return $0.isMultiCamSupported && d.width <= maxWidth && d.height <= 1080 &&
                $0.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= 30 && $0.maxFrameRate >= 30 }
        }.sorted {
            let a = CMVideoFormatDescriptionGetDimensions($0.formatDescription), b = CMVideoFormatDescriptionGetDimensions($1.formatDescription)
            return Int(a.width) * Int(a.height) > Int(b.width) * Int(b.height)
        }
        guard let format = formats.first else {
            cameraLog.error("configure: no multi-cam format for \(device.position == .front ? "front" : "back", privacy: .public) maxWidth=\(maxWidth, privacy: .public)")
            throw PhotoCaptureError.unsupported
        }
        let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
        cameraLog.info("configure: \(device.position == .front ? "front" : "back", privacy: .public) format \(dims.width, privacy: .public)x\(dims.height, privacy: .public)")
        try device.lockForConfiguration()
        device.activeFormat = format
        device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
        device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
        device.unlockForConfiguration()
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw PhotoCaptureError.unsupported }
        session.addInputWithNoConnections(input)
        output.alwaysDiscardsLateVideoFrames = true
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        guard session.canAddOutput(output) else { throw PhotoCaptureError.unsupported }
        session.addOutputWithNoConnections(output)
        guard let port = input.ports.first(where: { $0.mediaType == .video }) else { throw PhotoCaptureError.unavailable }
        let connection = AVCaptureConnection(inputPorts: [port], output: output)
        let previewConnection = AVCaptureConnection(inputPort: port, videoPreviewLayer: preview)
        for c in [connection, previewConnection] {
            guard session.canAddConnection(c) else { throw PhotoCaptureError.unsupported }
            session.addConnection(c)
            if c.isVideoRotationAngleSupported(90) { c.videoRotationAngle = 90 }
            if c.isVideoMirroringSupported {
                c.automaticallyAdjustsVideoMirroring = false
                c.isVideoMirrored = device.position == .front
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard pending != nil else { return }
        let sample = DualFramePairer<CMSampleBuffer>.Sample(time: CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer)), frame: sampleBuffer, dropped: false)
        handle(output === backOutput ? pairer.receive(back: sample, front: nil) : pairer.receive(back: nil, front: sample))
    }
    func captureOutput(_ output: AVCaptureOutput, didDrop sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard pending != nil else { return }
        let sample = DualFramePairer<CMSampleBuffer>.Sample(time: CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer)), frame: sampleBuffer, dropped: true)
        _ = output === backOutput ? pairer.receive(back: sample, front: nil) : pairer.receive(back: nil, front: sample)
    }
    private func observeSession() {
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil) { note in
                let error = note.userInfo?[AVCaptureSessionErrorKey] as? NSError
                cameraLog.error("session: runtime error \(error?.domain ?? "?", privacy: .public) \(error?.code ?? 0, privacy: .public)")
            },
            center.addObserver(forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil) { note in
                let reason = (note.userInfo?[AVCaptureSessionInterruptionReasonKey] as? Int) ?? -1
                cameraLog.error("session: interrupted reason=\(reason, privacy: .public)")
            },
        ]
    }
    private static func hostNow() -> Double { CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock())) }
    private func scheduleTick(_ id: UUID) {
        frameQueue.asyncAfter(deadline: .now() + 0.1) { [self] in
            guard pending?.id == id else { return }
            if let outcome = pairer.tick(now: Self.hostNow()) { handle(outcome) } else { scheduleTick(id) }
        }
    }
    private func handle(_ outcome: DualFramePairer<CMSampleBuffer>.Outcome?) {
        switch outcome {
        case nil: return
        case .failed(let error):
            cameraLog.error("capture: failed \(String(describing: error), privacy: .public) back=\(self.pairer.received[.back] ?? 0, privacy: .public)/\(self.pairer.dropped[.back] ?? 0, privacy: .public)dropped front=\(self.pairer.received[.front] ?? 0, privacy: .public)/\(self.pairer.dropped[.front] ?? 0, privacy: .public)dropped")
            finish(.failure(error))
        case .pair(let back, let front, let skew):
            cameraLog.info("capture: paired skew_ms=\(skew * 1000, privacy: .public)")
            do {
                let pair = CapturedPhotoPair(backData: try imageData(back), frontData: try imageData(front))
                #if DEBUG
                print("PHOTO_CAPTURE synchronized_pair_skew_ms=\(skew * 1000)")
                #endif
                finish(.success(pair))
            } catch {
                cameraLog.error("capture: encoding failed \(String(describing: error), privacy: .public)")
                finish(.failure(error))
            }
        }
    }
    private func imageData(_ sample: CMSampleBuffer) throws -> Data {
        guard let buffer = CMSampleBufferGetImageBuffer(sample),
              let image = renderer.createCGImage(CIImage(cvPixelBuffer: buffer), from: CIImage(cvPixelBuffer: buffer).extent) else { throw PhotoCaptureError.invalidImage }
        return try PhotoImageProcessor.encoded(image, type: .jpeg)
    }
    private func finish(_ result: Result<CapturedPhotoPair, Error>) {
        guard let request = pending else { return }
        pending = nil // Release ownership before resuming the caller.
        pairer.cancel()
        request.continuation.resume(with: result)
    }
}
