import AVFoundation
import CoreImage
import Foundation

/// All session mutations run on sessionQueue. Synchronized samples/pending capture
/// belong to frameQueue. Neither queue uses the application's audio session.
/// This class is deliberately nonisolated: AVFoundation invokes its delegate off-main.
final class MultiCameraCapture: NSObject, AVCaptureDataOutputSynchronizerDelegate, @unchecked Sendable {
    let session = AVCaptureMultiCamSession()
    let backPreview: AVCaptureVideoPreviewLayer
    let frontPreview: AVCaptureVideoPreviewLayer
    private let sessionQueue = DispatchQueue(label: "void.camera.session", qos: .userInitiated)
    private let frameQueue = DispatchQueue(label: "void.camera.frames", qos: .userInitiated)
    private let backOutput = AVCaptureVideoDataOutput()
    private let frontOutput = AVCaptureVideoDataOutput()
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private var configured = false
    private var pending: (id: UUID, continuation: CheckedContinuation<CapturedPhotoPair, Error>)?
    private lazy var renderer = CIContext(options: [.useSoftwareRenderer: true, .cacheIntermediates: false])

    override init() {
        session.usesApplicationAudioSession = false
        session.automaticallyConfiguresApplicationAudioSession = false
        backPreview = AVCaptureVideoPreviewLayer(sessionWithNoConnection: session)
        frontPreview = AVCaptureVideoPreviewLayer(sessionWithNoConnection: session)
        super.init()
    }
    func start() async throws {
        try await withCheckedThrowingContinuation { (reply: CheckedContinuation<Void, Error>) in
            sessionQueue.async { [self] in
                do {
                    if !configured {
                        for width in [1920, 1280, 640] {
                            try configure(maxWidth: width)
                            if session.hardwareCost <= 1, session.systemPressureCost <= 1 { configured = true; break }
                        }
                        guard configured else { throw PhotoCaptureError.unsupported }
                    }
                    if !session.isRunning { session.startRunning() }
                    guard session.isRunning else { throw PhotoCaptureError.unavailable }
                    reply.resume()
                } catch { reply.resume(throwing: error) }
            }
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
                    frameQueue.asyncAfter(deadline: .now() + 3) { [self] in
                        if pending?.id == id { finish(.failure(PhotoCaptureError.timedOut)) }
                    }
                }
            }
        } onCancel: {
            self.frameQueue.async { self.finish(.failure(PhotoCaptureError.cancelled)) }
        }
    }

    private func configure(maxWidth: Int) throws {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        synchronizer?.setDelegate(nil, queue: nil)
        synchronizer = nil
        for connection in session.connections { session.removeConnection(connection) }
        for input in session.inputs { session.removeInput(input) }
        for output in session.outputs { session.removeOutput(output) }
        guard let back = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let front = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front) else { throw PhotoCaptureError.unsupported }
        try connect(back, output: backOutput, preview: backPreview, maxWidth: maxWidth)
        try connect(front, output: frontOutput, preview: frontPreview, maxWidth: maxWidth)
        let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [backOutput, frontOutput])
        sync.setDelegate(self, queue: frameQueue)
        synchronizer = sync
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
        guard let format = formats.first else { throw PhotoCaptureError.unsupported }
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

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer, didOutput collection: AVCaptureSynchronizedDataCollection) {
        guard pending != nil,
              let back = collection.synchronizedData(for: backOutput) as? AVCaptureSynchronizedSampleBufferData,
              let front = collection.synchronizedData(for: frontOutput) as? AVCaptureSynchronizedSampleBufferData,
              !back.sampleBufferWasDropped, !front.sampleBufferWasDropped else { return }
        let b = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(back.sampleBuffer))
        let f = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(front.sampleBuffer))
        // Both images must belong to the same 30fps frame window; never use a
        // previously cached front image or two independent still-photo requests.
        guard abs(b - f) <= 1.0 / 30 else { return }
        do {
            let pair = CapturedPhotoPair(backData: try imageData(back.sampleBuffer), frontData: try imageData(front.sampleBuffer))
            #if DEBUG
            print("PHOTO_CAPTURE synchronized_pair_skew_ms=\(abs(b - f) * 1000)")
            #endif
            finish(.success(pair))
        } catch { finish(.failure(error)) }
    }
    private func imageData(_ sample: CMSampleBuffer) throws -> Data {
        guard let buffer = CMSampleBufferGetImageBuffer(sample),
              let image = renderer.createCGImage(CIImage(cvPixelBuffer: buffer), from: CIImage(cvPixelBuffer: buffer).extent) else { throw PhotoCaptureError.invalidImage }
        return try PhotoImageProcessor.encoded(image, type: .jpeg)
    }
    private func finish(_ result: Result<CapturedPhotoPair, Error>) {
        guard let request = pending else { return }
        pending = nil // Release ownership before resuming the caller.
        request.continuation.resume(with: result)
    }
}
