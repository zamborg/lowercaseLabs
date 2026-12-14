import AVFAudio
import Foundation

/// Only the audio edge differs between a microphone and a deterministic WAV run.
/// Packets own their samples: AVAudioEngine reuses its tap buffers after callback return.
struct DictationAudioPacket: @unchecked Sendable {
    let buffer: AVAudioPCMBuffer
    var duration: Double { Double(buffer.frameLength) / buffer.format.sampleRate }
}

@MainActor protocol DictationAudioSource: AnyObject {
    var requiresMicrophonePermission: Bool { get }
    func start() throws -> AsyncThrowingStream<DictationAudioPacket, Error>
    func stop()
}

@MainActor final class MicrophoneDictationSource: DictationAudioSource {
    let requiresMicrophonePermission = true
    private var engine: AVAudioEngine?
    private var continuation: AsyncThrowingStream<DictationAudioPacket, Error>.Continuation?

    func start() throws -> AsyncThrowingStream<DictationAudioPacket, Error> {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.record, mode: .measurement, options: .duckOthers)
        try session.setActive(true)
        let engine = AVAudioEngine()
        let format = engine.inputNode.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw CocoaError(.featureUnsupported) }
        let (stream, continuation) = AsyncThrowingStream<DictationAudioPacket, Error>.makeStream()
        self.continuation = continuation
        self.engine = engine
        engine.inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil,
                                    block: DictationSourceCallback.copyingTap(continuation))
        do { engine.prepare(); try engine.start() }
        catch { stop(); throw error }
        return stream
    }

    func stop() {
        if let engine { engine.inputNode.removeTap(onBus: 0); engine.stop() }
        engine = nil
        continuation?.finish()
        continuation = nil
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}

@MainActor final class FixtureDictationSource: DictationAudioSource {
    enum Pace { case realtime, immediate }
    let requiresMicrophonePermission = false
    let url: URL
    let pace: Pace
    private var task: Task<Void, Never>?
    private var continuation: AsyncThrowingStream<DictationAudioPacket, Error>.Continuation?
    init(url: URL, pace: Pace) { self.url = url; self.pace = pace }

    func start() throws -> AsyncThrowingStream<DictationAudioPacket, Error> {
        let file = try AVAudioFile(forReading: url)
        let (stream, continuation) = AsyncThrowingStream<DictationAudioPacket, Error>.makeStream()
        self.continuation = continuation
        task = Task {
            do {
                while !Task.isCancelled, file.framePosition < file.length {
                    guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 1024) else {
                        throw CocoaError(.fileReadCorruptFile)
                    }
                    try file.read(into: buffer)
                    guard buffer.frameLength > 0 else { break }
                    let packet = DictationAudioPacket(buffer: buffer)
                    continuation.yield(packet)
                    if pace == .realtime { try await Task.sleep(for: .seconds(packet.duration)) }
                    else { await Task.yield() }
                }
                continuation.finish()
            } catch { continuation.finish(throwing: error) }
        }
        return stream
    }
    func stop() { task?.cancel(); task = nil; continuation?.finish(); continuation = nil }
}

/// Construct outside @MainActor so Swift 6 permits real-time framework delivery.
enum DictationSourceCallback {
    static func copyingTap(_ continuation: AsyncThrowingStream<DictationAudioPacket, Error>.Continuation) -> AVAudioNodeTapBlock {
        { buffer, _ in
            guard let copy = AVAudioPCMBuffer(pcmFormat: buffer.format, frameCapacity: buffer.frameLength) else { return }
            copy.frameLength = buffer.frameLength
            let source = UnsafeMutableAudioBufferListPointer(buffer.mutableAudioBufferList)
            let destination = UnsafeMutableAudioBufferListPointer(copy.mutableAudioBufferList)
            for (src, dst) in zip(source, destination) {
                if let from = src.mData, let to = dst.mData { memcpy(to, from, Int(src.mDataByteSize)) }
            }
            continuation.yield(DictationAudioPacket(buffer: copy))
        }
    }
}
