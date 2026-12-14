import XCTest
import AVFAudio
import Speech
@testable import TheVoid

/// TestFlight 2612140941 crashed on the first mic buffer: the tap closure was written
/// inside the @MainActor DictationController, inherited main-actor isolation, and
/// Swift 6 trapped when AVAudioEngine called it on its own queue. The simulator flows
/// never deliver a mic buffer, so these install the real tap blocks on a real
/// AVAudioEngine (offline manual rendering) and let AVFAudio call them off the main
/// thread, as it does on a device.
final class DictationThreadingTests: XCTestCase {
    private let format = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1)!

    /// Plays half a second of silence through a running engine with `tap` on the main
    /// mixer. AVFAudio delivers tap buffers on its own realtime messenger queue.
    private func render(through makeTap: (AVAudioFormat) -> AVAudioNodeTapBlock) throws {
        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        // Deliberately the pre-start format, as the controller sees it: on this rig it
        // reports 44.1 kHz and then delivers 48 kHz, which the converter must follow.
        let reported = engine.mainMixerNode.outputFormat(forBus: 0)
        engine.mainMixerNode.installTap(onBus: 0, bufferSize: 1024, format: nil, block: makeTap(reported))
        try engine.start()
        let silence = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 24_000)!
        silence.frameLength = 24_000
        player.scheduleBuffer(silence)
        player.play()
        Thread.sleep(forTimeInterval: 0.8)
        engine.mainMixerNode.removeTap(onBus: 0)
        engine.stop()
    }

    func testAnalyzerTapRunsOnAudioEngineQueue() throws {
        let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: false)!
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        try render { AudioThread.analyzerTap(AudioFormatConverterBox(from: $0, to: target), continuation) }
        continuation.finish()
        let counted = expectation(description: "buffers")
        Task {
            var count = 0
            for await item in stream { count += 1; XCTAssertEqual(item.buffer.format.sampleRate, 16_000) }
            XCTAssertGreaterThan(count, 0, "the engine delivered no buffers; the test proved nothing")
            counted.fulfill()
        }
        wait(for: [counted], timeout: 5)
    }


    func testOwningSourceTapRunsOnAudioEngineQueue() async throws {
        let (stream, continuation) = AsyncThrowingStream<DictationAudioPacket, Error>.makeStream()
        try render { _ in DictationSourceCallback.copyingTap(continuation) }
        continuation.finish()
        var frames: Int64 = 0
        for try await packet in stream { frames += Int64(packet.buffer.frameLength) }
        XCTAssertGreaterThan(frames, 0, "No framework-delivered buffer means no audio-thread evidence")
    }
    func testRecognitionTapRunsOnAudioEngineQueue() throws {
        let request = UncheckedSendableBox(value: SFSpeechAudioBufferRecognitionRequest())
        try render { _ in AudioThread.requestTap(request) }
    }

    func testRecognitionHandlerRunsOffMainThread() {
        let delivered = expectation(description: "delivered")
        let handler = AudioThread.recognitionHandler { transcript, isFinal, hadError in
            XCTAssertNil(transcript); XCTAssertFalse(isFinal); XCTAssertTrue(hadError)
            delivered.fulfill()
        }
        let box = UncheckedSendableBox(value: handler)
        Thread.detachNewThread { box.value(nil, CocoaError(.featureUnsupported)) }
        wait(for: [delivered], timeout: 5)
    }
}
