import AVFAudio
import XCTest
@testable import TheVoid

final class DictationAudioSourceTests: XCTestCase {
    @MainActor func testImmediateFixturesReadEveryFrameIncludingEmptyAndSilence() async throws {
        for name in ["short", "pause", "long", "silence", "empty"] {
            let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "dictation-\(name)", withExtension: "wav"))
            let file = try AVAudioFile(forReading: url)
            let source = FixtureDictationSource(url: url, pace: .immediate)
            var frames: Int64 = 0
            let converter = AudioFormatConverterBox(from: file.processingFormat,
                to: AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1)!)
            for try await packet in try source.start() {
                frames += Int64(packet.buffer.frameLength)
                let converted = try XCTUnwrap(converter.convert(packet.buffer))
                XCTAssertEqual(converted.format.sampleRate, 48_000)
                XCTAssertGreaterThan(converted.frameLength, 0)
            }
            XCTAssertEqual(frames, file.length, "Fixture source must neither drop nor repeat samples: \(name)")
            source.stop()
        }
    }
    @MainActor func testRealtimeFixturePacesRatherThanDumpingAudio() async throws {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "dictation-silence", withExtension: "wav"))
        let source = FixtureDictationSource(url: url, pace: .realtime)
        let start = ContinuousClock.now
        for try await _ in try source.start() { }
        XCTAssertGreaterThanOrEqual(start.duration(to: .now), .seconds(1.9))
        source.stop()
    }
    @MainActor func testEmptyFixtureEndsControllerWithoutARecognizerOrStuckState() async throws {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "dictation-empty", withExtension: "wav"))
        let controller = DictationController(audioSource: FixtureDictationSource(url: url, pace: .immediate))
        controller.toggle(currentText: "kept", selection: NSRange(location: 4, length: 0)) { _, _ in XCTFail("Empty audio cannot change text") }
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertFalse(controller.isListening)
        XCTAssertFalse(controller.isFinishing)
        XCTAssertNil(controller.recognizerUsed)
    }
    func testTapCopiesSamplesBeforeFrameworkReusesBuffer() async throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 32)!
        buffer.frameLength = 32
        buffer.floatChannelData![0][0] = 0.75
        let (stream, continuation) = AsyncThrowingStream<DictationAudioPacket, Error>.makeStream()
        let callback = DictationSourceCallback.copyingTap(continuation)
        callback(buffer, AVAudioTime(sampleTime: 0, atRate: 16_000))
        buffer.floatChannelData![0][0] = -0.5
        continuation.finish()
        var packets = 0
        for try await packet in stream { packets += 1; XCTAssertEqual(packet.buffer.floatChannelData![0][0], 0.75) }
        XCTAssertEqual(packets, 1)
    }
}
