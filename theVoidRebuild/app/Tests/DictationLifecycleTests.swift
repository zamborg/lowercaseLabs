#if DEBUG // uses DEBUG-only test hooks on DictationController/AudioThread; unit tests run in Debug
import XCTest
import AVFAudio
import UIKit
import Speech
@testable import TheVoid

final class DictationLifecycleTests: XCTestCase {
    @MainActor func testSecondTapDuringStartupStopsInsteadOfStartingAnotherSession() {
        let controller = DictationController()
        defer { controller.stop() }
        controller.toggle(currentText: "", selection: NSRange(location: 0, length: 0)) { _, _ in }
        // No actor turn has elapsed: permissions/setup cannot have completed.
        XCTAssertTrue(controller.isListening, "The mic must become stoppable synchronously, before permissions/setup")
        controller.toggle(currentText: "", selection: NSRange(location: 0, length: 0)) { _, _ in }
        XCTAssertFalse(controller.isListening, "A second tap must stop the pending start")
    }
    @MainActor func testRecognitionErrorStopsWithRecoverableHint() {
        let controller = DictationController()
        controller.toggle(currentText: "kept", selection: NSRange(location: 4, length: 0)) { _, _ in }
        controller.receiveLegacyTranscript(nil, isFinal: false, hadError: true)
        XCTAssertFalse(controller.isListening)
        XCTAssertFalse(controller.hintMessage?.isEmpty ?? true, "A failed recognizer must explain why the microphone stopped")
        controller.toggle(currentText: "kept", selection: NSRange(location: 4, length: 0)) { _, _ in }
        XCTAssertTrue(controller.isListening, "An error must permit a fresh tap")
        controller.cancel()
    }

    @MainActor func testStopDrainsFinalWordsBeforeFinishing() async {
        let controller = DictationController()
        var text = ""
        controller.toggle(currentText: text, selection: NSRange(location: 0, length: 0)) { range, replacement in
            text = (text as NSString).replacingCharacters(in: range, with: replacement)
        }
        controller.receiveLegacyTranscript("Hello", isFinal: false, hadError: false)
        controller.stop()
        XCTAssertFalse(controller.isListening)
        XCTAssertTrue(controller.isFinishing, "Stop must drain rather than discard the decoder")
        controller.receiveLegacyTranscript("Hello world", isFinal: true, hadError: false)
        await controller.finish()
        XCTAssertEqual(text, "Hello world", "Final words arriving after stop must survive")
        XCTAssertFalse(controller.isFinishing)
        controller.cancel()
    }

    @MainActor func testFinalUtteranceDoesNotTurnOffMicrophone() {
        let controller = DictationController()
        var text = ""
        controller.toggle(currentText: text, selection: NSRange(location: 0, length: 0)) { range, replacement in
            text = (text as NSString).replacingCharacters(in: range, with: replacement)
        }
        controller.receiveLegacyTranscript("First sentence.", isFinal: true, hadError: false)
        XCTAssertTrue(controller.isListening, "A pause or recognizer cap must not turn off the user's microphone")
        controller.receiveLegacyTranscript("Second sentence.", isFinal: true, hadError: false)
        XCTAssertEqual(text, "First sentence. Second sentence.")
        controller.cancel()
    }

    @MainActor func testRuntimeFallbackKeepsOneActiveSessionAndReplacesReplayedHypothesis() {
        let controller = DictationController()
        var text = ""
        controller.toggle(currentText: text, selection: NSRange(location: 0, length: 0)) { range, replacement in
            text = (text as NSString).replacingCharacters(in: range, with: replacement)
        }
        controller.receiveAnalyzerTranscript("First sentence.", isFinal: true)
        controller.receiveAnalyzerTranscript("Second", isFinal: false)
        controller.prepareAnalyzerFallback()
        XCTAssertTrue(controller.isListening, "Runtime fallback stays one stoppable session while changing recognizers")
        controller.receiveLegacyTranscript("First sentence. Second sentence.", isFinal: false, hadError: false)
        XCTAssertEqual(text, "First sentence. Second sentence.", "Replayed audio must replace the same hypothesis, not duplicate or discard prior final text")
        controller.cancel()
    }

    @MainActor func testBackgroundStopsCaptureAndKeepsWords() async {
        await assertLifecycleStop(UIApplication.didEnterBackgroundNotification)
    }
    @MainActor func testAudioInterruptionStopsCaptureAndKeepsWords() async {
        await assertLifecycleStop(AVAudioSession.interruptionNotification)
    }
    @MainActor func testRouteChangeStopsCaptureAndKeepsWords() async {
        await assertLifecycleStop(AVAudioSession.routeChangeNotification)
    }

    @MainActor func testOwnAudioCategoryChangeDoesNotCancelStartup() async {
        let controller = DictationController(audioSource: HoldingDictationSource())
        controller.toggle(currentText: "", selection: NSRange(location: 0, length: 0)) { _, _ in }
        await Task.yield()
        NotificationCenter.default.post(name: AVAudioSession.routeChangeNotification, object: nil,
            userInfo: [AVAudioSessionRouteChangeReasonKey: AVAudioSession.RouteChangeReason.categoryChange.rawValue])
        try? await Task.sleep(for: .milliseconds(50))
        XCTAssertTrue(controller.isListening, "Our own setCategory during startup is not a disconnected microphone")
        controller.cancel()
    }

    @MainActor func testDeniedMicrophoneCanRecoverOnTheNextTap() async {
        let source = HoldingDictationSource(requiresMicrophonePermission: true)
        var permitted = false
        let controller = DictationController(audioSource: source, requestMicrophonePermission: { permitted })
        controller.toggle(currentText: "kept", selection: NSRange(location: 4, length: 0)) { _, _ in XCTFail("Permission failure cannot edit words") }
        try? await Task.sleep(for: .milliseconds(30))
        XCTAssertFalse(controller.isListening)
        XCTAssertTrue(controller.hintMessage?.contains("Microphone") == true)
        permitted = true
        controller.toggle(currentText: "kept", selection: NSRange(location: 4, length: 0)) { _, _ in }
        try? await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(controller.isListening)
        XCTAssertNil(controller.hintMessage)
        controller.cancel()
    }

    @MainActor func testDeniedSpeechStopsWithHintWithoutRunningRecognizer() async throws {
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "dictation-short", withExtension: "wav"))
        let controller = DictationController(audioSource: FixtureDictationSource(url: url, pace: .immediate), requestSpeechPermission: { .denied })
        controller.useLegacyRecognizerForTesting = true
        controller.toggle(currentText: "kept", selection: NSRange(location: 4, length: 0)) { _, _ in XCTFail("Denied speech cannot edit words") }
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertFalse(controller.isListening)
        XCTAssertFalse(controller.isFinishing)
        XCTAssertTrue(controller.hintMessage?.contains("Speech") == true)
        XCTAssertNil(controller.recognizerUsed)
    }

    @MainActor func testFirstResultTimeoutDoesNotCancelItsOwnFallback() async {
        var permissionReached = false
        let controller = DictationController(audioSource: HoldingDictationSource(), requestSpeechPermission: {
            permissionReached = true
            XCTAssertFalse(Task.isCancelled, "The timer must not cancel the task that is switching to the fallback recognizer")
            return .denied // OS permission edge only; no recognizer is claimed here.
        })
        controller.toggle(currentText: "kept", selection: NSRange(location: 4, length: 0)) { _, _ in }
        controller.scheduleFirstResultDeadline(for: nil, within: .milliseconds(10))
        try? await Task.sleep(for: .milliseconds(100))
        XCTAssertTrue(permissionReached)
        XCTAssertFalse(controller.isListening)
        controller.cancel()
    }

    @MainActor func testEmptyAnalyzerResultDoesNotDisableTheFirstWordDeadline() async {
        var fallbackReached = false
        let controller = DictationController(audioSource: HoldingDictationSource(), requestSpeechPermission: {
            fallbackReached = true
            return .denied // Permission edge only; this test runs no recognizer.
        })
        controller.toggle(currentText: "kept", selection: NSRange(location: 4, length: 0)) { _, _ in
            XCTFail("An empty result cannot edit the user's words")
        }
        controller.scheduleFirstResultDeadline(for: nil, within: .milliseconds(10))
        controller.receiveAnalyzerTranscript("   ", isFinal: false)
        try? await Task.sleep(for: .milliseconds(100))
        XCTAssertTrue(fallbackReached, "An empty callback is not a first word")
        XCTAssertFalse(controller.isListening)
        controller.cancel()
    }
    @MainActor private func assertLifecycleStop(_ notification: Notification.Name) async {
        let audio = HoldingDictationSource()
        let controller = DictationController(audioSource: audio)
        var text = ""
        controller.toggle(currentText: text, selection: NSRange(location: 0, length: 0)) { range, replacement in
            text = (text as NSString).replacingCharacters(in: range, with: replacement)
        }
        controller.receiveLegacyTranscript("Keep these words", isFinal: false, hadError: false)
        await Task.yield()
        NotificationCenter.default.post(name: notification, object: nil, userInfo: [AVAudioSessionRouteChangeReasonKey: AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue, AVAudioSessionInterruptionTypeKey: AVAudioSession.InterruptionType.began.rawValue])
        try? await Task.sleep(for: .milliseconds(50))
        XCTAssertFalse(controller.isListening, "Lifecycle changes must release audio capture")
        XCTAssertFalse(controller.isFinishing)
        XCTAssertEqual(text, "Keep these words")
        XCTAssertTrue(audio.stopped, "The real source boundary must be stopped")
        controller.cancel()
    }
}


@MainActor private final class HoldingDictationSource: DictationAudioSource {
    let requiresMicrophonePermission: Bool
    init(requiresMicrophonePermission: Bool = false) { self.requiresMicrophonePermission = requiresMicrophonePermission }
    var stopped = false
    private var continuation: AsyncThrowingStream<DictationAudioPacket, Error>.Continuation?
    func start() throws -> AsyncThrowingStream<DictationAudioPacket, Error> {
        let (stream, continuation) = AsyncThrowingStream<DictationAudioPacket, Error>.makeStream()
        self.continuation = continuation
        return stream
    }
    func stop() { stopped = true; continuation?.finish(); continuation = nil }
}
#endif
