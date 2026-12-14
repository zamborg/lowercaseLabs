import XCTest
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
}

