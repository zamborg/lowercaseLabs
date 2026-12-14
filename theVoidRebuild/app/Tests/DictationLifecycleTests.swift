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
}

