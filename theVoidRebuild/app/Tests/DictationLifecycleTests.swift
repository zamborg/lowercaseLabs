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
}
