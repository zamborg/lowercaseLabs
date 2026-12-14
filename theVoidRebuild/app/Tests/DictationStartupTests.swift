import XCTest
@testable import TheVoid

final class DictationStartupTests: XCTestCase {
    @MainActor func testSlowPreparationYieldsToFallbackWithoutWaitingForUncooperativeWork() async {
        var backgroundPrepared = false
        let start = ContinuousClock.now
        let result = await DictationStartupDeadline.run(within: .milliseconds(30)) {
            try? await Task.sleep(for: .milliseconds(250))
            backgroundPrepared = true
            return 42
        }
        XCTAssertNil(result, "Slow preparation must yield to the fallback")
        XCTAssertLessThan(start.duration(to: .now), .milliseconds(150), "Cancellation must not wait for the slow framework call")
        try? await Task.sleep(for: .milliseconds(300))
        XCTAssertTrue(backgroundPrepared, "Preparation continues warming for the next tap")
    }
    @MainActor func testWarmPreparationWinsWithoutWaitingForDeadline() async {
        let result = await DictationStartupDeadline.run(within: .seconds(1)) { 42 }
        XCTAssertEqual(result, 42)
    }
}
