import XCTest
final class LaunchTests: XCTestCase {
    func testLaunches() { let a = XCUIApplication(); a.launch(); XCTAssert(a.wait(for: .runningForeground, timeout: 5)) }
}
