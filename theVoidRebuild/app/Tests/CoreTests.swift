import XCTest
@testable import TheVoid

final class CoreTests: XCTestCase {
    func testCornersAreQuadrantColours() {
        XCTAssertEqual(PadColor.lab(PadPoint(pleasantness: 1, energy: 1)).hex, "#f29d00")
        XCTAssertEqual(PadColor.lab(PadPoint(pleasantness: -1, energy: -1)).hex, "#2741cf")
        XCTAssertEqual(PadColor.lab(.center).hex, "#8f8a99")
    }
    func testVocabularyIsOnThePad() {
        XCTAssertEqual(Feelings.all.count, 48)
        for w in Feelings.all { XCTAssert(abs(w.point.energy) <= 1 && abs(w.point.pleasantness) <= 1) }
    }
}
