import XCTest
@testable import TheVoid

final class DotColorTests: XCTestCase {
    func testChosenWordsDetermineStopsAtEveryThumbPosition() {
        let words = ["calm", "angry"]
        let expected = words.compactMap(Feelings.position(of:)).map(PadColor.lab)
        XCTAssertEqual(PadColor.stops(words: words), expected)
        for point in [PadPoint.center, PadPoint(pleasantness: -1, energy: 1), PadPoint(pleasantness: 1, energy: -1)] {
            let checkIn = CheckIn(energy: point.energy, pleasantness: point.pleasantness, words: words)
            XCTAssertEqual(checkIn.dotColors, expected, "A thumb cannot add or change a chosen word's colour")
        }
    }
    func testNoWordsIsNeutralAndOneWordIsFlat() {
        XCTAssertEqual(CheckIn(energy: 1, pleasantness: 1, words: []).dotColors, [PadColor.neutral], "With no words the thumb still adds no colour")
        XCTAssertEqual(PadColor.stops(words: []), [PadColor.neutral])
        XCTAssertEqual(PadColor.stops(words: ["calm"]), [PadColor.lab(Feelings.position(of: "calm")!)])
    }
    func testPickOrderAndPrototypeDistanceDedupArePreserved() {
        let words = ["angry", "enraged", "calm", "angry"]
        var chosen: [PadPoint] = []
        for word in words {
            let point = Feelings.position(of: word)!
            if chosen.allSatisfy({ $0.distance(to: point) > 0.45 }) { chosen.append(point) }
        }
        XCTAssertEqual(PadColor.stops(words: words), chosen.map(PadColor.lab))
        XCTAssertEqual(PadColor.stops(words: ["unknown"]), [PadColor.neutral])
    }
    @MainActor func testSavedAndSharedDotsAreExactlyTheChosenWordStops() {
        let entry = CheckIn(energy: 1, pleasantness: -1, words: ["calm"], isShared: true)
        let expected = [PadColor.lab(Feelings.position(of: "calm")!)]
        XCTAssertEqual(entry.dotColors, expected)
        XCTAssertEqual(SharedDotPayload.shared(entry)?.colors, expected.map(\.hex))
        entry.energy = -1; entry.pleasantness = 1
        XCTAssertEqual(entry.dotColors, expected)
        XCTAssertEqual(SharedDotPayload.shared(entry)?.colors, expected.map(\.hex))
    }
}
