import XCTest
@testable import TheVoid

final class EmotionClassifierTests: XCTestCase {
    func testBundledModelQuadrantsAndLatency() async throws {
        let classifier = EmotionClassifier()
        let coldStart = ContinuousClock.now
        let ready = await classifier.prepareForEvaluation()
        let coldMS = milliseconds(coldStart.duration(to: .now))
        XCTAssertTrue(ready, "Bundled classifier and vocabulary must load")
        guard ready else { return }
        var correct = 0
        var suggested = 0
        var latencies: [Double] = []
        var misses: [String] = []
        var reasons: [String: Int] = [:]
        for (index, checkin) in Self.checkins.enumerated() {
            let (text, expected) = checkin
            let observed = await classifier.observeSuggestion(text)
            let result = observed.suggestion
            latencies.append(observed.elapsedMS)
            reasons[observed.reason.rawValue, default: 0] += 1
            print("CLASSIFIER_CASE index=\(index) expected=\(expected) elapsed_ms=\(observed.elapsedMS) reason=\(observed.reason.rawValue) text=\(text)")
            XCTAssertNotEqual(observed.reason, .busy, "A sequential request after worker completion must not be dropped")
            if let result {
                suggested += 1
                XCTAssertTrue(result.words.allSatisfy { Feelings.position(of: $0) != nil })
                XCTAssertTrue((1...3).contains(result.words.count))
                if result.point.quadrant == expected { correct += 1 }
                else { misses.append("\(text): \(result.point)") }
            } else { misses.append("\(text): abstained") }
        }
        latencies.sort()
        let evidence = "CLASSIFIER_EVIDENCE iPhone 17 Pro simulator iOS 26.5; CPU only; cold_ms=\(coldMS); correct=\(correct)/40; suggestions=\(suggested)/40; p50_ms=\(latencies[19]); p95_ms=\(latencies[37]); max_ms=\(latencies.last!); reasons=\(reasons); misses=\(misses)"
        print(evidence)
        let attachment = XCTAttachment(string: evidence)
        attachment.name = "Classifier quadrant and timing evidence"
        attachment.lifetime = .keepAlways
        add(attachment)
        XCTAssertGreaterThanOrEqual(Double(correct) / 40, 0.70, "Expected-quadrant accuracy includes abstentions")
        XCTAssertLessThan(latencies[37], 300)
        let empty = await classifier.suggest("   ")
        XCTAssertNil(empty)
    }

    func testUnloadedModelReturnsNil() async {
        let classifier = EmotionClassifier()
        let unloaded = await classifier.suggest("I am very happy.")
        XCTAssertNil(unloaded)
    }

    func testMappingRejectsNeutralAndInvalidProbabilities() {
        XCTAssertEqual(EmotionLabels.table.count, 28)
        XCTAssertTrue(EmotionLabels.table.allSatisfy { Feelings.position(of: $0.3) != nil })
        var neutral = Array(repeating: 0.01, count: 28)
        neutral[27] = 0.9
        XCTAssertNil(EmotionLabels.suggestion(probabilities: neutral))
        XCTAssertNil(EmotionLabels.suggestion(probabilities: []))
        XCTAssertNil(EmotionLabels.suggestion(probabilities: Array(repeating: .nan, count: 28)))
        neutral[27] = 0.1
        neutral[13] = 0.8
        let result = EmotionLabels.suggestion(probabilities: neutral)
        XCTAssertEqual(result?.words.first, "excited")
        XCTAssertGreaterThan(result?.point.energy ?? -1, 0)
        XCTAssertGreaterThan(result?.point.pleasantness ?? -1, 0)
    }

    func testTokenizerMatchesPinnedHuggingFaceReference() throws {
        let url = try XCTUnwrap(Bundle.main.url(forResource: "GoEmotionVocab", withExtension: "json"))
        let merges = try XCTUnwrap(Bundle.main.url(forResource: "GoEmotionMerges", withExtension: "txt"))
        let tokenizer = try ByteBPETokenizer(vocabulary: Data(contentsOf: url), merges: String(contentsOf: merges, encoding: .utf8))
        XCTAssertEqual(tokenizer.encode("I am HAPPY!"), [0, 100, 524, 289, 17167, 975, 328, 2])
        XCTAssertEqual(tokenizer.encode("I'm anxious about tomorrow."), [0, 100, 437, 13473, 59, 3859, 4, 2])
        XCTAssertEqual(tokenizer.encode("Café was lovely."), [0, 347, 2001, 1140, 21, 9869, 4, 2])
        XCTAssertEqual(tokenizer.encode("你好, world"), [0, 47856, 21402, 48975, 10809, 6, 232, 2])
        XCTAssertEqual(tokenizer.encode("😊"), [0, 18636, 27969, 2])
        XCTAssertEqual(tokenizer.encode("unbelievably exhausted"), [0, 879, 8494, 18421, 4735, 17067, 2])
        let long = tokenizer.encode(String(repeating: "hello ", count: 1000))
        XCTAssertEqual(long.count, 96)
        XCTAssertEqual(long.last, 2)
    }

    private func milliseconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) * 1000 + Double(duration.components.attoseconds) / 1e15
    }

    private static let checkins: [(String, PadPoint.Quadrant)] = [
        ("I'm furious that they took credit for my work.", .highUnpleasant),
        ("I feel angry and ready to yell.", .highUnpleasant),
        ("I'm panicking about tomorrow's exam.", .highUnpleasant),
        ("That noise is so irritating I can't concentrate.", .highUnpleasant),
        ("I'm anxious about the presentation and my heart is racing.", .highUnpleasant),
        ("I feel nervous waiting for the test results.", .highUnpleasant),
        ("I'm disgusted by how they treated her.", .highUnpleasant),
        ("I'm frustrated that nobody is listening to me.", .highUnpleasant),
        ("I am scared and shaking after that close call.", .highUnpleasant),
        ("Everything is overwhelming and I'm stressed out.", .highUnpleasant),
        ("I'm so excited for the trip tomorrow!", .highPleasant),
        ("I feel joyful and full of energy today.", .highPleasant),
        ("I'm proud of myself for finishing that hard project.", .highPleasant),
        ("That joke made me laugh so much.", .highPleasant),
        ("I can't wait to celebrate with everyone tonight!", .highPleasant),
        ("I'm feeling optimistic about this new beginning.", .highPleasant),
        ("I'm curious and eager to learn how this works.", .highPleasant),
        ("I am thrilled, we won the game!", .highPleasant),
        ("I'm inspired by what she accomplished.", .highPleasant),
        ("I'm happy and want to dance around the room.", .highPleasant),
        ("I'm sad and don't feel like doing anything.", .lowUnpleasant),
        ("I feel disappointed that the plan fell through.", .lowUnpleasant),
        ("I'm grieving my grandfather and miss him deeply.", .lowUnpleasant),
        ("I feel lonely sitting here by myself.", .lowUnpleasant),
        ("I regret hurting my friend's feelings.", .lowUnpleasant),
        ("I feel hopeless and down today.", .lowUnpleasant),
        ("I'm heartbroken that we broke up.", .lowUnpleasant),
        ("I'm exhausted and everything feels heavy.", .lowUnpleasant),
        ("I'm feeling gloomy after another rejection.", .lowUnpleasant),
        ("I feel really sorry about what I said.", .lowUnpleasant),
        ("I'm grateful for the quiet time with my family.", .lowPleasant),
        ("I feel relieved that the surgery went well.", .lowPleasant),
        ("I love my partner and feel safe with them.", .lowPleasant),
        ("I'm relaxed and at ease this evening.", .lowPleasant),
        ("I feel peaceful curled up with a book.", .lowPleasant),
        ("I'm thankful for my friend's kindness.", .lowPleasant),
        ("I feel content with where I am right now.", .lowPleasant),
        ("I'm feeling calm after a slow walk.", .lowPleasant),
        ("I'm relieved that I don't have to worry anymore.", .lowPleasant),
        ("I feel loved and cared for today.", .lowPleasant)
    ]
}
