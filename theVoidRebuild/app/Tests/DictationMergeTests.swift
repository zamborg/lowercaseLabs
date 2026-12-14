import XCTest
@testable import TheVoid

final class DictationMergeTests: XCTestCase {
    func testPartialsReplaceInsteadOfAppending() {
        var merge = DictationTextMerge(text: "", selection: NSRange(location: 0, length: 0))
        var text = ""
        apply(merge.receive("Hello"), to: &text)
        apply(merge.receive("Hello world"), to: &text)
        XCTAssertEqual(text, "Hello world")
    }
    func testUTF16SpanTracksEmoji() {
        var merge = DictationTextMerge(text: "", selection: NSRange(location: 0, length: 0))
        var text = ""
        apply(merge.receive("I 💛"), to: &text)
        apply(merge.receive("I 💛 this"), to: &text)
        XCTAssertEqual(text, "I 💛 this")
        XCTAssertEqual(merge.selection.location, (text as NSString).length)
    }
    func testAnalyzerFinalsAndVolatilePiecesJoin() {
        var merge = DictationTextMerge(text: "", selection: NSRange(location: 0, length: 0))
        var text = ""
        apply(merge.receive(merge.analyzerTranscript("Hello.", isFinal: true)), to: &text)
        apply(merge.receive(merge.analyzerTranscript("Next", isFinal: false)), to: &text)
        apply(merge.receive(merge.analyzerTranscript("Next sentence.", isFinal: true)), to: &text)
        XCTAssertEqual(text, "Hello. Next sentence.")
    }
    func testSelectedTextIsReplacedRatherThanLeftBesideDictation() {
        var text = "Before OLD after"
        var merge = DictationTextMerge(text: text, selection: NSRange(location: 7, length: 3))
        apply(merge.receive("new"), to: &text)
        XCTAssertEqual(text, "Before new after")
    }

    func testTypedPrefixBeforeFirstResultGetsAWordBoundary() {
        var text = ""
        var merge = DictationTextMerge(text: text, selection: NSRange(location: 0, length: 0))
        merge.noteUserEdit(range: NSRange(location: 0, length: 0), replacement: "Hello")
        text = "Hello"
        apply(merge.receive("world"), to: &text)
        XCTAssertEqual(text, "Hello world")
    }

    func testEditingLiveWordsSurvivesShorterPartialRevision() {
        var text = ""
        var merge = DictationTextMerge(text: text, selection: NSRange(location: 0, length: 0))
        apply(merge.receive("Hello world"), to: &text)
        merge.noteUserEdit(range: NSRange(location: 6, length: 5), replacement: "earth")
        text = "Hello earth"
        apply(merge.receive("Hello"), to: &text)
        XCTAssertEqual(text, "Hello earth", "A shrinking partial must not reinsert text the user corrected")
        apply(merge.receive("Hello world again"), to: &text)
        XCTAssertEqual(text, "Hello earth again")
    }

    func testTypingAtLiveCursorStaysBeforeNewDictatedWords() {
        var text = ""
        var merge = DictationTextMerge(text: text, selection: NSRange(location: 0, length: 0))
        apply(merge.receive("Hello"), to: &text)
        merge.noteUserEdit(range: NSRange(location: 5, length: 0), replacement: "!")
        text = "Hello!"
        apply(merge.receive("Hello world"), to: &text)
        XCTAssertEqual(text, "Hello! world")
    }

    func testRevisedCheckpointWordDoesNotAppendItsCharacterSuffix() {
        var text = ""
        var merge = DictationTextMerge(text: text, selection: NSRange(location: 0, length: 0))
        apply(merge.receive("go"), to: &text)
        merge.noteUserEdit(range: NSRange(location: 0, length: 2), replacement: "stay")
        text = "stay"
        apply(merge.receive("good morning"), to: &text)
        XCTAssertEqual(text, "stay morning")
    }

    func testRepeatedCheckpointWordAlignsAtTheEndOfTheOldPhrase() {
        var text = ""
        var merge = DictationTextMerge(text: text, selection: NSRange(location: 0, length: 0))
        apply(merge.receive("My friend and friend"), to: &text)
        merge.noteUserEdit(range: NSRange(location: 0, length: 2), replacement: "Our")
        text = "Our friend and friend"
        apply(merge.receive("My, friend and friend today"), to: &text)
        XCTAssertEqual(text, "Our today friend and friend")
    }

    private func apply(_ edit: DictationTextMerge.Edit, to text: inout String) {
        text = (text as NSString).replacingCharacters(in: edit.range, with: edit.replacement)
    }
}
