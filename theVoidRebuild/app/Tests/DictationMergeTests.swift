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
    private func apply(_ edit: DictationTextMerge.Edit, to text: inout String) {
        text = (text as NSString).replacingCharacters(in: edit.range, with: edit.replacement)
    }
}
