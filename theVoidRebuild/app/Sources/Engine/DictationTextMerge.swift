import Foundation

/// Recognition-to-editor merge, independent of the microphone and Speech frameworks.
/// Initially extracted without behavioral changes so regressions can fail against it.
struct DictationTextMerge {
    struct Edit: Equatable { let range: NSRange; let replacement: String }
    private(set) var anchorUTF16: Int
    private(set) var dictatedLengthUTF16 = 0
    private var needsLeadingSpace: Bool
    private var committedUtterancePrefix = ""
    private var ignoredPrefixCount = 0
    private var lastRawTranscript = ""
    var selection: NSRange { NSRange(location: anchorUTF16 + dictatedLengthUTF16, length: 0) }

    init(text: String, selection: NSRange) {
        let value = text as NSString
        anchorUTF16 = max(0, min(selection.location, value.length))
        if anchorUTF16 > 0 {
            needsLeadingSpace = value.substring(with: NSRange(location: anchorUTF16 - 1, length: 1)).rangeOfCharacter(from: .whitespacesAndNewlines) == nil
        } else { needsLeadingSpace = false }
    }

    mutating func noteUserEdit(range: NSRange, replacement: String) {
        noteUserEdit(range: range, replacementLength: (replacement as NSString).length)
    }

    mutating func noteUserEdit(range: NSRange, replacementLength: Int) {
        let delta = replacementLength - range.length
        let end = anchorUTF16 + dictatedLengthUTF16
        if range.location + range.length <= anchorUTF16 {
            anchorUTF16 = max(0, anchorUTF16 + delta)
        } else if range.location >= end {
            // Edits after the live span leave its anchor alone.
        } else {
            anchorUTF16 = max(0, range.location + replacementLength)
            dictatedLengthUTF16 = 0
            ignoredPrefixCount = lastRawTranscript.count
            needsLeadingSpace = replacementLength > 0
        }
    }

    mutating func analyzerTranscript(_ piece: String, isFinal: Bool) -> String {
        let combined = Self.join(committedUtterancePrefix, piece)
        if isFinal { committedUtterancePrefix = combined }
        return combined
    }

    mutating func receive(_ raw: String) -> Edit {
        lastRawTranscript = raw
        let effective: String
        if ignoredPrefixCount > 0, raw.count >= ignoredPrefixCount {
            effective = String(raw.dropFirst(ignoredPrefixCount)).trimmingCharacters(in: .whitespaces)
        } else { effective = raw }
        let replacement = effective.isEmpty ? "" : (needsLeadingSpace ? " " : "") + effective
        let range = NSRange(location: anchorUTF16, length: dictatedLengthUTF16)
        dictatedLengthUTF16 = (replacement as NSString).length
        return Edit(range: range, replacement: replacement)
    }

    static func join(_ a: String, _ b: String) -> String {
        let a = a.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = b.trimmingCharacters(in: .whitespacesAndNewlines)
        return a.isEmpty ? b : (b.isEmpty ? a : a + " " + b)
    }
}
