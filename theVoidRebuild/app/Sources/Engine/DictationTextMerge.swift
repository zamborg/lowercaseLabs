import Foundation

/// A live recognizer span uses UTF-16 editor coordinates. A manual correction
/// freezes the old hypothesis; later revisions cannot put that hypothesis back.
struct DictationTextMerge {
    struct Edit: Equatable { let range: NSRange; let replacement: String }
    private(set) var anchorUTF16: Int
    private(set) var dictatedLengthUTF16: Int
    private var context: String?
    private var needsLeadingSpace: Bool
    private var committedUtterancePrefix = ""
    private var frozenRaw = ""
    private var lastRaw = ""
    var selection: NSRange { NSRange(location: anchorUTF16 + dictatedLengthUTF16, length: 0) }

    init(text: String, selection: NSRange) {
        let length = (text as NSString).length
        anchorUTF16 = max(0, min(selection.location, length))
        dictatedLengthUTF16 = max(0, min(selection.length, length - anchorUTF16))
        context = text
        needsLeadingSpace = Self.needsSpace(before: anchorUTF16, in: text)
    }

    mutating func noteUserEdit(range: NSRange, replacement: String) {
        if let text = context {
            let value = text as NSString
            guard range.location <= value.length, range.length <= value.length - range.location else { return }
            context = value.replacingCharacters(in: range, with: replacement)
        }
        moveAnchor(for: range, replacementLength: (replacement as NSString).length)
        if let context { needsLeadingSpace = Self.needsSpace(before: anchorUTF16, in: context) }
        else if !replacement.isEmpty { needsLeadingSpace = replacement.last?.isWhitespace == false }
    }

    /// Compatibility while the editor migrates to passing the actual replacement.
    /// Unknown typed characters are never replaced by a fabricated document snapshot.
    mutating func noteUserEdit(range: NSRange, replacementLength: Int) {
        context = nil
        moveAnchor(for: range, replacementLength: replacementLength)
    }

    private mutating func moveAnchor(for range: NSRange, replacementLength: Int) {
        let delta = replacementLength - range.length
        let end = anchorUTF16 + dictatedLengthUTF16
        if range.location + range.length <= anchorUTF16 {
            anchorUTF16 = max(0, anchorUTF16 + delta)
        } else if range.location > end {
            // Strictly after the live region, not an insertion at its cursor.
        } else {
            anchorUTF16 = max(0, range.location + replacementLength)
            dictatedLengthUTF16 = 0
            frozenRaw = lastRaw
            needsLeadingSpace = replacementLength > 0
        }
    }

    mutating func analyzerTranscript(_ piece: String, isFinal: Bool) -> String {
        let combined = Self.join(committedUtterancePrefix, piece)
        if isFinal { committedUtterancePrefix = combined }
        return combined
    }

    mutating func commit() {
        anchorUTF16 += dictatedLengthUTF16
        dictatedLengthUTF16 = 0
        frozenRaw = ""
        lastRaw = ""
        committedUtterancePrefix = ""
        if let context { needsLeadingSpace = Self.needsSpace(before: anchorUTF16, in: context) }
        else { needsLeadingSpace = anchorUTF16 > 0 }
    }

    mutating func receive(_ raw: String) -> Edit {
        lastRaw = raw
        let effective = Self.afterCheckpoint(raw, frozen: frozenRaw).trimmingCharacters(in: .whitespacesAndNewlines)
        let replacement = effective.isEmpty ? "" : (needsLeadingSpace ? " " : "") + effective
        let range = NSRange(location: anchorUTF16, length: dictatedLengthUTF16)
        if let text = context, range.location <= (text as NSString).length,
           range.length <= (text as NSString).length - range.location {
            context = (text as NSString).replacingCharacters(in: range, with: replacement)
        }
        dictatedLengthUTF16 = (replacement as NSString).length
        return Edit(range: range, replacement: replacement)
    }

    private static func afterCheckpoint(_ raw: String, frozen: String) -> String {
        guard !frozen.isEmpty else { return raw }
        if raw.hasPrefix(frozen) {
            let tail = raw.dropFirst(frozen.count)
            if tail.isEmpty || tail.first?.isWhitespace == true || tail.first?.isPunctuation == true { return String(tail) }
        }
        // Speech may revise or shorten earlier words. Match the checkpoint's last
        // token to handle corrections/contraction expansion, never replay a shorter prefix.
        let old = frozen.split(whereSeparator: \.isWhitespace)
        let ranges = raw.rangesOfWords
        guard let last = old.last, !ranges.isEmpty else { return "" }
        let normalized = String(last).trimmingCharacters(in: .punctuationCharacters).lowercased()
        let oldWords = old.map { String($0).trimmingCharacters(in: .punctuationCharacters).lowercased() }
        let newWords = ranges.map { String(raw[$0]).trimmingCharacters(in: .punctuationCharacters).lowercased() }
        var previous = Array(0...newWords.count)
        for (i, word) in oldWords.enumerated() {
            var row = [i + 1]
            for (j, candidate) in newWords.enumerated() {
                row.append(min(row[j] + 1, previous[j + 1] + 1, previous[j] + (word == candidate ? 0 : 1)))
            }
            previous = row
        }
        if let match = newWords.indices.filter({ newWords[$0] == normalized }).min(by: {
            if previous[$0 + 1] != previous[$1 + 1] { return previous[$0 + 1] < previous[$1 + 1] }
            return abs($0 + 1 - oldWords.count) < abs($1 + 1 - oldWords.count)
        }) { return String(raw[ranges[match].upperBound...]) }
        guard ranges.count > old.count else { return "" }
        return String(raw[ranges[old.count - 1].upperBound...])
    }

    private static func needsSpace(before offset: Int, in text: String) -> Bool {
        guard offset > 0, offset <= (text as NSString).length,
              let range = Range(NSRange(location: 0, length: offset), in: text),
              let last = text[range].last else { return false }
        return !last.isWhitespace
    }

    static func join(_ a: String, _ b: String) -> String {
        let a = a.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = b.trimmingCharacters(in: .whitespacesAndNewlines)
        return a.isEmpty ? b : (b.isEmpty ? a : a + " " + b)
    }
}

private extension String {
    var rangesOfWords: [Range<String.Index>] {
        var ranges: [Range<String.Index>] = []
        var start: String.Index?
        for index in indices {
            if self[index].isWhitespace {
                if let first = start { ranges.append(first..<index); start = nil }
            } else if start == nil { start = index }
        }
        if let start { ranges.append(start..<endIndex) }
        return ranges
    }
}
