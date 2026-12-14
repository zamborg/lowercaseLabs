import Foundation
import CoreML

/// Serial CPU inference never touches Metal, including if the app backgrounds.
/// Requests are dropped while busy; typing cannot build an inference backlog.
final class EmotionClassifier: @unchecked Sendable {
    static let shared = EmotionClassifier()
    private let queue = DispatchQueue(label: "void.emotion", qos: .utility)
    private let lock = NSLock()
    private var busy = false
    private var model: MLModel?
    private var tokenizer: ByteBPETokenizer?
    private var attemptedLoad = false

    func warmUp() {
        queue.async(qos: .utility) { [self] in load() }
    }

    func prepareForEvaluation() async -> Bool {
        await withCheckedContinuation { continuation in
            queue.async { [self] in
                load()
                continuation.resume(returning: model != nil && tokenizer != nil)
            }
        }
    }

    private func load() {
        guard !attemptedLoad else { return }
        attemptedLoad = true
        guard let modelURL = Bundle.main.url(forResource: "GoEmotion", withExtension: "mlmodelc"),
              let vocabURL = Bundle.main.url(forResource: "GoEmotionVocab", withExtension: "json"),
              let mergesURL = Bundle.main.url(forResource: "GoEmotionMerges", withExtension: "txt"),
              let vocab = try? Data(contentsOf: vocabURL),
              let merges = try? String(contentsOf: mergesURL, encoding: .utf8) else { return }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        model = try? MLModel(contentsOf: modelURL, configuration: config)
        tokenizer = try? ByteBPETokenizer(vocabulary: vocab, merges: merges)
    }

    func suggest(_ text: String) async -> Suggestion? {
        await observeSuggestion(text).suggestion
    }

    /// Internal diagnostics make optional outcomes distinguishable in real-pipeline evals.
    /// No text or diagnostics are logged by the production path.
    func observeSuggestion(_ text: String) async -> ClassifierObservation {
        let started = ContinuousClock.now
        let input = String(text.prefix(8_192))
        guard !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return ClassifierObservation(suggestion: nil, reason: .empty, started: started)
        }
        guard claim() else { return ClassifierObservation(suggestion: nil, reason: .busy, started: started) }
        return await withCheckedContinuation { continuation in
            let reply = ClassifierReply(continuation)
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + .milliseconds(300)) {
                // A timeout returns promptly, but the worker owns busy until its work
                // actually stops. Never let an old timed-out job release a newer one.
                reply.finish(ClassifierObservation(suggestion: nil, reason: .deadline, started: started))
            }
            queue.async(qos: .userInitiated) { [self] in
                let complete: (Suggestion?, ClassifierObservation.Reason) -> Void = { suggestion, reason in
                    // Release BEFORE resuming: a sequential next request may run on
                    // another executor immediately when the continuation is resumed.
                    self.release()
                    reply.finish(ClassifierObservation(suggestion: suggestion, reason: reason, started: started))
                }
                guard started.duration(to: .now) < .milliseconds(300) else { complete(nil, .deadline); return }
                guard let model, let tokenizer else { complete(nil, .notReady); return }
                do {
                    let ids = tokenizer.encode(input)
                    let inputIDs = try MLMultiArray(shape: [1, 96], dataType: .int32)
                    let mask = try MLMultiArray(shape: [1, 96], dataType: .int32)
                    for i in 0..<96 {
                        inputIDs[i] = NSNumber(value: i < ids.count ? ids[i] : 1)
                        mask[i] = NSNumber(value: i < ids.count ? 1 : 0)
                    }
                    let provider = try MLDictionaryFeatureProvider(dictionary: ["input_ids": inputIDs, "attention_mask": mask])
                    let result = try model.prediction(from: provider)
                    guard started.duration(to: .now) < .milliseconds(300) else { complete(nil, .deadline); return }
                    guard let values = result.featureValue(for: "probabilities")?.multiArrayValue else { complete(nil, .invalidOutput); return }
                    let probabilities = (0..<values.count).map { values[$0].doubleValue }
                    guard probabilities.count == 28, probabilities.allSatisfy({ $0.isFinite && (0...1).contains($0) }) else {
                        complete(nil, .invalidOutput); return
                    }
                    let suggestion = EmotionLabels.suggestion(probabilities: probabilities)
                    complete(suggestion, suggestion == nil ? .uncertain : .suggested)
                } catch { complete(nil, .predictionError) }
            }
        }
    }

    private func claim() -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard !busy else { return false }
        busy = true
        return true
    }
    private func release() { lock.lock(); busy = false; lock.unlock() }
}

struct ClassifierObservation: Sendable {
    enum Reason: String, Sendable { case suggested, empty, busy, notReady, deadline, invalidOutput, uncertain, predictionError }
    let suggestion: Suggestion?
    let reason: Reason
    let elapsedMS: Double
    init(suggestion: Suggestion?, reason: Reason, started: ContinuousClock.Instant) {
        self.suggestion = suggestion
        self.reason = reason
        let duration = started.duration(to: .now)
        elapsedMS = Double(duration.components.seconds) * 1000 + Double(duration.components.attoseconds) / 1e15
    }
}

private final class ClassifierReply: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<ClassifierObservation, Never>?
    init(_ continuation: CheckedContinuation<ClassifierObservation, Never>) { self.continuation = continuation }
    func finish(_ result: ClassifierObservation) {
        lock.lock()
        let pending = continuation
        continuation = nil
        lock.unlock()
        pending?.resume(returning: result)
    }
}

/// RoBERTa's byte-level BPE. Fixed vocabulary and ranked merges, no package/runtime dependency.
struct ByteBPETokenizer: @unchecked Sendable {
    private let vocabulary: [String: Int]
    private let ranks: [String: Int]
    private let byteCharacters: [String]
    private let expression: NSRegularExpression

    init(vocabulary: Data, merges: String) throws {
        self.vocabulary = try JSONDecoder().decode([String: Int].self, from: vocabulary)
        let pairs = merges.split(separator: "\n").filter { !$0.hasPrefix("#") }
        ranks = Dictionary(uniqueKeysWithValues: pairs.enumerated().map { (String($0.element), $0.offset) })
        var bytes = Array(33...126) + Array(161...172) + Array(174...255)
        var scalars = bytes
        var extra = 0
        for byte in 0...255 where !bytes.contains(byte) {
            bytes.append(byte); scalars.append(256 + extra); extra += 1
        }
        var characters = Array(repeating: "", count: 256)
        for (byte, scalar) in zip(bytes, scalars) { characters[byte] = String(Unicode.Scalar(scalar)!) }
        byteCharacters = characters
        expression = try NSRegularExpression(pattern: #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#)
    }

    func encode(_ text: String) -> [Int] {
        var output = [0] // <s>
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        for match in expression.matches(in: text, range: range) {
            guard let tokenRange = Range(match.range, in: text) else { continue }
            var pieces = text[tokenRange].utf8.map { byteCharacters[Int($0)] }
            // Inputs are bounded by the caller; bound individual pathological words too.
            if pieces.count > 512 { output.append(3); continue }
            while pieces.count > 1 {
                var best: (Int, Int)?
                for i in 0..<(pieces.count - 1) {
                    if let rank = ranks[pieces[i] + " " + pieces[i + 1]], rank < (best?.1 ?? Int.max) { best = (i, rank) }
                }
                guard let (index, _) = best else { break }
                let first = pieces[index], second = pieces[index + 1]
                var merged: [String] = []
                var i = 0
                while i < pieces.count {
                    if i + 1 < pieces.count && pieces[i] == first && pieces[i + 1] == second {
                        merged.append(first + second); i += 2
                    } else { merged.append(pieces[i]); i += 1 }
                }
                pieces = merged
            }
            output.append(contentsOf: pieces.map { vocabulary[$0] ?? 3 })
            if output.count >= 95 { break }
        }
        return Array(output.prefix(95)) + [2] // </s>, padding is 1
    }
}

enum EmotionLabels {
    // The source model's exact label order; fixed pad mapping, never learned remotely.
    static let table: [(String, Double, Double, String)] = [
        ("admiration", 0.7, 0.35, "inspired"), ("amusement", 0.7, 0.6, "playful"),
        ("anger", -0.85, 0.8, "angry"), ("annoyance", -0.55, 0.4, "irritated"),
        ("approval", 0.55, -0.35, "content"), ("caring", 0.5, -0.3, "safe"),
        ("confusion", -0.25, 0.2, "restless"), ("curiosity", 0.3, 0.35, "curious"),
        ("desire", 0.5, 0.45, "motivated"), ("disappointment", -0.65, -0.35, "disappointed"),
        ("disapproval", -0.6, 0.3, "frustrated"), ("disgust", -0.8, 0.5, "irritated"),
        ("embarrassment", -0.5, 0.35, "nervous"), ("excitement", 0.8, 0.85, "excited"),
        ("fear", -0.75, 0.85, "panicked"), ("gratitude", 0.6, -0.25, "grateful"),
        ("grief", -0.9, -0.7, "hopeless"), ("joy", 0.85, 0.65, "joyful"),
        ("love", 0.8, -0.25, "fulfilled"), ("nervousness", -0.5, 0.65, "anxious"),
        ("optimism", 0.6, 0.4, "hopeful"), ("pride", 0.7, 0.45, "proud"),
        ("realization", 0.3, -0.25, "content"), ("relief", 0.55, -0.5, "relaxed"),
        ("remorse", -0.65, -0.4, "down"), ("sadness", -0.75, -0.6, "sad"),
        ("surprise", 0.1, 0.75, "jittery"), ("neutral", 0, 0, "meh")
    ]

    static func suggestion(probabilities p: [Double]) -> Suggestion? {
        guard p.count == table.count, p.allSatisfy({ $0.isFinite && (0...1).contains($0) }) else { return nil }
        let order = p.indices.sorted { p[$0] > p[$1] }
        guard let top = order.first, top != 27, p[top] >= 0.25, p[27] < 0.55 else { return nil }
        let total = p.reduce(0, +)
        guard total > 0 else { return nil }
        let pleasantness = p.indices.reduce(0.0) { $0 + p[$1] * table[$1].1 } / total
        let energy = p.indices.reduce(0.0) { $0 + p[$1] * table[$1].2 } / total
        var words: [String] = []
        for index in order where index != 27 && p[index] >= max(0.15, p[top] * 0.35) {
            if !words.contains(table[index].3) { words.append(table[index].3) }
            if words.count == 3 { break }
        }
        return Suggestion(point: PadPoint(pleasantness: pleasantness, energy: energy), words: words)
    }
}
