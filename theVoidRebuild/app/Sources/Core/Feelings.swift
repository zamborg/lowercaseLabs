import Foundation

/// The fixed feeling vocabulary: 48 words, 12 per quadrant, placed on the pad.
/// Same set and positions as the design prototype.
enum Feelings {
    struct Word: Hashable, Sendable { let name: String; let point: PadPoint }

    static let all: [Word] = table.map { Word(name: $0.0, point: PadPoint(pleasantness: $0.1, energy: $0.2)) }
    private static let index: [String: PadPoint] = Dictionary(uniqueKeysWithValues: all.map { ($0.name, $0.point) })

    static func position(of word: String) -> PadPoint? { index[word] }

    /// The `n` words closest to a pad position, nearest first.
    static func nearest(to p: PadPoint, count n: Int) -> [Word] {
        Array(all.sorted { $0.point.distance(to: p) < $1.point.distance(to: p) }.prefix(n))
    }

    // (word, pleasantness, energy)
    private static let table: [(String, Double, Double)] = [
        ("enraged", -0.9, 0.9), ("panicked", -0.7, 0.95), ("angry", -0.85, 0.7), ("frustrated", -0.75, 0.55),
        ("overwhelmed", -0.6, 0.8), ("stressed", -0.6, 0.6), ("anxious", -0.5, 0.5), ("irritated", -0.55, 0.35),
        ("jittery", -0.3, 0.75), ("nervous", -0.35, 0.55), ("restless", -0.22, 0.45), ("worried", -0.4, 0.3),
        ("ecstatic", 0.95, 0.95), ("excited", 0.7, 0.8), ("inspired", 0.78, 0.72), ("energized", 0.5, 0.85),
        ("joyful", 0.85, 0.6), ("playful", 0.6, 0.62), ("motivated", 0.4, 0.6), ("focused", 0.25, 0.5),
        ("proud", 0.65, 0.4), ("curious", 0.3, 0.35), ("happy", 0.7, 0.3), ("hopeful", 0.45, 0.25),
        ("hopeless", -0.9, -0.75), ("gloomy", -0.75, -0.6), ("sad", -0.7, -0.5), ("disappointed", -0.65, -0.3),
        ("lonely", -0.6, -0.4), ("heavy", -0.55, -0.7), ("down", -0.5, -0.55), ("drained", -0.5, -0.82),
        ("numb", -0.4, -0.9), ("bored", -0.3, -0.4), ("tired", -0.25, -0.68), ("meh", -0.15, -0.25),
        ("serene", 0.85, -0.8), ("fulfilled", 0.8, -0.35), ("peaceful", 0.75, -0.72), ("relaxed", 0.7, -0.58),
        ("grateful", 0.65, -0.2), ("calm", 0.6, -0.48), ("cozy", 0.55, -0.65), ("content", 0.5, -0.3),
        ("safe", 0.45, -0.6), ("at ease", 0.4, -0.42), ("mellow", 0.3, -0.55), ("sleepy", 0.2, -0.86),
    ]
}
