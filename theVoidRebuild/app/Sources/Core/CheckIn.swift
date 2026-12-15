import Foundation
import SwiftData

/// One check-in. Stored locally in SwiftData and synced to the user's own devices
/// through the CloudKit private database. Never leaves the user's iCloud account:
/// friends only ever get a `SharedDot` derived from it (see Engine/).
///
/// CloudKit-backed SwiftData rules: every property has a default, no unique constraints.
@Model
final class CheckIn {
    var id: UUID = UUID()
    var createdAt: Date = Date()
    var text: String = ""
    /// -1 (low) ... 1 (high)
    var energy: Double = 0
    /// -1 (unpleasant) ... 1 (pleasant)
    var pleasantness: Double = 0
    /// Feeling words from `Feelings.all`, in the order the user picked them.
    var words: [String] = []
    var isShared: Bool = false
    /// True when the thumb position the user saved started from the classifier's suggestion.
    var mlSuggested: Bool = false

    // Compiling FIX3 interface; persistence lands with its red→green schema test.
    @Transient var backPhotoData: Data? = nil
    @Transient var frontPhotoData: Data? = nil
    @Transient var photoThumbnailData: Data? = nil
    var hasPhotos: Bool { photoThumbnailData != nil }

    init(id: UUID = UUID(), createdAt: Date = Date(), text: String = "",
         energy: Double = 0, pleasantness: Double = 0, words: [String] = [],
         isShared: Bool = false, mlSuggested: Bool = false) {
        self.id = id
        self.createdAt = createdAt
        self.text = text
        self.energy = energy.clamped()
        self.pleasantness = pleasantness.clamped()
        self.words = words
        self.isShared = isShared
        self.mlSuggested = mlSuggested
    }

    var point: PadPoint { PadPoint(pleasantness: pleasantness, energy: energy) }

    /// The colours this check-in's dot is drawn with. This is also exactly what a
    /// `SharedDot` carries to friends: colours only, never text or words.
    var dotColors: [OKLab] { PadColor.stops(point: point, words: words) }
}

extension Double {
    func clamped(_ lo: Double = -1, _ hi: Double = 1) -> Double { Swift.min(hi, Swift.max(lo, self)) }
}
