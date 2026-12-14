import SwiftUI
import SwiftData

// CONTRACT between engine (Sol) and UI (Neon). The lead owns the signatures in this
// file; change them only by agreement (shepherd send). Sol owns the bodies.

/// What the classifier proposes. The UI pre-places the thumb and pre-highlights words.
struct Suggestion: Sendable, Equatable {
    var point: PadPoint
    var words: [String]   // 1...3 words from Feelings.all
}

/// One friend's dot as the UI sees it. Colours and the hour only.
struct FriendDot: Identifiable, Sendable, Hashable {
    var id: String
    var friendID: String
    var hour: Date        // rounded down to the hour by the sender
    var colors: [OKLab]
}

struct FriendSummary: Identifiable, Sendable, Hashable {
    var id: String
    var displayName: String
}

@MainActor @Observable
final class Engine {
    let container: ModelContainer

    /// Friends and their dots, newest last. Empty offline or with no iCloud.
    private(set) var friends: [FriendSummary] = []
    private(set) var friendDots: [FriendDot] = []

    init() {
        let options = EngineLaunchOptions(arguments: ProcessInfo.processInfo.arguments)
        container = EngineStore.make(inMemory: options.inMemory)
        if let count = options.seedCount {
            try? EngineFixtures.seed(count: count, into: container.mainContext)
        }
        if options.seedFriends {
            (friends, friendDots) = EngineFixtures.friends()
        }
    }

    /// Call after a check-in is inserted or edited (text, tag or isShared changed).
    /// Publishes, updates or withdraws its SharedDot. Never blocks; never throws to the UI.
    func didSave(_ checkIn: CheckIn) {}

    /// Call after a check-in is deleted.
    func didDelete(id: UUID) {}

    /// An invite link to send to a friend. Throws when offline / no iCloud account.
    func makeInvite() async throws -> URL { throw URLError(.notConnectedToInternet) }

    /// Incoming invite links (and CKShare metadata routed here by the app delegate).
    func handle(url: URL) {}

    /// Pull friends' dots now (pull-to-refresh, foregrounding).
    func refreshFriends() async {}

    /// Display name friends see. Stored locally and in the shared zone.
    var displayName: String {
        get { UserDefaults.standard.string(forKey: "displayName") ?? "" }
        set { UserDefaults.standard.set(newValue, forKey: "displayName") }
    }

    /// Start loading the emotion model. The UI calls this after the first frame.
    func warmUpClassifier() {
        guard !ProcessInfo.processInfo.arguments.contains("-noClassifier") else { return }
        EmotionClassifier.shared.warmUp()
    }

    /// Classify check-in text on a background task. Returns nil if there is no model,
    /// the text is empty, the model is unsure, or 300 ms pass. Never call on the launch path.
    nonisolated func suggest(for text: String) async -> Suggestion? {
        guard !ProcessInfo.processInfo.arguments.contains("-noClassifier") else { return nil }
        return await EmotionClassifier.shared.suggest(text)
    }
}
