import SwiftUI
import SwiftData
import CloudKit
import OSLog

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
    private let friendSync: FriendSync
    private let friendsEnabled: Bool
    private var dotTask: Task<Void, Never>?
    private let log = Logger(subsystem: "com.lowercaselabs.void", category: "Engine")

    /// Friends and their dots, newest last. Empty offline or with no iCloud.
    private(set) var friends: [FriendSummary] = []
    private(set) var friendDots: [FriendDot] = []

    init() {
        LaunchTiming.begin()
        let options = EngineLaunchOptions(arguments: ProcessInfo.processInfo.arguments)
        container = EngineStore.make(inMemory: options.inMemory)
        #if targetEnvironment(simulator)
        friendsEnabled = false
        #else
        friendsEnabled = !options.inMemory && !options.seedFriends
        #endif
        let queueURL = options.inMemory || options.seedFriends ? nil : URL.applicationSupportDirectory.appending(path: "DotOutbox.json")
        friendSync = FriendSync(enabled: friendsEnabled, outboxURL: queueURL)
        LaunchTiming.mark("seed.start")
        if let count = options.seedCount {
            try? EngineFixtures.seed(count: count, into: container.mainContext)
        }
        if options.seedFriends {
            (friends, friendDots) = EngineFixtures.friends()
        }
        LaunchTiming.mark("seed.end")
        LaunchTiming.mark("engine.init.end")
    }

    /// Call after a check-in is inserted or edited (text, tag or isShared changed).
    /// Publishes, updates or withdraws its SharedDot. Never blocks; never throws to the UI.
    func didSave(_ checkIn: CheckIn) {
        let id = checkIn.id
        let dot = SharedDotPayload.shared(checkIn)
        enqueueDot(id: id, dot: dot)
    }

    /// Call after a check-in is deleted.
    func didDelete(id: UUID) {
        enqueueDot(id: id, dot: nil)
    }

    private func enqueueDot(id: UUID, dot: SharedDotPayload?) {
        let previous = dotTask
        dotTask = Task {
            await previous?.value
            await friendSync.enqueue(id: id, dot: dot)
        }
    }

    /// An invite link to send to a friend. Throws when offline / no iCloud account.
    func makeInvite() async throws -> URL {
        try await friendSync.makeInvite(displayName: displayName)
    }

    /// Incoming invite links (and CKShare metadata routed here by the app delegate).
    func handle(url: URL) {
        guard friendsEnabled, FriendSync.isShareURL(url) else { return }
        Task {
            do {
                try await friendSync.accept(url: url, displayName: displayName)
                await refreshFriends()
            } catch { log.info("Invite acceptance deferred: \(error.localizedDescription)") }
        }
    }

    func acceptShare(_ metadata: CKShare.Metadata) async {
        guard friendsEnabled else { return }
        do {
            try await friendSync.accept(metadata: metadata, displayName: displayName)
            await refreshFriends()
        } catch { log.info("Share acceptance deferred: \(error.localizedDescription)") }
    }

    /// Pull friends' dots now (pull-to-refresh, foregrounding).
    func refreshFriends() async {
        guard friendsEnabled else { return }
        await dotTask?.value
        do {
            let entries = try container.mainContext.fetch(FetchDescriptor<CheckIn>(predicate: #Predicate { $0.isShared }))
            let shared = entries.compactMap { SharedDotPayload.shared($0) }
            let snapshot = try await friendSync.refresh(shared: shared, displayName: displayName)
            friends = snapshot.friends
            friendDots = snapshot.dots
        } catch { log.info("Friends unavailable; journal remains local: \(error.localizedDescription)") }
    }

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
        let log = OSLog(subsystem: "com.lowercaselabs.void", category: .pointsOfInterest)
        let signpost = OSSignpostID(log: log)
        os_signpost(.begin, log: log, name: "ClassifyCheckIn", signpostID: signpost)
        defer { os_signpost(.end, log: log, name: "ClassifyCheckIn", signpostID: signpost) }
        return await EmotionClassifier.shared.suggest(text)
    }
}
