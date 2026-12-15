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
        container = EngineStore.make(inMemory: options.isolated)
        #if targetEnvironment(simulator)
        friendsEnabled = false
        #else
        friendsEnabled = !options.isolated
        #endif
        let queueURL = options.isolated ? nil : URL.applicationSupportDirectory.appending(path: "DotOutbox.json")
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

    /// An invite link to send to a friend. Throws `FriendsUnavailable` or the CloudKit error.
    func makeInvite() async throws -> URL {
        do { return try await friendSync.makeInvite(displayName: displayName) }
        catch {
            log.error("Invite failed: \(String(describing: error), privacy: .public)")
            throw error
        }
    }

    /// One quiet, honest line per failure. Account problems, being offline and CloudKit
    /// errors are different things; only a missing account asks the user to sign in.
    nonisolated static func inviteMessage(for error: any Error) -> String {
        if case FriendsUnavailable.account(let status) = error {
            switch status {
            case .noAccount: return "Sign in to iCloud in Settings to invite a friend."
            case .restricted: return "iCloud is restricted on this iPhone."
            case .temporarilyUnavailable: return "iCloud is still setting up. Try again in a moment."
            default: return "Couldn't check iCloud. Try again in a moment."
            }
        }
        if case FriendsUnavailable.disabled = error { return "Friends aren't available in this build." }
        if let ck = error as? CKError {
            switch ck.code {
            case .networkUnavailable, .networkFailure: return "You're offline. Try again when you're connected."
            case .serviceUnavailable, .requestRateLimited, .zoneBusy: return "iCloud is busy. Try again in a moment."
            case .notAuthenticated: return "Sign in to iCloud in Settings to invite a friend."
            default: return "Couldn't create an invite (iCloud error \(ck.code.rawValue))."
            }
        }
        if error is URLError { return "You're offline. Try again when you're connected." }
        return "Couldn't create an invite. Try again."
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
            await friendSync.migrateColors(shared: shared)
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

enum FriendsUnavailable: Error, Equatable {
    case account(CKAccountStatus)
    /// Simulator and fixture launches never construct a CloudKit container.
    case disabled
}
