import Foundation
import SwiftData
import OSLog

struct EngineLaunchOptions {
    let inMemory: Bool
    /// Fixtures cannot touch a real store or account, even if -inMemory was omitted.
    var isolated: Bool { inMemory || seedRequested || seedFriends || photoFixtures }
    private let seedRequested: Bool
    let seedCount: Int?
    let seedFriends: Bool
    let photoFixtures: Bool
    let noClassifier: Bool
    let openTimeline: Bool

    init(arguments: [String]) {
        seedRequested = arguments.contains("-seed")
        inMemory = arguments.contains("-inMemory")
        seedFriends = arguments.contains("-seedFriends")
        photoFixtures = arguments.contains("-photoFixtures")
        noClassifier = arguments.contains("-noClassifier")
        openTimeline = arguments.contains("-openTimeline")
        if let index = arguments.firstIndex(of: "-seed"), arguments.indices.contains(index + 1),
           let count = Int(arguments[index + 1]), count >= 0 {
            seedCount = min(count, 100_000)
        } else { seedCount = nil }
    }
}

@MainActor enum EngineStore {
    private static let log = Logger(subsystem: "com.lowercaselabs.void", category: "Store")

    static func make(inMemory: Bool, url: URL? = nil) -> ModelContainer {
        LaunchTiming.mark("store.open.start")
        defer { LaunchTiming.mark("store.open.end") }
        let schema = Schema([CheckIn.self])
        if inMemory {
            // A failed in-memory container means SwiftData itself cannot run. There is no
            // disk or network operation here, and no recoverable storage error to hide.
            return memoryContainer(schema)
        }
        let storeURL = url ?? URL.applicationSupportDirectory.appending(path: "CheckIns.store")
        do { try FileManager.default.createDirectory(at: storeURL.deletingLastPathComponent(), withIntermediateDirectories: true) }
        catch { log.error("Cannot create store directory: \(error.localizedDescription)") }
        #if !targetEnvironment(simulator)
        do {
            return try ModelContainer(for: schema, configurations: [ModelConfiguration(
                "CheckIns", schema: schema, url: storeURL,
                cloudKitDatabase: .private("iCloud.com.lowercaseLabs.void"))])
        } catch { log.error("CloudKit store unavailable; opening same store locally: \(error.localizedDescription)") }
        #endif
        do {
            return try ModelContainer(for: schema, configurations: [ModelConfiguration(
                "CheckIns", schema: schema, url: storeURL, cloudKitDatabase: .none)])
        } catch {
            // Preserve the original store. Never delete a user's data to recover launch.
            log.fault("Persistent store unavailable; session is in memory: \(error.localizedDescription)")
            return memoryContainer(schema)
        }
    }

    private static func memoryContainer(_ schema: Schema) -> ModelContainer {
        do {
            return try ModelContainer(for: schema, configurations: [ModelConfiguration(
                schema: schema, isStoredInMemoryOnly: true, cloudKitDatabase: .none)])
        } catch { preconditionFailure("SwiftData cannot create even an in-memory store: \(error)") }
    }
}

@MainActor enum EngineFixtures {
    // Fixed RNG and start of today give identical fixtures within each calendar day.
    static var referenceDate: Date { Calendar.current.startOfDay(for: Date()) }

    private static var preparedSeedPhotos: CheckInPhotos?
    private static func seedPhotos() throws -> CheckInPhotos {
        if let preparedSeedPhotos { return preparedSeedPhotos }
        let photos = try PhotoImageProcessor.prepare(PhotoFixtureImages.load())
        preparedSeedPhotos = photos
        return photos
    }

    static func seed(count: Int, into context: ModelContext) throws {
        guard try context.fetchCount(FetchDescriptor<CheckIn>()) == 0 else { return }
        let photos = count > 0 ? try seedPhotos() : nil
        var random = FixedRandom(state: 0x564f4944)
        for index in 0..<count {
            let word = Feelings.all[Int(random.next() % UInt64(Feelings.all.count))]
            let offset = index < 12 ? Double(index * 7200) : Double(random.next() % (365 * 24 * 3600))
            let anchor = referenceDate
            let words = index % 5 < 2 ? [word.name, Feelings.all.first { $0.point.quadrant != word.point.quadrant && $0.point.distance(to: word.point) > 0.7 }!.name] : (index % 3 == 0 ? [] : [word.name])
            let id = UUID(uuidString: String(format: "00000000-0000-4000-8000-%012x", index + 1))!
            let entry = CheckIn(id: id, createdAt: anchor.addingTimeInterval(-offset),
                text: index % 4 == 0 ? "" : "A moment feeling \(word.name).",
                energy: word.point.energy, pleasantness: word.point.pleasantness,
                words: words, isShared: index % 5 == 0)
            if index % 4 == 0, let photos { entry.attachPhotos(photos) }
            context.insert(entry)
        }
        try context.save()
    }

    static func friends() -> ([FriendSummary], [FriendDot]) {
        let names = ["Alex", "Jordan", "Sam", "Taylor"]
        let friends = names.enumerated().map { FriendSummary(id: "fixture-\($0.offset)", displayName: $0.element) }
        var random = FixedRandom(state: 0x465249454e44)
        var dots: [FriendDot] = []
        for index in 0..<320 {
            let word = Feelings.all[Int(random.next() % UInt64(Feelings.all.count))]
            let hoursBack = index < 12 ? index : Int(random.next() % (24 * 90))
            let hour = referenceDate.addingTimeInterval(-Double(hoursBack) * 3600)
            dots.append(FriendDot(id: "fixture-dot-\(index)", friendID: friends[index % friends.count].id,
                             hour: hour, colors: PadColor.stops(words: index % 5 < 2 ? [word.name, Feelings.all.first { $0.point.quadrant != word.point.quadrant && $0.point.distance(to: word.point) > 0.7 }!.name] : [word.name])))
        }
        dots.sort { $0.hour == $1.hour ? $0.id < $1.id : $0.hour < $1.hour }
        return (friends, dots)
    }
}

private struct FixedRandom {
    var state: UInt64
    mutating func next() -> UInt64 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return state
    }
}
