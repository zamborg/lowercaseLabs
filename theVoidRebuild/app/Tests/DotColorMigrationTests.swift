import Foundation
import XCTest
@testable import TheVoid

final class DotColorMigrationTests: XCTestCase {
    @MainActor func testOldPublishedColorsAreDurablyReplacedAndSecondLaunchEnqueuesNothing() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "DotOutbox.json")
        let shared = CheckIn(energy: 1, pleasantness: -1, words: ["calm"], isShared: true)
        let secret = CheckIn(words: ["angry"], isShared: false)
        let stale = SharedDotPayload(id: shared.id, hour: SharedDotPayload.roundedHour(shared.createdAt), colors: [PadColor.highUnpleasant.hex])
        var legacy = DotOutbox()
        legacy.set(id: shared.id, dot: stale)
        legacy.acknowledge(try XCTUnwrap(legacy.items[shared.id]))
        var oldJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(legacy)) as? [String: Any])
        oldJSON.removeValue(forKey: "dotColorsVersion") // Actual pre-update format.
        try JSONSerialization.data(withJSONObject: oldJSON).write(to: url)
        let current = [shared, secret].compactMap(SharedDotPayload.shared)
        let sync = FriendSync(enabled: false, outboxURL: url) // Only the network is disabled.
        await sync.migrateColors(shared: current)
        var saved = try JSONDecoder().decode(DotOutbox.self, from: Data(contentsOf: url))
        XCTAssertEqual(saved.dotColorsVersion, 2)
        XCTAssertEqual(saved.items.count, 1)
        XCTAssertNil(saved.items[secret.id], "Private entries must never enter the migration outbox")
        let update = try XCTUnwrap(saved.items[shared.id])
        XCTAssertEqual(update.dot?.colors, PadColor.stops(words: shared.words).map(\.hex))
        XCTAssertNotEqual(update.dot?.colors, stale.colors)
        saved.acknowledge(update) // Acknowledge the actual queued upsert.
        try JSONEncoder().encode(saved).write(to: url, options: .atomic)
        let secondLaunch = FriendSync(enabled: false, outboxURL: url)
        await secondLaunch.migrateColors(shared: current)
        let after = try JSONDecoder().decode(DotOutbox.self, from: Data(contentsOf: url))
        XCTAssertEqual(after.dotColorsVersion, 2)
        XCTAssertTrue(after.items.isEmpty, "The second launch must enqueue nothing")
    }
    @MainActor func testPrivateOnlyJournalMigratesOnceWithoutAnyUpsert() async throws {
        let entry = CheckIn(isShared: false)
        var outbox = DotOutbox()
        XCTAssertTrue(outbox.migrateColors(shared: [entry].compactMap(SharedDotPayload.shared)))
        XCTAssertEqual(outbox.dotColorsVersion, 2)
        XCTAssertTrue(outbox.items.isEmpty)
        XCTAssertFalse(outbox.migrateColors(shared: []))
    }
}
