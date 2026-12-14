import XCTest
import SwiftData
@testable import TheVoid

final class EngineStoreTests: XCTestCase {
    @MainActor func testSeedIsDeterministicAndIdempotent() throws {
        let a = EngineStore.make(inMemory: true)
        let b = EngineStore.make(inMemory: true)
        try EngineFixtures.seed(count: 2000, into: a.mainContext)
        try EngineFixtures.seed(count: 2000, into: b.mainContext)
        try EngineFixtures.seed(count: 2000, into: a.mainContext)
        let descriptor = FetchDescriptor<CheckIn>(sortBy: [SortDescriptor(\.id)])
        let first = try a.mainContext.fetch(descriptor)
        let second = try b.mainContext.fetch(descriptor)
        XCTAssertEqual(first.count, 2000)
        XCTAssertEqual(first.map(\.id), second.map(\.id))
        XCTAssertEqual(first.map(\.createdAt), second.map(\.createdAt))
        XCTAssertEqual(first.map(\.words), second.map(\.words))
        XCTAssertTrue(first.contains { $0.text.isEmpty })
        XCTAssertEqual(first.filter { $0.dotColors.count > 1 }.count, 800)
        XCTAssertTrue(first.contains { Calendar.current.isDateInToday($0.createdAt) })
        XCTAssertTrue(first.allSatisfy { $0.createdAt <= Date() })
        XCTAssertGreaterThan(Set(first.map { Calendar.current.startOfDay(for: $0.createdAt) }).count, 300)
    }

    @MainActor func testLocalSaveEditDeleteSurvivesReopen() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "CheckIns.store")
        let id = UUID()
        do {
            let store = EngineStore.make(inMemory: false, url: url)
            store.mainContext.insert(CheckIn(id: id, text: "Private text", energy: -0.5, words: ["calm"]))
            try store.mainContext.save()
        }
        do {
            let store = EngineStore.make(inMemory: false, url: url)
            let entry = try XCTUnwrap(store.mainContext.fetch(FetchDescriptor<CheckIn>()).first)
            XCTAssertEqual(entry.id, id)
            XCTAssertEqual(entry.text, "Private text")
            XCTAssertFalse(entry.isShared)
            entry.text = "Edited locally"
            try store.mainContext.save()
        }
        do {
            let store = EngineStore.make(inMemory: false, url: url)
            let entry = try XCTUnwrap(store.mainContext.fetch(FetchDescriptor<CheckIn>()).first)
            XCTAssertEqual(entry.text, "Edited locally")
            store.mainContext.delete(entry)
            try store.mainContext.save()
        }
        let store = EngineStore.make(inMemory: false, url: url)
        XCTAssertEqual(try store.mainContext.fetchCount(FetchDescriptor<CheckIn>()), 0)
    }

    func testArgumentsAndFriendFixtures() {
        let options = EngineLaunchOptions(arguments: ["app", "-inMemory", "-seed", "2000", "-seedFriends", "-noClassifier", "-openTimeline"])
        XCTAssertTrue(options.inMemory && options.seedFriends && options.noClassifier && options.openTimeline)
        XCTAssertEqual(options.seedCount, 2000)
        XCTAssertNil(EngineLaunchOptions(arguments: ["-seed", "bad"]).seedCount)
        XCTAssertNil(EngineLaunchOptions(arguments: ["-seed", "-3"]).seedCount)
    }

    func testFixturesAlwaysIsolateStorageAndCloudKitWithoutInMemoryFlag() {
        XCTAssertTrue(EngineLaunchOptions(arguments: ["app", "-seed", "2000"]).isolated)
        XCTAssertTrue(EngineLaunchOptions(arguments: ["app", "-seed", "0"]).isolated)
        XCTAssertTrue(EngineLaunchOptions(arguments: ["app", "-seed", "bad"]).isolated)
        XCTAssertTrue(EngineLaunchOptions(arguments: ["app", "-seed"]).isolated)
        XCTAssertTrue(EngineLaunchOptions(arguments: ["app", "-seedFriends"]).isolated)
        XCTAssertTrue(EngineLaunchOptions(arguments: ["app", "-inMemory"]).isolated)
        XCTAssertFalse(EngineLaunchOptions(arguments: ["app"]).isolated)
        XCTAssertFalse(EngineLaunchOptions(arguments: ["app", "-openTimeline"]).isolated)
    }

    @MainActor func testFriendsAreDeterministicHourOnly() {
        let a = EngineFixtures.friends()
        let b = EngineFixtures.friends()
        XCTAssertEqual(a.0, b.0)
        XCTAssertEqual(a.1, b.1)
        XCTAssertEqual(a.0.count, 4)
        XCTAssertEqual(a.1.filter { $0.colors.count > 1 }.count, 128)
        XCTAssertTrue(a.1.contains { Calendar.current.isDateInToday($0.hour) })
        XCTAssertTrue(a.1.allSatisfy { $0.hour <= Date() })
        XCTAssertTrue(a.1.allSatisfy { $0.hour.timeIntervalSince1970.truncatingRemainder(dividingBy: 3600) == 0 })
    }
}
