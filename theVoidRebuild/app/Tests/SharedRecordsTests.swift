import XCTest
import CloudKit
@testable import TheVoid

final class SharedRecordsTests: XCTestCase {
    @MainActor func testPrivateNeverProducesPublicPayload() {
        let checkIn = CheckIn(text: "THIS MUST STAY PRIVATE", words: ["angry"], isShared: false)
        XCTAssertNil(SharedDotPayload.shared(checkIn))
        checkIn.isShared = true
        let payload = SharedDotPayload.shared(checkIn)
        XCTAssertEqual(payload?.colors, checkIn.dotColors.map(\.hex))
        checkIn.isShared = false
        XCTAssertNil(SharedDotPayload.shared(checkIn))
    }

    func testDotRecordHasExactlyThePublicKeysAndHour() throws {
        let id = UUID()
        let record = SharedRecords.dot(id: id, ownerID: "owner", hour: Date(timeIntervalSince1970: 7_399), colors: ["#d9262f", "#0e9466"])
        XCTAssertEqual(Set(record.allKeys()), ["id", "ownerId", "createdAt", "colors"])
        XCTAssertEqual(record["id"] as? String, id.uuidString)
        XCTAssertEqual(record["createdAt"] as? Date, Date(timeIntervalSince1970: 7_200))
        XCTAssertEqual(record.recordID.zoneID.zoneName, "VoidDotsV1")
        XCTAssertEqual(SharedRecords.friendDot(record, ownerID: "owner")?.colors.count, 2)
        record["text"] = "poisoned extra field"
        XCTAssertNil(SharedRecords.friendDot(record, ownerID: "owner"))
    }

    func testInviteAndPrivateClaimAllowlistsExcludeContentAndColors() {
        let invite = SharedRecords.invite(id: UUID(), displayName: "Alex")
        XCTAssertEqual(Set(invite.allKeys()), ["inviterName"])
        invite["responderName"] = "Sam"
        invite["responderID"] = "sam-id"
        invite["responderShareURL"] = "https://www.icloud.com/share/b"
        invite["inviterShareURL"] = "https://www.icloud.com/share/a"
        invite["finished"] = 1
        XCTAssertEqual(Set(invite.allKeys()), SharedRecords.inviteKeys)
        XCTAssertTrue(SharedRecords.inviteKeys.isDisjoint(with: SharedRecords.dotKeys))
        let claim = SharedRecords.inviteClaim(inviteID: invite.recordID, responderID: "sam-id", shareURL: URL(string: "https://www.icloud.com/share/b")!)
        XCTAssertEqual(Set(claim.allKeys()), ["responderID", "responderShareURL"])
        XCTAssertEqual(Set(claim.allKeys()), SharedRecords.claimKeys)
        XCTAssertNil(claim.parent) // never part of the public invite share hierarchy
        XCTAssertNil(claim.share)
        XCTAssertEqual(claim.recordID.zoneID.zoneName, "VoidInvitesV1")
    }

    func testOfflineQueueCoalescesSharingAndDoesNotResurrectAfterDelete() throws {
        let id = UUID()
        let dot = SharedDotPayload(id: id, hour: Date(timeIntervalSince1970: 3600), colors: ["#2741cf"])
        var queue = DotOutbox()
        queue.set(id: id, dot: nil)
        XCTAssertTrue(queue.items.isEmpty, "Always-private check-ins do not even send a delete")
        queue.set(id: id, dot: dot)
        let inFlight = try XCTUnwrap(queue.items[id])
        queue.notePublication(id: id)
        queue.set(id: id, dot: nil)
        queue.acknowledge(inFlight)
        XCTAssertNotNil(queue.items[id], "Old in-flight shared ack must not erase newer delete")
        XCTAssertNil(queue.items[id]?.dot)
        let saved = try JSONEncoder().encode(queue)
        var reloaded = try JSONDecoder().decode(DotOutbox.self, from: saved)
        let withdrawal = try XCTUnwrap(reloaded.items[id])
        XCTAssertNil(withdrawal.dot)
        reloaded.acknowledge(withdrawal)
        XCTAssertTrue(reloaded.items.isEmpty)
        XCTAssertTrue(reloaded.publishedIDs.isEmpty)
        reloaded.set(id: id, dot: dot)
        XCTAssertEqual(reloaded.items[id]?.dot, dot)
        let json = String(decoding: saved, as: UTF8.self)
        XCTAssertFalse(json.contains("text"))
        XCTAssertFalse(json.contains("words"))
    }

    func testUnavailableCloudKitDoesNotBreakLocalJournal() async throws {
        let sync = FriendSync(enabled: false)
        await sync.enqueue(id: UUID(), dot: nil)
        do {
            _ = try await sync.makeInvite(displayName: "Offline")
            XCTFail("Invite cannot succeed without CloudKit")
        } catch { XCTAssertEqual(error as? FriendsUnavailable, .disabled) }
    }

    /// TestFlight 2612140941 told a signed-in, online user to "sign in to iCloud" for
    /// every failure. Only a missing account may ask the user to sign in.
    func testInviteMessagesDistinguishAccountNetworkAndCloudKit() {
        let signIn = Engine.inviteMessage(for: FriendsUnavailable.account(.noAccount))
        XCTAssertTrue(signIn.contains("Sign in"))
        for status in [CKAccountStatus.restricted, .temporarilyUnavailable, .couldNotDetermine] {
            XCTAssertFalse(Engine.inviteMessage(for: FriendsUnavailable.account(status)).contains("Sign in"), "\(status)")
        }
        XCTAssertTrue(Engine.inviteMessage(for: CKError(.networkUnavailable)).contains("offline"))
        XCTAssertTrue(Engine.inviteMessage(for: URLError(.notConnectedToInternet)).contains("offline"))
        let server = Engine.inviteMessage(for: CKError(.permissionFailure))
        XCTAssertFalse(server.contains("Sign in"))
        XCTAssertTrue(server.contains("\(CKError.Code.permissionFailure.rawValue)"))
        XCTAssertFalse(Engine.inviteMessage(for: FriendsUnavailable.disabled).contains("Sign in"))
    }

    func testDisabledCloudKitPersistsAndRestoresWithdrawalIntent() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "DotOutbox.json")
        let id = UUID()
        let sync = FriendSync(enabled: false, outboxURL: url)
        let dot = SharedDotPayload(id: id, hour: Date(timeIntervalSince1970: 3600), colors: ["#f29d00"])
        await sync.enqueue(id: id, dot: dot)
        let pending = try JSONDecoder().decode(DotOutbox.self, from: Data(contentsOf: url))
        XCTAssertEqual(pending.items[id]?.dot, dot)
        let restarted = FriendSync(enabled: false, outboxURL: url)
        await restarted.enqueue(id: id, dot: nil)
        let restored = try JSONDecoder().decode(DotOutbox.self, from: Data(contentsOf: url))
        XCTAssertNotNil(restored.items[id])
        XCTAssertNil(restored.items[id]?.dot)
    }

    func testInviteRejectsForeignAndInsecureURLs() {
        XCTAssertTrue(FriendSync.isShareURL(URL(string: "https://www.icloud.com/share/abc")!))
        XCTAssertFalse(FriendSync.isShareURL(URL(string: "https://attacker.example/share/abc")!))
        XCTAssertFalse(FriendSync.isShareURL(URL(string: "http://www.icloud.com/share/abc")!))
        XCTAssertFalse(FriendSync.isShareURL(URL(string: "https://www.icloud.com/other/abc")!))
    }
}
