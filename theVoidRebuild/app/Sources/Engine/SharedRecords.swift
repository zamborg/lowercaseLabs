import Foundation
import CloudKit

/// The only value allowed across the private-journal/friends boundary.
/// It cannot carry text, words, pad coordinates, titles, audio or minute precision.
struct SharedDotPayload: Codable, Equatable, Sendable {
    let id: UUID
    let hour: Date
    let colors: [String]

    @MainActor static func shared(_ checkIn: CheckIn) -> SharedDotPayload? {
        guard checkIn.isShared else { return nil }
        return SharedDotPayload(id: checkIn.id, hour: roundedHour(checkIn.createdAt), colors: checkIn.dotColors.map(\.hex))
    }

    static func roundedHour(_ date: Date) -> Date {
        Date(timeIntervalSince1970: floor(date.timeIntervalSince1970 / 3600) * 3600)
    }
}

enum SharedRecords {
    static let dotsZoneName = "VoidDotsV1"
    static let invitesZoneName = "VoidInvitesV1"
    static let dotKeys: Set<String> = ["id", "ownerId", "createdAt", "colors"]
    static let claimKeys: Set<String> = ["responderID", "responderShareURL"]
    static let inviteKeys: Set<String> = ["inviterName", "responderName", "responderID", "responderShareURL", "inviterShareURL", "finished"]

    /// Deliberately accepts only the four public fields. Never give this builder a CheckIn.
    static func dot(id: UUID, ownerID: String, hour: Date, colors: [String]) -> CKRecord {
        let zone = CKRecordZone.ID(zoneName: dotsZoneName)
        let record = CKRecord(recordType: "SharedDot", recordID: CKRecord.ID(recordName: id.uuidString, zoneID: zone))
        record["id"] = id.uuidString
        record["ownerId"] = ownerID
        record["createdAt"] = SharedDotPayload.roundedHour(hour)
        record["colors"] = colors
        return record
    }

    static func invite(id: UUID, displayName: String) -> CKRecord {
        let zone = CKRecordZone.ID(zoneName: invitesZoneName)
        let record = CKRecord(recordType: "Invite", recordID: CKRecord.ID(recordName: id.uuidString, zoneID: zone))
        record["inviterName"] = String(displayName.prefix(80))
        return record
    }

    static func inviteClaim(inviteID: CKRecord.ID, responderID: String, shareURL: URL) -> CKRecord {
        let recordID = CKRecord.ID(recordName: inviteID.recordName + ".claim", zoneID: inviteID.zoneID)
        let record = CKRecord(recordType: "InviteClaim", recordID: recordID)
        record["responderID"] = responderID
        record["responderShareURL"] = shareURL.absoluteString
        return record
    }

    static func friendDot(_ record: CKRecord, ownerID: String) -> FriendDot? {
        guard record.recordType == "SharedDot", Set(record.allKeys()) == dotKeys,
              let id = record["id"] as? String, UUID(uuidString: id) != nil,
              record["ownerId"] as? String == ownerID,
              let date = record["createdAt"] as? Date,
              date == SharedDotPayload.roundedHour(date),
              let hex = record["colors"] as? [String], (1...49).contains(hex.count) else { return nil }
        let colors = hex.compactMap(OKLab.init(hexString:))
        guard colors.count == hex.count else { return nil }
        return FriendDot(id: "\(ownerID)/\(id)", friendID: ownerID, hour: date, colors: colors)
    }
}

/// Durable last-write-wins intent, with no private content. Reconciliation repairs the
/// tiny window between a journal save and queueing its projection after a process exit.
struct DotOutbox: Codable, Sendable {
    struct Item: Codable, Equatable, Sendable {
        var revision: UUID = UUID()
        let id: UUID
        let dot: SharedDotPayload? // nil is a withdrawal, including private edits
    }
    private(set) var items: [UUID: Item] = [:]
    private(set) var publishedIDs: Set<UUID> = []
    private(set) var dotColorsVersion = 1
    private enum CodingKeys: String, CodingKey { case items, publishedIDs, dotColorsVersion }
    init() { }
    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        items = try values.decodeIfPresent([UUID: Item].self, forKey: .items) ?? [:]
        publishedIDs = try values.decodeIfPresent(Set<UUID>.self, forKey: .publishedIDs) ?? []
        dotColorsVersion = try values.decodeIfPresent(Int.self, forKey: .dotColorsVersion) ?? 1
    }
    /// Queue current projections before advancing the marker; one atomic outbox
    /// write persists both, so a process exit can safely retry this idempotent migration.
    mutating func migrateColors(shared: [SharedDotPayload]) -> Bool {
        guard dotColorsVersion < 2 else { return false }
        for dot in shared { set(id: dot.id, dot: dot) }
        dotColorsVersion = 2
        return true
    }
    mutating func notePublication(id: UUID) { publishedIDs.insert(id) }
    mutating func set(id: UUID, dot: SharedDotPayload?) {
        // A check-in that has always been private creates no record or network intent.
        guard dot != nil || publishedIDs.contains(id) || items[id]?.dot != nil else { return }
        items[id] = Item(id: id, dot: dot)
    }
    mutating func acknowledge(_ item: Item) {
        if item.dot == nil { publishedIDs.remove(item.id) }
        else { publishedIDs.insert(item.id) }
        if items[item.id]?.revision == item.revision { items.removeValue(forKey: item.id) }
    }
}
