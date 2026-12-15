import Foundation
import CloudKit
import OSLog

actor FriendSync {
    struct Snapshot: Sendable { var friends: [FriendSummary]; var dots: [FriendDot] }
    private let enabled: Bool
    private let outboxURL: URL?
    private var outbox: DotOutbox
    private var flushing = false
    private var mutationRevision: UInt64 = 0
    private var initialized = false
    private var ownerID: String?
    private var pendingInvites: Set<URL> = []
    private var restored = false
    private var pendingInvitesURL: URL? { outboxURL?.deletingLastPathComponent().appending(path: "PendingInvites.json") }
    private var retryTask: Task<Void, Never>?
    private var retrySeconds: UInt64 = 5
    private var cloud: CKContainer?
    private let log = Logger(subsystem: "com.lowercaselabs.void", category: "Friends")
    private var name = ""

    init(enabled: Bool, outboxURL: URL? = nil) {
        self.enabled = enabled
        self.outboxURL = outboxURL
        self.outbox = DotOutbox()
    }

    /// Actor-isolated, called only after launch. Initializing Engine does no outbox I/O.
    private func restoreIfNeeded() {
        guard !restored else { return }
        restored = true
        if let outboxURL, let data = try? Data(contentsOf: outboxURL), let saved = try? JSONDecoder().decode(DotOutbox.self, from: data) {
            outbox = saved
        }
        if let url = pendingInvitesURL, let data = try? Data(contentsOf: url),
           let urls = try? JSONDecoder().decode(Set<URL>.self, from: data) {
            pendingInvites = Set(urls.filter(Self.isShareURL))
        }
    }

    private func persistInvites() {
        guard let pendingInvitesURL else { return }
        do {
            try FileManager.default.createDirectory(at: pendingInvitesURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONEncoder().encode(pendingInvites).write(to: pendingInvitesURL, options: .atomic)
        } catch { log.error("Cannot persist invitation retry: \(error.localizedDescription)") }
    }

    func enqueue(id: UUID, dot: SharedDotPayload?) {
        restoreIfNeeded()
        mutationRevision &+= 1
        outbox.set(id: id, dot: dot)
        persist()
        Task { await flush() }
    }

    /// Re-project existing shared entries before any network prepare/retry.
    func migrateColors(shared: [SharedDotPayload]) {
        restoreIfNeeded()
        guard outbox.migrateColors(shared: shared) else { return }
        mutationRevision &+= 1
        persist()
        Task { await flush() }
    }

    private func persist() {
        guard let outboxURL else { return }
        do {
            try FileManager.default.createDirectory(at: outboxURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONEncoder().encode(outbox).write(to: outboxURL, options: .atomic)
        } catch { log.error("Cannot persist dot intent; next refresh reconciles journal: \(error.localizedDescription)") }
    }

    private func container() throws -> CKContainer {
        guard enabled else { throw FriendsUnavailable.disabled }
        if let cloud { return cloud }
        let result = CKContainer(identifier: "iCloud.com.lowercaseLabs.void")
        cloud = result
        return result
    }

    private var dotsZone: CKRecordZone.ID { CKRecordZone.ID(zoneName: SharedRecords.dotsZoneName) }
    private var invitesZone: CKRecordZone.ID { CKRecordZone.ID(zoneName: SharedRecords.invitesZoneName) }

    private func prepare() async throws -> CKContainer {
        restoreIfNeeded()
        let cloud = try container()
        let status = try await cloud.accountStatus()
        guard status == .available else { throw FriendsUnavailable.account(status) }
        let user = try await cloud.userRecordID().recordName
        if ownerID != user { initialized = false; ownerID = user }
        if !initialized {
            _ = try await cloud.privateCloudDatabase.modifyRecordZones(saving: [CKRecordZone(zoneID: dotsZone), CKRecordZone(zoneID: invitesZone)], deleting: [])
            try await subscribe(cloud.privateCloudDatabase, id: "void-private-v1")
            try await subscribe(cloud.sharedCloudDatabase, id: "void-shared-v1")
            initialized = true
        }
        return cloud
    }

    private func subscribe(_ database: CKDatabase, id: String) async throws {
        let subscription = CKDatabaseSubscription(subscriptionID: id)
        let info = CKSubscription.NotificationInfo()
        info.shouldSendContentAvailable = true
        subscription.notificationInfo = info
        _ = try await database.save(subscription)
    }

    private func flush() async {
        guard enabled, !flushing, !outbox.items.isEmpty else { return }
        flushing = true
        defer { flushing = false }
        do {
            let cloud = try await prepare()
            guard let ownerID else { return }
            while let item = outbox.items.values.first {
                if let dot = item.dot {
                    outbox.notePublication(id: item.id)
                    persist()
                    let record = SharedRecords.dot(id: dot.id, ownerID: ownerID, hour: dot.hour, colors: dot.colors)
                    let result = try await cloud.privateCloudDatabase.modifyRecords(saving: [record], deleting: [], savePolicy: .allKeys, atomically: true)
                    _ = try result.saveResults[record.recordID]?.get()
                } else {
                    let id = CKRecord.ID(recordName: item.id.uuidString, zoneID: dotsZone)
                    do { _ = try await cloud.privateCloudDatabase.deleteRecord(withID: id) }
                    catch let error as CKError where error.code == .unknownItem { /* already withdrawn */ }
                }
                outbox.acknowledge(item)
                persist()
            }
            retrySeconds = 5
            if pendingInvites.isEmpty { retryTask?.cancel(); retryTask = nil }
        } catch {
            log.info("Dot sync deferred: \(error.localizedDescription)")
            scheduleRetry()
        }
    }

    private func scheduleRetry() {
        guard enabled, retryTask == nil else { return }
        let seconds = retrySeconds
        retrySeconds = min(300, retrySeconds * 2)
        retryTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(seconds))
            guard !Task.isCancelled else { return }
            await self?.retry()
        }
    }
    private func retry() async {
        retryTask = nil
        for url in Array(pendingInvites) {
            do { try await accept(url: url, displayName: name) }
            catch { log.info("Invite retry deferred: \(error.localizedDescription)") }
        }
        await flush()
        if !pendingInvites.isEmpty || !outbox.items.isEmpty { scheduleRetry() }
    }

    func makeInvite(displayName: String) async throws -> URL {
        name = displayName
        let cloud = try await prepare()
        _ = try await ownDotsShare(cloud, adding: nil)
        let root = SharedRecords.invite(id: UUID(), displayName: name)
        let share = CKShare(rootRecord: root)
        share.publicPermission = .readWrite
        share[CKShare.SystemFieldKey.title] = "The Void invitation"
        let result = try await cloud.privateCloudDatabase.modifyRecords(saving: [root, share], deleting: [], savePolicy: .ifServerRecordUnchanged, atomically: true)
        _ = try result.saveResults[root.recordID]?.get()
        let saved = try result.saveResults[share.recordID]?.get() as? CKShare
        guard let url = saved?.url else { throw CKError(.internalError) }
        return url
    }

    /// This share is always private. A peer can read only after explicit addition by ID.
    private func ownDotsShare(_ cloud: CKContainer, adding user: CKRecord.ID?) async throws -> CKShare {
        let db = cloud.privateCloudDatabase
        let profileID = CKRecord.ID(recordName: "profile", zoneID: dotsZone)
        let profile: CKRecord
        do { profile = try await db.record(for: profileID) }
        catch let error as CKError where error.code == .unknownItem { profile = CKRecord(recordType: "FriendProfile", recordID: profileID) }
        let safeName = String(name.prefix(80))
        if profile["displayName"] as? String != safeName {
            profile["displayName"] = safeName
            _ = try await db.save(profile)
        }
        let shareID = CKRecord.ID(recordName: CKRecordNameZoneWideShare, zoneID: dotsZone)
        let share: CKShare
        var changed = false
        do {
            guard let existing = try await db.record(for: shareID) as? CKShare else { throw CKError(.internalError) }
            share = existing
        } catch let error as CKError where error.code == .unknownItem {
            share = CKShare(recordZoneID: dotsZone)
            changed = true
        }
        if share.publicPermission != .none { share.publicPermission = .none; changed = true }
        if let user, !share.participants.contains(where: { $0.userIdentity.userRecordID == user && $0.permission == .readOnly }) {
            let participants = try await cloud.shareParticipants(forUserRecordIDs: [user])
            guard let participant = try participants[user]?.get() else { throw CKError(.unknownItem) }
            participant.permission = .readOnly
            share.addParticipant(participant)
            changed = true
        }
        // Reading in response to a push must not write unchanged records and produce
        // another push indefinitely.
        guard changed else { return share }
        guard let saved = try await db.save(share) as? CKShare else { throw CKError(.internalError) }
        return saved
    }

    func accept(url: URL, displayName: String) async throws {
        guard Self.isShareURL(url) else { throw CKError(.invalidArguments) }
        restoreIfNeeded()
        name = displayName
        pendingInvites.insert(url); persistInvites()
        do {
            let cloud = try await prepare()
            guard let metadata = try await cloud.shareMetadatas(for: [url])[url]?.get() else { throw CKError(.invalidArguments) }
            try await accept(metadata: metadata, displayName: displayName)
        } catch {
            if let ckError = error as? CKError, [.unknownItem, .permissionFailure, .invalidArguments].contains(ckError.code) {
                pendingInvites.remove(url); persistInvites()
            } else { scheduleRetry() }
            throw error
        }
    }

    func accept(metadata: CKShare.Metadata, displayName: String) async throws {
        guard metadata.containerIdentifier == "iCloud.com.lowercaseLabs.void" else { throw CKError(.invalidArguments) }
        restoreIfNeeded()
        name = displayName
        let url = metadata.share.url
        if let url, Self.isShareURL(url) { pendingInvites.insert(url); persistInvites() }
        do {
            let cloud = try await prepare()
            let zone = metadata.share.recordID.zoneID
            let isInvite = zone.zoneName == SharedRecords.invitesZoneName && metadata.hierarchicalRootRecordID != nil
            let isDots = zone.zoneName == SharedRecords.dotsZoneName && metadata.share.publicPermission == .none
            guard isInvite || isDots else { throw CKError(.permissionFailure) }
            if metadata.participantStatus != .accepted {
                _ = try await cloud.accept([metadata])[metadata]?.get()
            }
            if isInvite, let root = metadata.hierarchicalRootRecordID {
                let record = try await cloud.sharedCloudDatabase.record(for: root)
                try await replyToInvite(record, owner: metadata.ownerIdentity.userRecordID, cloud: cloud)
            }
            if let url { pendingInvites.remove(url); persistInvites() }
        } catch { scheduleRetry(); throw error }
    }

    private func replyToInvite(_ record: CKRecord, owner: CKRecord.ID?, cloud: CKContainer) async throws {
        guard record.recordType == "Invite", Set(record.allKeys()).isSubset(of: SharedRecords.inviteKeys),
              let owner, let ownerID, owner.recordName != ownerID else { return }
        if let responder = record["responderID"] as? String, responder != ownerID { return }
        let share = try await ownDotsShare(cloud, adding: owner)
        guard let url = share.url else { throw CKError(.internalError) }
        let safeName = String(name.prefix(80))
        var changed = record["responderID"] as? String != ownerID || record["responderName"] as? String != safeName || record["responderShareURL"] as? String != url.absoluteString
        record["responderID"] = ownerID
        record["responderName"] = safeName
        record["responderShareURL"] = url.absoluteString
        if let value = record["inviterShareURL"] as? String, let incoming = URL(string: value) {
            try await acceptPrivateDots(url: incoming, expectedOwner: owner.recordName, cloud: cloud)
            if (record["finished"] as? Int) != 1 { record["finished"] = 1; changed = true }
        }
        if changed { _ = try await cloud.sharedCloudDatabase.save(record) }
    }

    private func acceptPrivateDots(url: URL, expectedOwner: String, cloud: CKContainer) async throws {
        guard Self.isShareURL(url), let metadata = try await cloud.shareMetadatas(for: [url])[url]?.get(),
              metadata.ownerIdentity.userRecordID?.recordName == expectedOwner,
              metadata.share.recordID.zoneID.zoneName == SharedRecords.dotsZoneName,
              metadata.share.publicPermission == .none else { throw CKError(.permissionFailure) }
        if metadata.participantStatus != .accepted { _ = try await cloud.accept([metadata])[metadata]?.get() }
    }

    private func processOwnedInvite(_ record: CKRecord, cloud: CKContainer) async throws {
        guard record.recordType == "Invite", Set(record.allKeys()).isSubset(of: SharedRecords.inviteKeys),
              let responder = record["responderID"] as? String, responder != ownerID,
              let value = record["responderShareURL"] as? String, let url = URL(string: value) else { return }
        let db = cloud.privateCloudDatabase
        let claimID = CKRecord.ID(recordName: record.recordID.recordName + ".claim", zoneID: invitesZone)
        let claim: CKRecord
        do { claim = try await db.record(for: claimID) }
        catch let error as CKError where error.code == .unknownItem {
            guard record.lastModifiedUserRecordID?.recordName == responder else { throw CKError(.permissionFailure) }
            // This unshared receipt cannot be rewritten by invite-link holders. A CAS
            // creates exactly one winner even if the inviter has multiple devices.
            let candidate = SharedRecords.inviteClaim(inviteID: record.recordID, responderID: responder, shareURL: url)
            do { claim = try await db.save(candidate) }
            catch let error as CKError where error.code == .serverRecordChanged { claim = try await db.record(for: claimID) }
        }
        guard claim["responderID"] as? String == responder,
              claim["responderShareURL"] as? String == value else { return }
        if record["inviterShareURL"] == nil {
            try await acceptPrivateDots(url: url, expectedOwner: responder, cloud: cloud)
            let share = try await ownDotsShare(cloud, adding: CKRecord.ID(recordName: responder))
            guard let shareURL = share.url else { throw CKError(.internalError) }
            record["inviterShareURL"] = shareURL.absoluteString
            _ = try await db.save(record)
        } else if (record["finished"] as? Int) == 1 {
            let shareID = CKRecord.ID(recordName: CKRecordNameZoneWideShare, zoneID: dotsZone)
            guard let dotsShare = try await db.record(for: shareID) as? CKShare,
                  dotsShare.participants.contains(where: { $0.userIdentity.userRecordID?.recordName == responder && $0.acceptanceStatus == .accepted }) else { return }
            // Revoke first; remove the root and private receipt afterwards. Each step
            // tolerates an interrupted previous cleanup without reopening the link.
            var ids: [CKRecord.ID] = []
            if let shareID = record.share?.recordID { ids.append(shareID) }
            ids += [record.recordID, claimID]
            for id in ids {
                do { _ = try await db.deleteRecord(withID: id) }
                catch let error as CKError where error.code == .unknownItem { }
            }
        }
    }

    func refresh(shared: [SharedDotPayload], displayName: String) async throws -> Snapshot {
        restoreIfNeeded()
        name = displayName
        if !pendingInvites.isEmpty {
            for url in Array(pendingInvites) {
                do { try await accept(url: url, displayName: displayName) }
                catch { log.info("Pending invite deferred: \(error.localizedDescription)") }
            }
        }
        let cloud = try await prepare()
        // Repair an interrupted didSave/didDelete, including withdrawal while offline.
        let revision = mutationRevision
        let ownRecords = try await records(in: dotsZone, database: cloud.privateCloudDatabase)
        // Never overwrite a newer private/delete intent with a stale refresh snapshot.
        if mutationRevision == revision {
            let sharedIDs = Set(shared.map(\.id))
            var remote: [UUID: SharedDotPayload] = [:]
            for record in ownRecords where record.recordType == "SharedDot" {
                if let id = UUID(uuidString: record.recordID.recordName) {
                    outbox.notePublication(id: id)
                    if let hour = record["createdAt"] as? Date, let colors = record["colors"] as? [String] {
                        remote[id] = SharedDotPayload(id: id, hour: hour, colors: colors)
                    }
                    if !sharedIDs.contains(id) { outbox.set(id: id, dot: nil) }
                }
            }
            for dot in shared where remote[dot.id] != dot { outbox.set(id: dot.id, dot: dot) }
            persist()
        }
        await flush()
        _ = try await ownDotsShare(cloud, adding: nil)
        for invite in try await records(in: invitesZone, database: cloud.privateCloudDatabase) where invite.recordType == "Invite" {
            do { try await processOwnedInvite(invite, cloud: cloud) }
            catch { log.info("Invite handshake deferred: \(error.localizedDescription)") }
        }
        var friends: [FriendSummary] = []
        var dots: [FriendDot] = []
        for zone in try await cloud.sharedCloudDatabase.allRecordZones() {
            if zone.zoneID.zoneName == SharedRecords.invitesZoneName {
                for invite in try await records(in: zone.zoneID, database: cloud.sharedCloudDatabase) where invite.recordType == "Invite" {
                    do { try await replyToInvite(invite, owner: CKRecord.ID(recordName: zone.zoneID.ownerName), cloud: cloud) }
                    catch { log.info("Incoming handshake deferred: \(error.localizedDescription)") }
                }
            } else if zone.zoneID.zoneName == SharedRecords.dotsZoneName {
                let records = try await records(in: zone.zoneID, database: cloud.sharedCloudDatabase)
                let profile = records.first { $0.recordType == "FriendProfile" && $0.recordID.recordName == "profile" }
                friends.append(FriendSummary(id: zone.zoneID.ownerName, displayName: profile?["displayName"] as? String ?? "Friend"))
                dots += records.compactMap { SharedRecords.friendDot($0, ownerID: zone.zoneID.ownerName) }
            }
        }
        dots.sort { $0.hour == $1.hour ? $0.id < $1.id : $0.hour < $1.hour }
        friends.sort { $0.displayName < $1.displayName }
        return Snapshot(friends: friends, dots: dots)
    }

    private func records(in zone: CKRecordZone.ID, database: CKDatabase) async throws -> [CKRecord] {
        var token: CKServerChangeToken?
        var records: [CKRecord.ID: CKRecord] = [:]
        while true {
            let page = try await database.recordZoneChanges(inZoneWith: zone, since: token)
            for (id, result) in page.modificationResultsByID { records[id] = try result.get().record }
            for deletion in page.deletions { records.removeValue(forKey: deletion.recordID) }
            token = page.changeToken
            if !page.moreComing { return Array(records.values) }
        }
    }

    static func isShareURL(_ url: URL) -> Bool {
        url.scheme == "https" && (url.host == "www.icloud.com" || url.host == "icloud.com") && url.path.hasPrefix("/share/")
    }
}
