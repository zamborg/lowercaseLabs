import XCTest
import CloudKit
@testable import TheVoid

/// Runs only on a signed rig: the iOS app on an Apple-silicon Mac, signed with a
/// development profile, against the Mac's iCloud account and the Development
/// CloudKit environment. Skipped on the simulator, where no container exists.
final class CloudKitRigTests: XCTestCase {
    func testRealInviteOnSignedRig() async throws {
        try XCTSkipUnless(ProcessInfo.processInfo.isiOSAppOnMac, "needs the signed Mac rig")
        let status = try await CKContainer(identifier: "iCloud.com.lowercaseLabs.void").accountStatus()
        print("RIG accountStatus=\(status.rawValue)")
        let sync = FriendSync(enabled: true)
        do {
            let url = try await sync.makeInvite(displayName: "Rig")
            print("RIG invite ok \(url.absoluteString)")
        } catch {
            print("RIG invite failed: \(String(describing: error)) -> \(Engine.inviteMessage(for: error))")
            XCTFail("invite failed: \(error)")
        }
    }
}
