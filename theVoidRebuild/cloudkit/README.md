CloudKit friends use two private-database custom zones. The SwiftData/Core Data
zone is never shared and never read by FriendSync.

- VoidDotsV1: SharedDot {id, ownerId, createdAt rounded down to the hour, colors}
  and FriendProfile {displayName}. The zone CKShare always has publicPermission
  .none; explicitly looked-up peers receive .readOnly permission.
- VoidInvitesV1: each Invite is its own record share, public read/write, with
  only the inviter name and mutual handshake. InviteClaim is an unshared private
  receipt binding the first authenticated responder ID and its private share URL.
  It has no parent and is never added to the invitation share hierarchy.

B accepts A's bootstrap invite, privately adds A by CloudKit userRecordID to B's
dots share, and replies with B's private URL. A authenticates the reply writer,
creates the private CAS receipt, adds B to A's private dots share, accepts B's
private share, and writes A's private URL. B accepts it and acknowledges. A checks
B's actual private-share participant status, revokes the public invite share,
and deletes the invite and receipt. A leaked invite URL grants no dot access;
it can win the initial invitation race or disrupt that handshake, as any public
bearer invitation can, but cannot replace a privately claimed recipient.

Dot intent is saved atomically off the main actor before networking. Last-write
wins coalescing and revision acknowledgments preserve a newer withdrawal while
an older publish is in flight. Journal reconciliation on foreground repairs a
process exit between SwiftData save and enqueuing. Reconciliation checks for newer
edits while awaiting CloudKit; it cannot republish a stale shared snapshot after
a private edit. Failed dot/initial-invite delivery retries with 5...300 second
backoff and survives process restart; remaining handshake stages retry on push,
foreground or refresh. UI never waits on dot publication. No CloudKit container
is constructed in simulator/-inMemory/-seedFriends launches.

Development schema was exported, extended without removing existing types,
validated, imported, then re-exported on 2026-12-13 using the previously saved
management token (no account or password step):

    xcrun cktool import-schema --team-id 9G57J2JMF7 \
      --container-id iCloud.com.lowercaseLabs.void --environment development \
      --validate --file cloudkit/development.ckdb

The exact server export is development-imported.ckdb. Legacy CD_Entry/Dot/Users
record types were preserved; the new code neither reads nor writes legacy Dot.
No production schema was deployed and no real records were deleted.

Verification: real CKRecord builders, exact key allowlists, hour rounding,
private/shared/private projection, offline queue persistence/coalescing/stale
acknowledgments, invalid URL rejection, and disabled CloudKit behavior are unit
tested on iPhone 17 Pro simulator iOS 26.5. The actual app's local storage and
classifier run with CloudKit unavailable there. Only CloudKit availability is
substituted; records and queue serialization are real code.

NOT verified: actual two-account invite/accept reciprocity, private-share
participant lookup, authenticated lastModifiedUserRecordID values, silent APNs,
device/account changes, real airplane-mode reconnection, shared-dot propagation
or withdrawal latency, multi-device conflicts or the friends cap. The simulator
cannot prove these paths because it has no signed CloudKit entitlement/account.
The management token proves schema operations only. The sharing milestone is
implemented and locally verified; its real-account flow remains unverified.

Production step for Zubin (after two-account development flows pass): open
CloudKit Console, select iCloud.com.lowercaseLabs.void, Development → Schema →
Deploy Schema Changes, review SharedDot, FriendProfile, Invite, InviteClaim and
the actual SwiftData-generated CheckIn schema, then deploy to Production. The
SwiftData schema must first be initialized by a signed development app with an
iCloud account; schema import here covers friends types, not that runtime step.
