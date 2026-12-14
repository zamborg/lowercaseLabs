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

SwiftData development schema derivation (2026-12-13)

The actual Core/CheckIn.swift, Feelings.swift and PadColor.swift were compiled
with cloudkit/dump-model.swift on this Mac. It calls the public
`NSManagedObjectModel.makeManagedObjectModel(for: [CheckIn.self])` API; it does
not hand-copy the Swift source into a different model. Raw output is checked in
as checkin-managed-model.json. The same model shape is asserted by SchemaTests
on iOS 26.5 simulator, guarding against a future model change silently missing
from the deployed schema.

Reproduce the model and derived record definition from the project root:

    xcrun swiftc -parse-as-library -module-name VoidSchemaDump \
      app/Sources/Core/CheckIn.swift app/Sources/Core/Feelings.swift \
      app/Sources/Core/PadColor.swift cloudkit/dump-model.swift \
      -o /tmp/void-dump-model
    /tmp/void-dump-model > cloudkit/checkin-managed-model.json
    python3 cloudkit/derive-checkin-schema.py

The mapper follows Apple's [Core Data record mapping documentation](https://developer.apple.com/documentation/coredata/reading-cloudkit-records-for-core-data):
the CheckIn entity becomes CD_CheckIn, with CD_entityName and CD_ fields. Observed
NSAttributeType values map to timestamp (createdAt), double (energy/pleasantness),
string (UUID id/text), int64 (isShared/mlSuggested), and bytes (words transformable,
NSSecureUnarchiveFromData). Variable-length text and words get _ckAsset fields;
UUID is a fixed UUID attribute, so it does not. There are no relationships or
inheritance and no additional CDMR record type. Query/sort indexes were added for
scalar fields and entityName; these indexes are schema choices, not inferred
runtime requirements. The CD_CheckIn definition was appended to development.ckdb,
validated/imported with cktool, then server-exported as development-imported.ckdb.

This is derived schema evidence, not a signed CloudKit export run. A signed
physical-device development run should later confirm Core Data mirroring and
field serialization against this schema, especially transformable/asset handling.
No signed development/device sync or production sync was run.

Production step for Zubin: open CloudKit Console, select
iCloud.com.lowercaseLabs.void → Development → Schema → Deploy Schema Changes.
Review CD_CheckIn, SharedDot, FriendProfile, Invite and InviteClaim, retain the
existing legacy types, and deploy to Production. TestFlight uses Production.
This exact click remains Zubin's action; no production deployment was attempted.

Signed Mac rig and the missing share type (2026-12-14)

`app/rig-mac.sh` runs `Tests/CloudKitRigTests` inside the iOS app on this Apple-silicon
Mac, signed with the "Void Mac Dev" development profile (this Mac is a registered device),
against the Mac's iCloud account in the Development environment. Its first run created a
real invite share. Only then did the Development schema gain the system type
`cloudkit.share`; Production, deployed earlier, did not have it, which is why TestFlight
2612140941 failed every invite. Before any production deploy: run the rig, export both
schemas with cktool, and diff them.
