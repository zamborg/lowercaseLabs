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

Photo schema and verification (VOID-FIX3, 2026-12-14)

The model dump/deriver above was rerun against the actual CheckIn source. Added
optional Binary Data attributes backPhotoData/frontPhotoData (external storage)
and photoThumbnailData (small inline bytes). cloudkit/fix3-dev-vs-prod.diff is a
whitespace-normalized comparison of the saved production-before export with the
server-reexported development-imported.ckdb. Its only semantic changes are six
CD_CheckIn fields: CD_backPhotoData, CD_frontPhotoData, CD_photoThumbnailData (BYTES)
and each field's _ckAsset companion (ASSET). No public SharedDot/Invite fields or
grants changed. Development import with --validate succeeded and was re-exported.
No production schema operation was performed by Sol. Production approval/deploy
belongs to Zubin/lead, and the production snapshot is explicitly the before export.

PhotoStorageTests prove optional/external field flags, disk reopen for both images
and the thumbnail, delete, and automatic migration of a real pre-photo SQLite model
without losing the existing entry's id/text/words/sharing choice. PhotoProcessingTests
run raw injected camera samples through the same prepare/save/cache/projection path
as live capture: ImageIO orientation normalization, metadata removal on both JPEGs
and the composite PNG, disk reopen and exact shared-payload/record allowlists. Only
camera samples are substituted in that save-path test. No photo or thumbnail can
enter SharedDotPayload (id/hour/colors) or SharedDot (id/ownerId/createdAt/colors).

Both live and fixture pairs use CheckInPhotos.prepare at save. The CPU processor
creates one 96×96 transparent PNG containing the dot's back circle plus a 46%-diameter
front circle at bottom-right, translated outward by 22% of its own size. The separator
is cut out with blend .clear. The fixture PNG is 5,855 bytes on iOS 26.5 simulator.
The full canvas includes overflow; render at dotSize × PhotoThumbnailCache.canvasScale
(1.1012), top-leading in a dotSize frame. The back circle has ~87px across, covering a
28pt timeline dot at 3×. Larger tag/detail images use full data.
Full images are orientation-normalized JPEGs, capped at 2048px on the longest side.
The live multicam source selects up to 1920×1080 per camera, rotates portrait frames
when supported, and tries lower supported formats at maximum width 1280/640 if the
session's hardware/pressure cost exceeds its budget. These are video-frame photos,
not full-resolution 12MP stills. Actual live resolution cannot be reported without
supported device capture; fixture images save at 1280×1280 for each camera.

The live source has one AVCaptureMultiCamSession, separate video inputs and preview
connections, synchronized front/back output, no microphone input, and explicitly
opts out of application audio-session use/configuration. One pending shutter owns
the next synchronized pair; teardown ends the session on its own queue and cancels
pending capture. Real simultaneous capture, device orientation/exposure, resource
cost, image quality, latency/heat, and camera-to-dictation handoff are NOT verified
on an iPhone. Simulator capture uses fixtures. The signed Mac probe advertised a
MultiCam API but camera access was not granted; the actual capture test skipped
before requesting permission or starting any camera. The Mac has one physical
camera and cannot prove front/back capture. No Mac camera permission was changed.

Dot colors now derive from chosen words only (0=neutral, 1=flat, multiple=gradient
with the prototype's 0.45 dedup). DotColorMigrationTests restore an actual legacy
outbox, upsert every currently shared current payload, atomically persist the
queue plus dotColorsVersion=2, exclude private entries, and enqueue nothing on the
second launch. Photo fixture arguments isolate storage and CloudKit. The 2000-dot
seed contains 500 photo check-ins and still has 800 multi-stop gradients; the lead
runs the existing mixed-dot performance tests against the merged UI.
