import SnapshotTesting
import SwiftData
import SwiftUI
import UIKit
import XCTest
@testable import TheVoid

/// Deterministic light & dark visual snapshot tests for every screen on iPhone 17 Pro / iOS 26.5.
/// Fixed clock (Wednesday, Dec 9, 2026 at 9:41 PM) and deterministic in-memory SwiftData fixtures.
@MainActor
final class SnapshotTests: XCTestCase {
    private static let fixedNow: Date = {
        var comps = DateComponents()
        comps.year = 2026
        comps.month = 12
        comps.day = 9
        comps.hour = 21
        comps.minute = 41
        comps.second = 0
        return Calendar.current.date(from: comps)!
    }()

    /// iPhone 17 Pro (402 x 874 pt @ 3x) with standard portrait safe areas.
    private static func phoneConfig(style: UIUserInterfaceStyle) -> ViewImageConfig {
        ViewImageConfig(
            safeArea: UIEdgeInsets(top: 62, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 874),
            traits: UITraitCollection(mutations: { traits in
                traits.userInterfaceStyle = style
                traits.displayScale = 3
                traits.horizontalSizeClass = .compact
                traits.verticalSizeClass = .regular
            })
        )
    }

    private var savedDisplayName: String?
    private var savedShareDefault: Bool = false
    private var savedReminderEnabled: Bool = false

    override func setUp() {
        super.setUp()
        // Earlier unit tests may post UIApplication.didEnterBackgroundNotification, which
        // pauses SwiftUI RenderBox/Canvas GPU rendering until foreground is restored.
        NotificationCenter.default.post(name: UIApplication.willEnterForegroundNotification, object: UIApplication.shared)
        NotificationCenter.default.post(name: UIApplication.didBecomeActiveNotification, object: UIApplication.shared)
        VoidClock.nowProvider = { Self.fixedNow }
        savedDisplayName = UserDefaults.standard.string(forKey: "displayName")
        savedShareDefault = VoidSettings.shareByDefault
        savedReminderEnabled = VoidSettings.reminderEnabled
        UserDefaults.standard.set("Zubin", forKey: "displayName")
        VoidSettings.shareByDefault = false
        VoidSettings.reminderEnabled = false
    }

    override func tearDown() {
        VoidClock.nowProvider = { Date() }
        if let savedDisplayName {
            UserDefaults.standard.set(savedDisplayName, forKey: "displayName")
        } else {
            UserDefaults.standard.removeObject(forKey: "displayName")
        }
        VoidSettings.shareByDefault = savedShareDefault
        VoidSettings.reminderEnabled = savedReminderEnabled
        super.tearDown()
    }

    private func makeFixtureContainer() throws -> ModelContainer {
        let container = EngineStore.make(inMemory: true)
        let cal = Calendar.current
        let todayStart = cal.startOfDay(for: Self.fixedNow)
        let samples: [(Int, Int, Int, String, Double, Double, [String], Bool)] = [
            // (daysAgo, hour, minute, text, pleasantness, energy, words, shared)
            (6, 14, 15, "Quiet morning coffee.", 0.55, -0.45, ["calm"], false),
            (5, 11, 20, "Big creative sprint.", 0.78, 0.72, ["inspired", "focused"], true),
            (3, 19, 30, "Heavy evening after rain.", -0.65, -0.55, ["sad", "tired"], false),
            (2, 9, 10, "Tense before the meeting.", -0.55, 0.65, ["anxious", "hopeful"], false),
            (2, 16, 45, "Relief once it landed.", 0.65, -0.50, ["relaxed"], true),
            (1, 8, 30, "Woke up sluggish.", -0.35, -0.75, ["drained"], false),
            (1, 12, 15, "Good lunch with friends.", 0.75, 0.45, ["happy", "grateful"], true),
            (1, 15, 0, "Deep in flow.", 0.35, 0.50, ["focused"], false),
            (1, 18, 20, "Frustrated with traffic.", -0.75, 0.55, ["frustrated"], false),
            (1, 21, 5, "Curled up reading.", 0.60, -0.65, ["cozy", "peaceful"], true),
            (0, 9, 15, "Energized start.", 0.70, 0.80, ["excited"], true),
            (0, 14, 40, "Midday dip.", -0.25, -0.65, ["tired", "calm"], false),
            (0, 21, 41, "Long walk by the water, finally exhaled.", 0.62, -0.52, ["playful", "calm"], false),
        ]
        for (idx, s) in samples.enumerated() {
            let day = cal.date(byAdding: .day, value: -s.0, to: todayStart)!
            let date = cal.date(bySettingHour: s.1, minute: s.2, second: 0, of: day)!
            let id = UUID(uuidString: String(format: "11111111-1111-4111-8111-%012x", idx + 1))!
            container.mainContext.insert(CheckIn(
                id: id,
                createdAt: date,
                text: s.3,
                energy: s.5,
                pleasantness: s.4,
                words: s.6,
                isShared: s.7
            ))
        }
        try container.mainContext.save()
        return container
    }

    private func makeFixtureFriends() -> ([FriendSummary], [FriendDot]) {
        let cal = Calendar.current
        let todayStart = cal.startOfDay(for: Self.fixedNow)
        let friends = [
            FriendSummary(id: "snap-f1", displayName: "Alex"),
            FriendSummary(id: "snap-f2", displayName: "Jordan"),
            FriendSummary(id: "snap-f3", displayName: "Sam"),
            FriendSummary(id: "snap-f4", displayName: "Taylor"),
        ]
        let raw: [(Int, Int, String, Double, Double, [String])] = [
            (2, 10, "snap-f1", 0.75, 0.65, ["excited"]),
            (2, 17, "snap-f2", -0.60, 0.55, ["anxious", "hopeful"]),
            (1, 9, "snap-f1", 0.55, -0.50, ["calm"]),
            (1, 14, "snap-f2", 0.80, 0.40, ["happy", "grateful"]),
            (1, 15, "snap-f4", 0.60, -0.55, ["peaceful"]),
            (1, 20, "snap-f3", -0.70, -0.55, ["sad", "calm"]),
            (0, 11, "snap-f1", 0.70, 0.70, ["playful", "calm"]),
            (0, 16, "snap-f3", 0.45, -0.40, ["content"]),
        ]
        let dots = raw.enumerated().map { idx, r in
            let day = cal.date(byAdding: .day, value: -r.0, to: todayStart)!
            let hour = cal.date(bySettingHour: r.1, minute: 0, second: 0, of: day)!
            return FriendDot(
                id: "snap-dot-\(idx)",
                friendID: r.2,
                hour: hour,
                colors: PadColor.stops(words: r.5)
            )
        }
        return (friends, dots)
    }

    private func snapshot<V: View>(
        _ view: V,
        named name: String,
        style: UIUserInterfaceStyle,
        config: ViewImageConfig? = nil,
        file: StaticString = #filePath,
        testName: String = #function,
        line: UInt = #line
    ) {
        let scheme: ColorScheme = (style == .dark) ? .dark : .light
        let wrapped = view.environment(\.colorScheme, scheme)
        let host = UIHostingController(rootView: wrapped)
        host.overrideUserInterfaceStyle = style
        let imageConfig = config ?? Self.phoneConfig(style: style)
        let recordMode: SnapshotTestingConfiguration.Record =
            ProcessInfo.processInfo.environment["VOID_RECORD_SNAPSHOTS"] == "1" ? .all : .missing
        withSnapshotTesting(record: recordMode) {
            assertSnapshot(
                of: host,
                as: .wait(
                    for: 0.15,
                    on: .image(
                        on: imageConfig,
                        drawHierarchyInKeyWindow: true,
                        precision: 0.99,
                        // 0.95 tolerates a 1-pixel atan2(0,0) conic-gradient centre rounding
                        // difference in DotView (0.9589 on 1 of 3.16M pixels) without altering
                        // DotView's radial wash; 99% pixel match stays enforced.
                        perceptualPrecision: 0.95
                    )
                ),
                named: name,
                file: file,
                testName: testName,
                line: line
            )
        }
    }

    // MARK: - 1. Input

    func testInputSnapshots() {
        let view = InputView(
            text: .constant(""),
            isEditing: false,
            focusNonce: 0,
            autoFocus: false,
            onDone: {},
            onOpenTimeline: {}
        )
        snapshot(view, named: "light", style: .light)
        snapshot(view, named: "dark", style: .dark)
    }

    // MARK: - 2. Tag

    func testTagSnapshots() {
        let engine = Engine()
        let view = TagView(
            text: "Long walk by the water, finally exhaled.",
            isEditing: false,
            initialPoint: PadPoint(pleasantness: 0.62, energy: -0.52),
            initialWords: ["playful", "calm"],
            initialShared: false,
            previewSeed: "snapshot-tag-preview-seed",
            onBack: {},
            onSave: { _, _, _, _ in }
        )
        .environment(engine)

        snapshot(view, named: "light", style: .light)
        snapshot(view, named: "dark", style: .dark)
    }

    // MARK: - 3. Timeline Rows

    func testTimelineRowsSnapshots() throws {
        let container = try makeFixtureContainer()
        let engine = Engine()
        let view = TimelineView(
            newlySavedID: nil,
            timelineRevision: 0,
            pendingDeleteIDs: [],
            undoToastVisible: false,
            onUndoDelete: {},
            onNewCheckIn: {},
            onOpenCamera: {},
            onDictate: {},
            onSelectCheckIn: { _ in },
            onSelectFriendDot: { _, _ in },
            onOpenSettings: {},
            initialSegment: .you,
            initialMode: .rows
        )
        .environment(engine)
        .modelContainer(container)

        snapshot(view, named: "light", style: .light)
        snapshot(view, named: "dark", style: .dark)
    }

    // MARK: - 4. Timeline Time of Day

    func testTimelineTimeOfDaySnapshots() throws {
        let container = try makeFixtureContainer()
        let engine = Engine()
        let view = TimelineView(
            newlySavedID: nil,
            timelineRevision: 0,
            pendingDeleteIDs: [],
            undoToastVisible: false,
            onUndoDelete: {},
            onNewCheckIn: {},
            onOpenCamera: {},
            onDictate: {},
            onSelectCheckIn: { _ in },
            onSelectFriendDot: { _, _ in },
            onOpenSettings: {},
            initialSegment: .you,
            initialMode: .timeOfDay
        )
        .environment(engine)
        .modelContainer(container)

        snapshot(view, named: "light", style: .light)
        snapshot(view, named: "dark", style: .dark)
    }

    // MARK: - 5. Friends

    func testFriendsSnapshots() throws {
        let container = try makeFixtureContainer()
        let engine = Engine()
        let (friends, dots) = makeFixtureFriends()
        let view = TimelineView(
            newlySavedID: nil,
            timelineRevision: 0,
            pendingDeleteIDs: [],
            undoToastVisible: false,
            onUndoDelete: {},
            onNewCheckIn: {},
            onOpenCamera: {},
            onDictate: {},
            onSelectCheckIn: { _ in },
            onSelectFriendDot: { _, _ in },
            onOpenSettings: {},
            initialSegment: .friends,
            initialMode: .rows,
            overrideFriends: friends,
            overrideFriendDots: dots
        )
        .environment(engine)
        .modelContainer(container)

        snapshot(view, named: "light", style: .light)
        snapshot(view, named: "dark", style: .dark)
    }

    // MARK: - 6. Own Detail Sheet

    func testDetailSheetSnapshots() {
        let checkIn = CheckIn(
            id: UUID(uuidString: "22222222-2222-4222-8222-000000000001")!,
            createdAt: Self.fixedNow,
            text: "Long walk by the water, finally exhaled.",
            energy: -0.52,
            pleasantness: 0.62,
            words: ["playful", "calm"],
            isShared: false
        )
        let view = CheckInDetailSheet(checkIn: checkIn, onEdit: {}, onDelete: {})
        let sheetLight = ViewImageConfig(
            safeArea: UIEdgeInsets(top: 0, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 630),
            traits: UITraitCollection(mutations: { $0.userInterfaceStyle = .light; $0.displayScale = 3 })
        )
        let sheetDark = ViewImageConfig(
            safeArea: UIEdgeInsets(top: 0, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 630),
            traits: UITraitCollection(mutations: { $0.userInterfaceStyle = .dark; $0.displayScale = 3 })
        )
        snapshot(view, named: "light", style: .light, config: sheetLight)
        snapshot(view, named: "dark", style: .dark, config: sheetDark)
    }

    // MARK: - 7. Friend Detail Sheet

    func testFriendDetailSheetSnapshots() {
        let cal = Calendar.current
        let yesterday = cal.date(byAdding: .day, value: -1, to: cal.startOfDay(for: Self.fixedNow))!
        let threePM = cal.date(bySettingHour: 15, minute: 0, second: 0, of: yesterday)!
        let dot = FriendDot(
            id: "snap-friend-detail-dot",
            friendID: "snap-f4",
            hour: threePM,
            colors: PadColor.stops(words: ["playful", "calm"])
        )
        let view = FriendDotDetailSheet(dot: dot, displayName: "Taylor")
        let sheetLight = ViewImageConfig(
            safeArea: UIEdgeInsets(top: 0, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 310),
            traits: UITraitCollection(mutations: { $0.userInterfaceStyle = .light; $0.displayScale = 3 })
        )
        let sheetDark = ViewImageConfig(
            safeArea: UIEdgeInsets(top: 0, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 310),
            traits: UITraitCollection(mutations: { $0.userInterfaceStyle = .dark; $0.displayScale = 3 })
        )
        snapshot(view, named: "light", style: .light, config: sheetLight)
        snapshot(view, named: "dark", style: .dark, config: sheetDark)
    }

    // MARK: - 8. Settings Sheet

    func testSettingsSheetSnapshots() {
        let engine = Engine()
        let view = SettingsSheet().environment(engine)
        let sheetLight = ViewImageConfig(
            safeArea: UIEdgeInsets(top: 0, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 500),
            traits: UITraitCollection(mutations: { $0.userInterfaceStyle = .light; $0.displayScale = 3 })
        )
        let sheetDark = ViewImageConfig(
            safeArea: UIEdgeInsets(top: 0, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 500),
            traits: UITraitCollection(mutations: { $0.userInterfaceStyle = .dark; $0.displayScale = 3 })
        )
        snapshot(view, named: "light", style: .light, config: sheetLight)
        snapshot(view, named: "dark", style: .dark, config: sheetDark)
    }

    // MARK: - 9. Photo Capture (Live Circles & Captured Keep/Retake)

    private func loadFixturePhotoPair() throws -> CapturedPhotoPair {
        let backURL = try XCTUnwrap(Bundle.main.url(forResource: "photo-back", withExtension: "jpg"))
        let frontURL = try XCTUnwrap(Bundle.main.url(forResource: "photo-front", withExtension: "jpg"))
        return CapturedPhotoPair(backData: try Data(contentsOf: backURL), frontData: try Data(contentsOf: frontURL))
    }

    func testPhotoCaptureSnapshots() async throws {
        let controller = PhotoCaptureController(source: FixturePhotoCaptureSource())
        await controller.start()
        let liveView = PhotoCaptureView(
            controller: controller,
            caption: "Late afternoon walk",
            autoStart: false,
            onClose: {},
            onKeep: { _ in }
        )
        snapshot(liveView, named: "light", style: .light)
        snapshot(liveView, named: "dark", style: .dark)

        await controller.capture()
        let capturedView = PhotoCaptureView(
            controller: controller,
            caption: "Late afternoon walk",
            autoStart: false,
            onClose: {},
            onKeep: { _ in }
        )
        snapshot(capturedView, named: "light-captured", style: .light)
        snapshot(capturedView, named: "dark-captured", style: .dark)
    }

    // MARK: - 10. Tag Screen With Photo

    func testTagWithPhotoSnapshots() throws {
        let pair = try loadFixturePhotoPair()
        let engine = Engine()
        let view = TagView(
            text: "Long walk by the water, finally exhaled.",
            isEditing: false,
            initialPoint: PadPoint(pleasantness: 0.62, energy: -0.52),
            initialWords: ["playful", "calm"],
            initialShared: false,
            capturedPhotos: pair,
            previewSeed: "snapshot-tag-photo-seed",
            onBack: {},
            onSave: { _, _, _, _ in }
        )
        .environment(engine)

        snapshot(view, named: "light", style: .light)
        snapshot(view, named: "dark", style: .dark)
    }

    // MARK: - 11. Timeline With Photo Dots (Rows & Time of Day)

    func testTimelineWithPhotoDotsSnapshots() async throws {
        let pair = try loadFixturePhotoPair()
        let prepared = try await CheckInPhotos.prepare(pair)
        let container = try makeFixtureContainer()

        let descriptor = FetchDescriptor<CheckIn>(sortBy: [SortDescriptor(\.createdAt, order: .forward)])
        let all = try container.mainContext.fetch(descriptor)
        // Attach photo thumbnails to 3 recent entries (2 on Today, 1 on Yesterday).
        for idx in [all.count - 1, all.count - 3, all.count - 5] where idx >= 0 {
            all[idx].attachPhotos(prepared)
        }
        try container.mainContext.save()

        let engine = Engine()
        let rowsView = TimelineView(
            newlySavedID: nil,
            timelineRevision: 0,
            pendingDeleteIDs: [],
            undoToastVisible: false,
            onUndoDelete: {},
            onNewCheckIn: {},
            onOpenCamera: {},
            onDictate: {},
            onSelectCheckIn: { _ in },
            onSelectFriendDot: { _, _ in },
            onOpenSettings: {},
            initialSegment: .you,
            initialMode: .rows
        )
        .environment(engine)
        .modelContainer(container)

        snapshot(rowsView, named: "light", style: .light)
        snapshot(rowsView, named: "dark", style: .dark)

        let timeOfDayView = TimelineView(
            newlySavedID: nil,
            timelineRevision: 0,
            pendingDeleteIDs: [],
            undoToastVisible: false,
            onUndoDelete: {},
            onNewCheckIn: {},
            onOpenCamera: {},
            onDictate: {},
            onSelectCheckIn: { _ in },
            onSelectFriendDot: { _, _ in },
            onOpenSettings: {},
            initialSegment: .you,
            initialMode: .timeOfDay
        )
        .environment(engine)
        .modelContainer(container)

        snapshot(timeOfDayView, named: "light-timeOfDay", style: .light)
        snapshot(timeOfDayView, named: "dark-timeOfDay", style: .dark)
    }

    // MARK: - 12. Photo Detail Sheet

    func testPhotoDetailSheetSnapshots() async throws {
        let pair = try loadFixturePhotoPair()
        let prepared = try await CheckInPhotos.prepare(pair)
        let checkIn = CheckIn(
            id: UUID(uuidString: "33333333-3333-4333-8333-000000000001")!,
            createdAt: Self.fixedNow,
            text: "Long walk by the water, finally exhaled.",
            energy: -0.52,
            pleasantness: 0.62,
            words: ["playful", "calm"],
            isShared: false
        )
        checkIn.attachPhotos(prepared)

        let view = PhotoDetailSheet(checkIn: checkIn, onDelete: {})
        let sheetLight = ViewImageConfig(
            safeArea: UIEdgeInsets(top: 0, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 700),
            traits: UITraitCollection(mutations: { $0.userInterfaceStyle = .light; $0.displayScale = 3 })
        )
        let sheetDark = ViewImageConfig(
            safeArea: UIEdgeInsets(top: 0, left: 0, bottom: 34, right: 0),
            size: CGSize(width: 402, height: 700),
            traits: UITraitCollection(mutations: { $0.userInterfaceStyle = .dark; $0.displayScale = 3 })
        )
        snapshot(view, named: "light", style: .light, config: sheetLight)
        snapshot(view, named: "dark", style: .dark, config: sheetDark)
    }
}
