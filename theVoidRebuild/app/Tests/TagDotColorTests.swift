import SwiftData
import SwiftUI
import UIKit
import XCTest
@testable import TheVoid

/// Verifies VOID-FIX3 §1: the dot's colour stops come ONLY from the user's chosen
/// feeling words, never from the pad thumb/scrub position — across TagView preview,
/// CheckInDetailSheet, and TimelineView.
@MainActor
final class TagDotColorTests: XCTestCase {

    override func setUp() {
        super.setUp()
        MainActor.assumeIsolated {
            // Ensure RenderBox/Canvas GPU rendering is active after any background lifecycle tests.
            NotificationCenter.default.post(name: UIApplication.willEnterForegroundNotification, object: UIApplication.shared)
            NotificationCenter.default.post(name: UIApplication.didBecomeActiveNotification, object: UIApplication.shared)
        }
    }

    private func renderImage<V: View>(of view: V, size: CGSize = CGSize(width: 402, height: 874)) throws -> UIImage {
        let host = UIHostingController(rootView: view.environment(\.colorScheme, .dark))
        host.overrideUserInterfaceStyle = .dark
        let scene = try XCTUnwrap(UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first)
        let window = UIWindow(windowScene: scene)
        window.frame = CGRect(origin: .zero, size: size)
        window.windowLevel = .alert + 1
        window.rootViewController = host
        window.makeKeyAndVisible()
        host.view.frame = CGRect(origin: .zero, size: size)
        host.view.setNeedsLayout()
        host.view.layoutIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.15))

        let renderer = UIGraphicsImageRenderer(size: size)
        let image = renderer.image { _ in
            host.view.drawHierarchy(in: CGRect(origin: .zero, size: size), afterScreenUpdates: true)
        }

        window.isHidden = true
        window.rootViewController = nil
        return image
    }

    /// Computes mean (r, g, b) in 0...1 over a normalized rect of the rendered image.
    private func meanRGB(in image: UIImage, normalizedRect rect: CGRect) throws -> (r: Double, g: Double, b: Double) {
        let cg = try XCTUnwrap(image.cgImage)
        let crop = CGRect(
            x: (rect.minX * CGFloat(cg.width)).rounded(),
            y: (rect.minY * CGFloat(cg.height)).rounded(),
            width: max(1, (rect.width * CGFloat(cg.width)).rounded()),
            height: max(1, (rect.height * CGFloat(cg.height)).rounded())
        )
        let sub = try XCTUnwrap(cg.cropping(to: crop))
        let w = sub.width
        let h = sub.height
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        let ctx = try XCTUnwrap(CGContext(
            data: &bytes,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        ctx.draw(sub, in: CGRect(x: 0, y: 0, width: w, height: h))

        var rSum = 0.0, gSum = 0.0, bSum = 0.0
        let count = Double(w * h)
        for i in stride(from: 0, to: bytes.count, by: 4) {
            rSum += Double(bytes[i]) / 255.0
            gSum += Double(bytes[i + 1]) / 255.0
            bSum += Double(bytes[i + 2]) / 255.0
        }
        return (rSum / count, gSum / count, bSum / count)
    }

    private func colorDistance(_ a: (r: Double, g: Double, b: Double), _ b: (r: Double, g: Double, b: Double)) -> Double {
        hypot(a.r - b.r, hypot(a.g - b.g, a.b - b.b))
    }

    func testTagPreviewDotDoesNotChangeWhenThumbMoves() throws {
        let engine = Engine()
        // Crop right inside the 64pt preview dot near top-centre of TagView (402x874).
        let previewDotRect = CGRect(x: 0.46, y: 0.145, width: 0.08, height: 0.04)

        let redThumbImg = try renderImage(of:
            TagView(
                text: "",
                isEditing: false,
                initialPoint: PadPoint(pleasantness: -0.9, energy: 0.9),
                initialWords: ["calm"],
                initialShared: false,
                previewSeed: "fixed-seed",
                onBack: {},
                onSave: { _, _, _, _ in }
            )
            .environment(engine)
        )

        let greenThumbImg = try renderImage(of:
            TagView(
                text: "",
                isEditing: false,
                initialPoint: PadPoint(pleasantness: 0.85, energy: -0.8),
                initialWords: ["calm"],
                initialShared: false,
                previewSeed: "fixed-seed",
                onBack: {},
                onSave: { _, _, _, _ in }
            )
            .environment(engine)
        )

        // Control: changing the chosen word MUST change the preview dot colour (proves we sampled the dot).
        let angryWordImg = try renderImage(of:
            TagView(
                text: "",
                isEditing: false,
                initialPoint: PadPoint(pleasantness: 0.85, energy: -0.8),
                initialWords: ["enraged"],
                initialShared: false,
                previewSeed: "fixed-seed",
                onBack: {},
                onSave: { _, _, _, _ in }
            )
            .environment(engine)
        )

        let rgbRedThumb = try meanRGB(in: redThumbImg, normalizedRect: previewDotRect)
        let rgbGreenThumb = try meanRGB(in: greenThumbImg, normalizedRect: previewDotRect)
        let rgbAngryWord = try meanRGB(in: angryWordImg, normalizedRect: previewDotRect)

        XCTAssertGreaterThan(
            colorDistance(rgbGreenThumb, rgbAngryWord),
            0.12,
            "Sanity check: changing selected words must change the TagView preview dot (got \(rgbGreenThumb) vs \(rgbAngryWord))"
        )
        XCTAssertLessThan(
            colorDistance(rgbRedThumb, rgbGreenThumb),
            0.02,
            "TagView preview dot colour must come from selected words only, never thumb position (red-thumb=\(rgbRedThumb) vs green-thumb=\(rgbGreenThumb))"
        )
    }

    func testDetailSheetAndTimelineDotsUseWordsOnlyNotThumbPosition() throws {
        let fixedID = UUID(uuidString: "11111111-1111-4111-8111-111111111111")!
        let checkInRedThumb = CheckIn(
            id: fixedID,
            createdAt: Date(timeIntervalSince1970: 1_797_000_000),
            text: "Same words",
            energy: 0.9,
            pleasantness: -0.9,
            words: ["calm"],
            isShared: false
        )
        let checkInGreenThumb = CheckIn(
            id: fixedID,
            createdAt: Date(timeIntervalSince1970: 1_797_000_000),
            text: "Same words",
            energy: -0.8,
            pleasantness: 0.85,
            words: ["calm"],
            isShared: false
        )
        let checkInAngryWord = CheckIn(
            id: fixedID,
            createdAt: Date(timeIntervalSince1970: 1_797_000_000),
            text: "Different word",
            energy: -0.8,
            pleasantness: 0.85,
            words: ["enraged"],
            isShared: false
        )

        // Detail sheet 84pt dot at top-centre of 402x630 hosted window (62pt safe area + 27pt grabber + 8pt top padding => y ≈ 97..181pt)
        let sheetSize = CGSize(width: 402, height: 630)
        let detailDotRect = CGRect(x: 0.45, y: 0.20, width: 0.10, height: 0.05)
        let detailRed = try meanRGB(
            in: try renderImage(of: CheckInDetailSheet(checkIn: checkInRedThumb, onEdit: {}, onDelete: {}), size: sheetSize),
            normalizedRect: detailDotRect
        )
        let detailGreen = try meanRGB(
            in: try renderImage(of: CheckInDetailSheet(checkIn: checkInGreenThumb, onEdit: {}, onDelete: {}), size: sheetSize),
            normalizedRect: detailDotRect
        )
        let detailAngry = try meanRGB(
            in: try renderImage(of: CheckInDetailSheet(checkIn: checkInAngryWord, onEdit: {}, onDelete: {}), size: sheetSize),
            normalizedRect: detailDotRect
        )

        XCTAssertGreaterThan(
            colorDistance(detailGreen, detailAngry),
            0.12,
            "Sanity check: Detail sheet dot must reflect word colour (\(detailGreen) vs \(detailAngry))"
        )
        XCTAssertLessThan(
            colorDistance(detailRed, detailGreen),
            0.02,
            "Detail sheet dot colour must ignore thumb position when words are identical (\(detailRed) vs \(detailGreen))"
        )

        // TimelineView: compare rendered dot pixels for identical words at opposite thumb positions.
        func renderSingleTimelineDot(_ checkIn: CheckIn) throws -> (r: Double, g: Double, b: Double) {
            let schema = Schema([CheckIn.self])
            let container = try ModelContainer(for: schema, configurations: [ModelConfiguration(isStoredInMemoryOnly: true)])
            container.mainContext.insert(checkIn)
            try container.mainContext.save()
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
                onOpenSettings: {}
            )
            .modelContainer(container)
            .environment(engine)
            let img = try renderImage(of: view)
            // Single Today dot in short Rows layout sits at leading inset ~20..48pt, above the bottom FAB (~695..723pt).
            return try meanRGB(in: img, normalizedRect: CGRect(x: 0.065, y: 0.798, width: 0.04, height: 0.02))
        }

        let tlRed = try renderSingleTimelineDot(checkInRedThumb)
        let tlGreen = try renderSingleTimelineDot(checkInGreenThumb)
        let tlAngry = try renderSingleTimelineDot(checkInAngryWord)

        XCTAssertGreaterThan(
            colorDistance(tlGreen, tlAngry),
            0.12,
            "Sanity check: Timeline dot crop must sample the dot itself (\(tlGreen) vs \(tlAngry))"
        )
        XCTAssertLessThan(
            colorDistance(tlRed, tlGreen),
            0.02,
            "Timeline dot colour must ignore thumb position when words are identical (\(tlRed) vs \(tlGreen))"
        )
    }
}
