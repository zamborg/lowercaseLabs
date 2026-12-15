import XCTest

/// Captures light AND dark screenshots of every screen into $TEST_RUNNER_VOID_SHOTS (VOID_SHOTS).
/// Screens: input, tag, timeline rows, timeline time-of-day, friends, detail, friend detail, settings.
final class ScreenCaptureTests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    private var shotsDirectory: URL? {
        let env = ProcessInfo.processInfo.environment
        guard let raw = env["VOID_SHOTS"] ?? env["TEST_RUNNER_VOID_SHOTS"], !raw.isEmpty else {
            return nil
        }
        let dir = URL(fileURLWithPath: raw, isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func saveShot(_ name: String) {
        let screenshot = XCUIScreen.main.screenshot()
        if let dir = shotsDirectory {
            let fileURL = dir.appendingPathComponent("\(name).png")
            try? screenshot.pngRepresentation.write(to: fileURL)
        }
        let attachment = XCTAttachment(screenshot: screenshot)
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    func testCaptureAllScreensLight() {
        captureSuite(mode: "light", appearance: .light)
    }

    func testCaptureAllScreensDark() {
        captureSuite(mode: "dark", appearance: .dark)
    }

    private func captureSuite(mode: String, appearance: XCUIDevice.Appearance) {
        XCUIDevice.shared.appearance = appearance
        Thread.sleep(forTimeInterval: 0.3)

        let app = XCUIApplication()
        app.launchArguments = ["-inMemory", "-seed", "180", "-seedFriends", "-appearance", mode]
        app.launch()
        XCTAssertTrue(app.wait(for: .runningForeground, timeout: 10))

        // 1. Input screen (calm launch, no keyboard)
        let input = app.textViews["input.text"]
        XCTAssertTrue(input.waitForExistence(timeout: 5))
        Thread.sleep(forTimeInterval: 0.4)
        saveShot("input-\(mode)")

        // Tap field, type realistic text, and go to Tag
        input.tap()
        input.typeText("Long walk by the water, finally exhaled.")
        app.buttons["input.done"].tap()

        // 2. Tag screen (with thumb moved + two distant words so multi-stop dot preview shines)
        let pad = app.otherElements["tag.pad"]
        XCTAssertTrue(pad.waitForExistence(timeout: 5))
        // Pick an energized word first, then move thumb to peaceful green region so stops blend across hues!
        pad.coordinate(withNormalizedOffset: CGVector(dx: 0.78, dy: 0.22)).tap()
        let firstClusterChip = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'tag.word.'")).element(boundBy: 0)
        if firstClusterChip.waitForExistence(timeout: 2) {
            firstClusterChip.tap()
        }
        let start = pad.coordinate(withNormalizedOffset: CGVector(dx: 0.78, dy: 0.22))
        let dest = pad.coordinate(withNormalizedOffset: CGVector(dx: 0.80, dy: 0.76))
        start.press(forDuration: 0.05, thenDragTo: dest)
        let calmChip = app.buttons["tag.word.calm"]
        if calmChip.waitForExistence(timeout: 2) {
            calmChip.tap()
        }
        Thread.sleep(forTimeInterval: 0.35)
        saveShot("tag-\(mode)")

        // Save -> Timeline (Rows view, with Today's multi-stop dot at bottom)
        app.buttons["tag.save"].tap()
        let scroll = app.scrollViews["timeline.scroll"]
        XCTAssertTrue(scroll.waitForExistence(timeout: 5))
        Thread.sleep(forTimeInterval: 0.5)

        // 3. Timeline Rows
        saveShot("timeline-rows-\(mode)")

        // 4. Own Detail sheet (tap our freshly saved dot at the bottom of Today)
        let allDots = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'dot.'"))
        XCTAssertGreaterThan(allDots.count, 0)
        allDots.element(boundBy: allDots.count - 1).tap()
        let detailEdit = app.buttons["detail.edit"]
        XCTAssertTrue(detailEdit.waitForExistence(timeout: 3))
        Thread.sleep(forTimeInterval: 0.35)
        saveShot("detail-\(mode)")
        app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.10)).tap()
        let detailGone = XCTNSPredicateExpectation(
            predicate: NSPredicate(format: "exists == false"),
            object: detailEdit
        )
        XCTAssertEqual(XCTWaiter.wait(for: [detailGone], timeout: 3), .completed)
        Thread.sleep(forTimeInterval: 0.2)

        // 5. Timeline Time-of-day view
        app.buttons["timeline.mode"].tap()
        XCTAssertTrue(app.staticTexts["6 am"].waitForExistence(timeout: 3))
        Thread.sleep(forTimeInterval: 0.35)
        saveShot("timeline-timeofday-\(mode)")

        // Switch back to Rows for Friends overview (clean friend rows + invite card)
        app.buttons["timeline.mode"].tap()
        Thread.sleep(forTimeInterval: 0.25)

        // 6. Friends timeline
        app.buttons["timeline.segment.friends"].tap()
        XCTAssertTrue(app.buttons["friends.invite"].waitForExistence(timeout: 5))
        Thread.sleep(forTimeInterval: 0.4)
        saveShot("friends-\(mode)")

        // 7. Friend Detail sheet
        let friendDots = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'dot.fixture-dot-'"))
        XCTAssertGreaterThan(friendDots.count, 0)
        friendDots.element(boundBy: friendDots.count - 1).tap()
        let friendNote = app.staticTexts["Friends share dots only. No words, text or exact times."]
        XCTAssertTrue(friendNote.waitForExistence(timeout: 3))
        Thread.sleep(forTimeInterval: 0.35)
        saveShot("friend-detail-\(mode)")
        app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.15)).tap()
        let friendGone = XCTNSPredicateExpectation(
            predicate: NSPredicate(format: "exists == false"),
            object: friendNote
        )
        XCTAssertEqual(XCTWaiter.wait(for: [friendGone], timeout: 3), .completed)
        Thread.sleep(forTimeInterval: 0.2)

        // 8. Settings sheet
        app.buttons["timeline.settings"].tap()
        XCTAssertTrue(app.textFields["settings.name"].waitForExistence(timeout: 3))
        Thread.sleep(forTimeInterval: 0.35)
        saveShot("settings-\(mode)")
        app.buttons["Done"].tap()
    }
}
