import XCTest

final class FlowTests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    private func launch(args: [String]) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = args
        app.launch()
        XCTAssertTrue(app.wait(for: .runningForeground, timeout: 10))
        return app
    }

    /// Calm launch (VOID-FIX3): launch and the timeline's + fresh check-in open unfocused with
    /// no keyboard and with mic, camera, and Done hittable; tapping the text field focuses it.
    func testCalmLaunchAndFreshCheckInStayUnfocusedUntilFieldTapped() {
        let app = launch(args: ["-inMemory", "-seed", "6"])

        let input = app.textViews["input.text"]
        XCTAssertTrue(input.waitForExistence(timeout: 5))
        Thread.sleep(forTimeInterval: 0.5)

        let unfocused = NSPredicate(format: "hasKeyboardFocus == false")
        let focused = NSPredicate(format: "hasKeyboardFocus == true")

        XCTAssertFalse(app.keyboards.firstMatch.exists, "Calm launch must not open the keyboard")
        XCTAssertTrue(unfocused.evaluate(with: input), "Calm launch must not focus input.text")
        XCTAssertTrue(app.buttons["input.mic"].isHittable, "Mic button must be hittable on calm launch")
        XCTAssertTrue(app.buttons["input.camera"].isHittable, "Camera button must be hittable on calm launch")
        XCTAssertTrue(app.buttons["input.done"].isHittable, "Done button must be hittable on calm launch")

        // Go to timeline, then tap + for a fresh check-in: must also stay unfocused with no keyboard.
        app.buttons["input.toTimeline"].tap()
        XCTAssertTrue(app.scrollViews["timeline.scroll"].waitForExistence(timeout: 5))
        app.buttons["timeline.new"].tap()

        XCTAssertTrue(input.waitForExistence(timeout: 5))
        Thread.sleep(forTimeInterval: 0.5)
        XCTAssertFalse(app.keyboards.firstMatch.exists, "Timeline + must not open the keyboard")
        XCTAssertTrue(unfocused.evaluate(with: input), "Timeline + must not focus input.text")
        XCTAssertTrue(app.buttons["input.mic"].isHittable)
        XCTAssertTrue(app.buttons["input.camera"].isHittable)
        XCTAssertTrue(app.buttons["input.done"].isHittable)

        // Tapping the text area focuses it, opens the keyboard, and lets the user type.
        input.tap()
        let focusExp = XCTNSPredicateExpectation(predicate: focused, object: input)
        XCTAssertEqual(XCTWaiter.wait(for: [focusExp], timeout: 3), .completed, "Tapping input.text must focus it")
        XCTAssertTrue(app.keyboards.firstMatch.waitForExistence(timeout: 3), "Tapping input.text must open the keyboard")
        input.typeText("Calm note")
        XCTAssertEqual(input.value as? String, "Calm note")
    }

    func testTimelineCameraShortcutAndZoomPresets() {
        let app = launch(args: ["-inMemory", "-seed", "3", "-openTimeline", "-photoFixtures", "-appearance", "light"])
        let camera = app.buttons["timeline.camera"]
        XCTAssertTrue(camera.waitForExistence(timeout: 5))
        XCTAssertTrue(camera.isHittable)
        XCTAssertTrue(app.buttons["timeline.new"].isHittable)
        XCTAssertTrue(app.buttons["timeline.mic"].isHittable)
        attachScreenshot("timeline-shortcuts")

        camera.tap()
        let close = app.buttons["camera.close"]
        XCTAssertTrue(close.waitForExistence(timeout: 5))
        XCTAssertFalse(app.textViews["input.text"].exists)
        XCTAssertFalse(app.staticTexts["camera.caption"].exists)
        let wide = app.buttons["camera.zoom.1×"]
        let ultraWide = app.buttons["camera.zoom.0.5×"]
        let zoomed = app.buttons["camera.zoom.2×"]
        XCTAssertTrue(wide.waitForExistence(timeout: 5))
        XCTAssertTrue(wide.isSelected)
        XCTAssertTrue(ultraWide.isHittable)
        XCTAssertTrue(zoomed.isHittable)
        zoomed.tap()
        XCTAssertTrue(zoomed.isSelected)
        XCTAssertFalse(wide.isSelected)
        attachScreenshot("camera-zoom")

        close.tap()
        XCTAssertTrue(camera.waitForExistence(timeout: 5))
        XCTAssertFalse(app.textViews["input.text"].exists)
        camera.tap()
        let shutter = app.buttons["camera.shutter"]
        XCTAssertTrue(shutter.waitForExistence(timeout: 5))
        XCTAssertTrue(app.buttons["camera.zoom.1×"].waitForExistence(timeout: 5))
        shutter.tap()
        let retake = app.buttons["camera.retake"]
        XCTAssertTrue(retake.waitForExistence(timeout: 5))
        XCTAssertFalse(wide.exists)
        retake.tap()
        XCTAssertTrue(wide.waitForExistence(timeout: 5))
        shutter.tap()
        let keep = app.buttons["camera.keep"]
        XCTAssertTrue(keep.waitForExistence(timeout: 5))
        keep.tap()
        let composer = app.textViews["input.text"]
        XCTAssertTrue(composer.waitForExistence(timeout: 5))
        XCTAssertTrue(app.otherElements["input.photoPreview"].exists)
        app.buttons["input.camera"].tap()
        XCTAssertTrue(close.waitForExistence(timeout: 5))
        close.tap()
        XCTAssertTrue(composer.waitForExistence(timeout: 5))
        composer.tap()
        composer.typeText("Caption from the timeline")
        app.buttons["input.done"].tap()
        XCTAssertTrue(app.otherElements["tag.pad"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.otherElements["tag.photoPreview"].waitForExistence(timeout: 3))
        app.buttons["tag.back"].tap()
        XCTAssertTrue(composer.waitForExistence(timeout: 5))
        XCTAssertTrue(app.otherElements["input.photoPreview"].exists)
    }

    func testTimelineMicShortcutImmediatelyStartsDictation() {
        let app = launch(args: ["-inMemory", "-openTimeline"])
        let shortcut = app.buttons["timeline.mic"]
        XCTAssertTrue(shortcut.waitForExistence(timeout: 5))
        shortcut.tap()

        let stop = app.buttons.matching(NSPredicate(format: "identifier == 'input.mic' AND label == 'Stop dictation'")).firstMatch
        let hint = app.staticTexts["input.dictationHint"]
        let microphonePrompt = XCUIApplication(bundleIdentifier: "com.apple.springboard").alerts
            .matching(NSPredicate(format: "label CONTAINS[c] 'microphone' OR label CONTAINS[c] 'speech'")).firstMatch
        let started = XCTNSPredicateExpectation(predicate: NSPredicate { _, _ in
            stop.exists || hint.exists || microphonePrompt.exists
        }, object: nil)
        XCTAssertEqual(XCTWaiter.wait(for: [started], timeout: 10), .completed)
        if microphonePrompt.exists {
            let deny = microphonePrompt.buttons.matching(NSPredicate(format: "label BEGINSWITH[c] 'Don'")).firstMatch
            if deny.exists { deny.tap() }
        }
        XCTAssertTrue(app.textViews["input.text"].waitForExistence(timeout: 5))
        XCTAssertFalse(shortcut.exists)
    }

    private func attachScreenshot(_ name: String) {
        let screenshot = XCUIScreen.main.screenshot()
        let env = ProcessInfo.processInfo.environment
        if let path = env["VOID_SHOTS"] ?? env["TEST_RUNNER_VOID_SHOTS"], !path.isEmpty {
            let directory = URL(fileURLWithPath: path, isDirectory: true)
            do {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                try screenshot.pngRepresentation.write(to: directory.appendingPathComponent("\(name).png"))
            } catch {
                XCTFail("Could not save \(name): \(error)")
            }
        }
        let shot = XCTAttachment(screenshot: screenshot)
        shot.name = name
        shot.lifetime = .keepAlways
        add(shot)
    }

    /// TestFlight 2612140941 crashed on tapping the mic. Tap it, allow access, let it
    /// listen, and the app must still be in the foreground with the field intact.
    func testDictationTapNeverCrashes() {
        let app = launch(args: ["-inMemory"])
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let textView = app.textViews["input.text"]
        XCTAssertTrue(textView.waitForExistence(timeout: 5))
        textView.tap()
        textView.typeText("Before dictation")
        app.buttons["input.mic"].tap()
        for _ in 0..<2 {   // microphone, then speech recognition, if the system asks
            let allow = springboard.buttons.matching(NSPredicate(format: "label IN {'Allow', 'OK'}")).firstMatch
            if allow.waitForExistence(timeout: 3) { allow.tap() }
        }
        sleep(3)
        XCTAssertEqual(app.state, .runningForeground, "dictation must never take the app down")
        let mic = app.buttons["input.mic"]
        if mic.exists, mic.isHittable { mic.tap() }
        XCTAssertEqual(app.state, .runningForeground)
        XCTAssertTrue((textView.value as? String ?? "").contains("Before dictation"))
        let shot = XCTAttachment(screenshot: app.screenshot()); shot.name = "dictation-after-tap"; shot.lifetime = .keepAlways; add(shot)
    }

    /// Hand check-in: launch straight into focused input -> type -> Done ->
    /// one drag on pad + Save -> dot appears in timeline.
    func testHandCheckInFlow() {
        let app = launch(args: ["-inMemory"])

        let textView = app.textViews["input.text"]
        XCTAssertTrue(textView.waitForExistence(timeout: 5))
        // Calm launch: tap the field to open the keyboard and type.
        textView.tap()
        textView.typeText("Quiet afternoon walk")

        let doneButton = app.buttons["input.done"]
        XCTAssertTrue(doneButton.exists)
        doneButton.tap()

        let pad = app.otherElements["tag.pad"]
        XCTAssertTrue(pad.waitForExistence(timeout: 5))
        XCTAssertTrue(app.otherElements["tag.thumb"].exists)

        // Share default must be private (off).
        let shareSwitch = app.switches["tag.share"]
        XCTAssertTrue(shareSwitch.exists)
        XCTAssertEqual(shareSwitch.value as? String, "0")

        // One drag on the pad to low-energy pleasant (green/calm).
        let center = pad.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
        let calmSpot = pad.coordinate(withNormalizedOffset: CGVector(dx: 0.80, dy: 0.74))
        center.press(forDuration: 0.05, thenDragTo: calmSpot)

        // Optionally tap a nearby feeling chip.
        let wordButtons = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'tag.word.'"))
        XCTAssertGreaterThanOrEqual(wordButtons.count, 5)
        wordButtons.element(boundBy: 0).tap()

        // One tap Save -> lands on timeline with the new dot.
        app.buttons["tag.save"].tap()

        XCTAssertTrue(app.scrollViews["timeline.scroll"].waitForExistence(timeout: 5))
        let dots = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'dot.'"))
        XCTAssertGreaterThanOrEqual(dots.count, 1)
    }

    /// Binding requirement from Zubin (updated in VOID-FIX3):
    /// Timeline -> one tap (timeline.new) -> fresh, empty, unfocused input (never stale/edit draft, no keyboard until tapped).
    func testTimelineNewOpensEmptyUnfocusedInput() {
        let app = launch(args: ["-inMemory", "-seed", "12", "-openTimeline"])
        XCTAssertTrue(app.scrollViews["timeline.scroll"].waitForExistence(timeout: 5))

        // First open an existing text dot into Edit mode and cancel back to timeline
        // to prove timeline.new never resurrects a stale edit draft.
        let dots = app.buttons.matching(
            NSPredicate(format: "identifier BEGINSWITH 'dot.' AND label == 'Check-in dot'")
        )
        XCTAssertTrue(dots.firstMatch.waitForExistence(timeout: 5))
        dots.element(boundBy: dots.count - 1).tap()

        let editButton = app.buttons["detail.edit"]
        XCTAssertTrue(editButton.waitForExistence(timeout: 5))
        editButton.tap()

        let editInput = app.textViews["input.text"]
        XCTAssertTrue(editInput.waitForExistence(timeout: 5))
        app.buttons["input.toTimeline"].tap()

        // Now from the timeline, ONE tap on timeline.new must open a blank, unfocused input.
        let newButton = app.buttons["timeline.new"]
        XCTAssertTrue(newButton.waitForExistence(timeout: 5))
        newButton.tap()

        let freshInput = app.textViews["input.text"]
        XCTAssertTrue(freshInput.waitForExistence(timeout: 5))
        let existingValue = (freshInput.value as? String) ?? ""
        XCTAssertTrue(existingValue.isEmpty, "Expected fresh empty input, got: '\(existingValue)'")
        XCTAssertFalse(app.keyboards.firstMatch.exists, "Fresh check-in from + must not open keyboard automatically")

        // Tap the field to focus and type.
        freshInput.tap()
        freshInput.typeText("Fresh thought")
        XCTAssertEqual(freshInput.value as? String, "Fresh thought")
    }

    /// Edit flow: tap dot -> Edit -> change text -> Done -> move tag -> Save -> persists.
    func testEditCheckInFlow() {
        let app = launch(args: ["-inMemory"])

        let input = app.textViews["input.text"]
        XCTAssertTrue(input.waitForExistence(timeout: 5))
        input.tap()
        input.typeText("Original note")
        app.buttons["input.done"].tap()
        XCTAssertTrue(app.otherElements["tag.pad"].waitForExistence(timeout: 5))
        app.buttons["tag.save"].tap()

        let dots = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'dot.'"))
        XCTAssertTrue(dots.firstMatch.waitForExistence(timeout: 5))
        dots.firstMatch.tap()

        XCTAssertTrue(app.staticTexts["Original note"].waitForExistence(timeout: 3))
        app.buttons["detail.edit"].tap()

        let editInput = app.textViews["input.text"]
        XCTAssertTrue(editInput.waitForExistence(timeout: 5))
        editInput.typeText(" revised")
        app.buttons["input.done"].tap()

        let pad = app.otherElements["tag.pad"]
        XCTAssertTrue(pad.waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Move it if it changed."].exists)
        pad.coordinate(withNormalizedOffset: CGVector(dx: 0.78, dy: 0.22)).tap()
        app.buttons["tag.save"].tap()

        XCTAssertTrue(dots.firstMatch.waitForExistence(timeout: 5))
        dots.firstMatch.tap()
        XCTAssertTrue(app.staticTexts["Original note revised"].waitForExistence(timeout: 5))
    }

    /// Delete with 4-second undo window: undo restores dot; letting window lapse commits deletion.
    func testDeleteWithUndoAndCommitFlow() {
        let app = launch(args: ["-inMemory"])

        let input = app.textViews["input.text"]
        XCTAssertTrue(input.waitForExistence(timeout: 5))
        input.tap()
        input.typeText("Ephemeral thought")
        app.buttons["input.done"].tap()
        XCTAssertTrue(app.otherElements["tag.pad"].waitForExistence(timeout: 5))
        app.buttons["tag.save"].tap()

        let dots = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'dot.'"))
        XCTAssertTrue(dots.firstMatch.waitForExistence(timeout: 5))
        XCTAssertEqual(dots.count, 1)

        // Delete -> Undo -> dot comes back immediately.
        dots.firstMatch.tap()
        XCTAssertTrue(app.buttons["detail.delete"].waitForExistence(timeout: 3))
        app.buttons["detail.delete"].tap()

        let undoButton = app.buttons["timeline.undoDelete"]
        XCTAssertTrue(undoButton.waitForExistence(timeout: 3))
        XCTAssertEqual(dots.count, 0)
        undoButton.tap()
        XCTAssertTrue(dots.firstMatch.waitForExistence(timeout: 3))
        XCTAssertEqual(dots.count, 1)

        // Delete again without undo -> after 4s window toast clears and dot stays gone.
        dots.firstMatch.tap()
        XCTAssertTrue(app.buttons["detail.delete"].waitForExistence(timeout: 3))
        app.buttons["detail.delete"].tap()
        XCTAssertTrue(undoButton.waitForExistence(timeout: 3))

        let disappeared = XCTNSPredicateExpectation(
            predicate: NSPredicate(format: "exists == false"),
            object: undoButton
        )
        XCTAssertEqual(XCTWaiter.wait(for: [disappeared], timeout: 7), .completed)
        XCTAssertEqual(dots.count, 0)
    }

    /// No-ML path: `-noClassifier` starts thumb at centre immediately and never blocks manual tagging.
    func testNoClassifierPath() {
        let app = launch(args: ["-inMemory", "-noClassifier"])

        let input = app.textViews["input.text"]
        XCTAssertTrue(input.waitForExistence(timeout: 5))
        input.tap()
        input.typeText("Overwhelmed and jittery before the demo")
        app.buttons["input.done"].tap()

        let pad = app.otherElements["tag.pad"]
        XCTAssertTrue(pad.waitForExistence(timeout: 3))
        let thumb = app.otherElements["tag.thumb"]
        XCTAssertTrue(thumb.exists)
        XCTAssertEqual(thumb.value as? String, "0.00, 0.00")
        XCTAssertTrue(app.staticTexts["Drag to where you are right now."].exists)

        // Manual drag + save works cleanly without ML.
        pad.coordinate(withNormalizedOffset: CGVector(dx: 0.2, dy: 0.2)).tap()
        app.buttons["tag.save"].tap()
        XCTAssertTrue(app.scrollViews["timeline.scroll"].waitForExistence(timeout: 5))
    }

    /// Mode toggle (Rows <-> Time of day), Friends segment + privacy-only friend detail, and Settings.
    func testModeToggleFriendsAndSettings() {
        let app = launch(args: ["-inMemory", "-seed", "40", "-seedFriends", "-openTimeline"])
        XCTAssertTrue(app.scrollViews["timeline.scroll"].waitForExistence(timeout: 5))

        // Toggle Rows -> Time of day -> Rows
        let modeButton = app.buttons["timeline.mode"]
        XCTAssertTrue(modeButton.exists)
        XCTAssertEqual(modeButton.value as? String, "rows")
        modeButton.tap()
        XCTAssertEqual(modeButton.value as? String, "timeOfDay")
        XCTAssertTrue(app.staticTexts["6 am"].waitForExistence(timeout: 2))
        XCTAssertTrue(app.staticTexts["noon"].exists)
        XCTAssertTrue(app.staticTexts["midnight"].exists)
        modeButton.tap()
        XCTAssertEqual(modeButton.value as? String, "rows")

        // Friends segment -> friend dot detail shows dots + hour only (no edit/delete)
        app.buttons["timeline.segment.friends"].tap()
        XCTAssertTrue(app.buttons["friends.invite"].waitForExistence(timeout: 5))
        let friendDots = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'dot.fixture-dot-'"))
        XCTAssertTrue(friendDots.firstMatch.waitForExistence(timeout: 5))
        friendDots.element(boundBy: friendDots.count - 1).tap()

        let friendNote = app.staticTexts["Friends share dots only. No words, text or exact times."]
        XCTAssertTrue(friendNote.waitForExistence(timeout: 3))
        XCTAssertFalse(app.buttons["detail.edit"].exists)
        XCTAssertFalse(app.buttons["detail.delete"].exists)
        // Tap dimmed backdrop above the 310pt friend sheet to dismiss it cleanly.
        app.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.15)).tap()
        let dismissed = XCTNSPredicateExpectation(
            predicate: NSPredicate(format: "exists == false"),
            object: friendNote
        )
        XCTAssertEqual(XCTWaiter.wait(for: [dismissed], timeout: 3), .completed)

        // Settings: verify defaults, toggle share-by-default ON, check Tag screen respects it, then restore OFF
        app.buttons["timeline.settings"].tap()
        let nameField = app.textFields["settings.name"]
        XCTAssertTrue(nameField.waitForExistence(timeout: 3))
        let shareDefault = app.switches["settings.shareDefault"]
        XCTAssertTrue(shareDefault.exists)
        let reminder = app.switches["settings.reminder"]
        XCTAssertTrue(reminder.exists)
        XCTAssertEqual(reminder.value as? String, "0")

        let wasShared = (shareDefault.value as? String) == "1"
        if !wasShared {
            shareDefault.tap()
        }
        app.buttons["Done"].tap()

        // Open fresh check-in -> Done -> Tag share switch should now default ON
        app.buttons["timeline.new"].tap()
        XCTAssertTrue(app.buttons["input.done"].waitForExistence(timeout: 3))
        app.buttons["input.done"].tap()
        let tagShare = app.switches["tag.share"]
        XCTAssertTrue(tagShare.waitForExistence(timeout: 3))
        XCTAssertEqual(tagShare.value as? String, "1")

        // Clean up setting back to default private so other tests stay isolated.
        app.buttons["tag.back"].tap()
        app.buttons["input.toTimeline"].tap()
        app.buttons["timeline.settings"].tap()
        let cleanupSwitch = app.switches["settings.shareDefault"]
        XCTAssertTrue(cleanupSwitch.waitForExistence(timeout: 3))
        if (cleanupSwitch.value as? String) == "1" {
            cleanupSwitch.tap()
        }
        app.buttons["Done"].tap()
    }

    /// Regression test: denying notification permission for Daily reminder must keep the
    /// explanation message visible instead of erasing it when reverting the toggle.
    func testReminderDeniedShowsExplanation() {
        let app = launch(args: ["-inMemory", "-openTimeline"])
        XCTAssertTrue(app.buttons["timeline.settings"].waitForExistence(timeout: 5))
        app.buttons["timeline.settings"].tap()

        let reminderSwitch = app.switches["settings.reminder"]
        XCTAssertTrue(reminderSwitch.waitForExistence(timeout: 3))
        reminderSwitch.tap()

        // If the simulator hasn't denied notifications yet, deny on the system alert.
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let dontAllow = springboard.buttons["Don’t Allow"].exists
            ? springboard.buttons["Don’t Allow"]
            : springboard.buttons["Don't Allow"]
        if dontAllow.waitForExistence(timeout: 2) {
            dontAllow.tap()
        }

        let explanation = app.staticTexts["Notifications are off for void. Enable them in iOS Settings."]
        XCTAssertTrue(
            explanation.waitForExistence(timeout: 4),
            "Denied reminder note was erased instead of staying visible"
        )
        XCTAssertEqual(reminderSwitch.value as? String, "0")
    }

    /// Regression test: a short timeline (< 1 screen, e.g. a user's first few days) must keep
    /// Today's dots (in both Rows and Time of day) and the Friends invite button strictly above
    /// the bottom FAB (never hidden behind timeline.new).
    func testShortTimelineClearsFAB() {
        let app = launch(args: ["-inMemory", "-seed", "3", "-openTimeline"])
        let scroll = app.scrollViews["timeline.scroll"]
        XCTAssertTrue(scroll.waitForExistence(timeout: 5))
        let fab = app.buttons["timeline.new"]
        XCTAssertTrue(fab.waitForExistence(timeout: 3))
        for id in ["timeline.camera", "timeline.mic"] {
            let shortcut = app.buttons[id]
            XCTAssertTrue(shortcut.isHittable)
            XCTAssertGreaterThanOrEqual(shortcut.frame.minY, fab.frame.minY)
        }

        let todayDot = app.buttons["dot.00000000-0000-4000-8000-000000000001"]
        XCTAssertTrue(todayDot.waitForExistence(timeout: 5))
        XCTAssertLessThan(
            todayDot.frame.maxY,
            fab.frame.minY,
            "Short Rows timeline dot (\(todayDot.frame)) overlaps FAB band (\(fab.frame))"
        )

        // Toggle to Time of day -> Today's strip must also stay strictly above the FAB.
        app.buttons["timeline.mode"].tap()
        XCTAssertTrue(app.staticTexts["6 am"].waitForExistence(timeout: 3))
        XCTAssertTrue(todayDot.waitForExistence(timeout: 5))
        XCTAssertLessThan(
            todayDot.frame.maxY,
            fab.frame.minY,
            "Short Time-of-day timeline dot (\(todayDot.frame)) overlaps FAB band (\(fab.frame))"
        )

        // Friends with 0 friend dots -> Invite button must clear the FAB too.
        app.buttons["timeline.segment.friends"].tap()
        let invite = app.buttons["friends.invite"]
        XCTAssertTrue(invite.waitForExistence(timeout: 5))
        XCTAssertLessThan(
            invite.frame.maxY,
            fab.frame.minY,
            "Short Friends invite button (\(invite.frame)) overlaps FAB band (\(fab.frame))"
        )
    }

    /// Regression test: dragging the emotion pad thumb near any edge or corner must keep
    /// nearby on-pad feeling labels clear of the 40pt thumb circle (never clamped behind it).
    func testOnPadWordsNeverOverlapThumbNearEdges() {
        let app = launch(args: ["-inMemory", "-noClassifier"])
        let done = app.buttons["input.done"]
        XCTAssertTrue(done.waitForExistence(timeout: 5))
        done.tap()

        let pad = app.otherElements["tag.pad"]
        XCTAssertTrue(pad.waitForExistence(timeout: 5))
        let thumb = app.otherElements["tag.thumb"]
        XCTAssertTrue(thumb.waitForExistence(timeout: 3))

        // Drag into each corner cluster where vocabulary words sit close to the pad edges.
        let targets: [(String, CGVector)] = [
            ("bottom-right", CGVector(dx: 0.88, dy: 0.88)),
            ("top-right", CGVector(dx: 0.92, dy: 0.08)),
            ("top-left", CGVector(dx: 0.08, dy: 0.08)),
            ("bottom-left", CGVector(dx: 0.08, dy: 0.88)),
        ]

        for (label, target) in targets {
            pad.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
                .press(forDuration: 0.05, thenDragTo: pad.coordinate(withNormalizedOffset: target))
            let thumbFrame = thumb.frame
            XCTAssertGreaterThan(thumbFrame.width, 30, "Expected 40pt thumb at \(label)")

            let words = pad.staticTexts.allElementsBoundByIndex
            XCTAssertGreaterThan(words.count, 0, "Expected at least one on-pad word visible near \(label)")
            for word in words where word.exists && !word.frame.isEmpty {
                XCTAssertFalse(
                    word.frame.intersects(thumbFrame),
                    "On-pad word '\(word.label)' (\(word.frame)) overlaps thumb (\(thumbFrame)) near \(label)"
                )
            }
        }
    }

    /// Regression test: selecting many feeling chips across quadrants must keep the Share toggle
    /// and Save button pinned cleanly above the bottom safe area (never pushed off screen).
    func testTagManyPickedChipsKeepSaveOnScreen() {
        let app = launch(args: ["-inMemory", "-noClassifier"])
        let done = app.buttons["input.done"]
        XCTAssertTrue(done.waitForExistence(timeout: 5))
        done.tap()

        let pad = app.otherElements["tag.pad"]
        XCTAssertTrue(pad.waitForExistence(timeout: 5))

        let corners: [CGVector] = [
            CGVector(dx: 0.15, dy: 0.15),
            CGVector(dx: 0.85, dy: 0.15),
            CGVector(dx: 0.15, dy: 0.85),
        ]

        for corner in corners {
            pad.coordinate(withNormalizedOffset: corner).tap()
            let chips = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'tag.word.'"))
            var pickedHere = 0
            for idx in 0..<chips.count where pickedHere < 3 {
                let chip = chips.element(boundBy: idx)
                if chip.exists && chip.isHittable && !chip.isSelected {
                    chip.tap()
                    pickedHere += 1
                }
            }
        }
        // Move to fourth quadrant so 5 more unpicked nearest chips join the 9 picked extras (14 total).
        pad.coordinate(withNormalizedOffset: CGVector(dx: 0.85, dy: 0.85)).tap()

        let save = app.buttons["tag.save"]
        XCTAssertTrue(save.exists, "Save button missing after selecting many feeling chips")
        XCTAssertTrue(save.isHittable, "Save button pushed off screen or un-hittable (\(save.frame))")
        XCTAssertLessThanOrEqual(
            save.frame.maxY,
            app.frame.maxY - 34,
            "Save button (\(save.frame)) clipped into bottom safe area / offscreen (\(app.frame))"
        )
        save.tap()
        XCTAssertTrue(app.scrollViews["timeline.scroll"].waitForExistence(timeout: 5))
    }

    /// Regression test: tapping Share invite link on a populated Friends timeline and toggling
    /// Rows <-> Time of day must keep the invite error message strictly above the bottom FAB.
    func testFriendsInviteErrorClearsFABAcrossModes() {
        let app = launch(args: ["-inMemory", "-seed", "40", "-seedFriends", "-openTimeline"])
        XCTAssertTrue(app.scrollViews["timeline.scroll"].waitForExistence(timeout: 5))
        let fab = app.buttons["timeline.new"]
        XCTAssertTrue(fab.waitForExistence(timeout: 3))

        app.buttons["timeline.segment.friends"].tap()
        let invite = app.buttons["friends.invite"]
        XCTAssertTrue(invite.waitForExistence(timeout: 5))
        invite.tap()

        let errorText = app.staticTexts["Friends aren't available in this build."]
        XCTAssertTrue(errorText.waitForExistence(timeout: 4), "Expected FIX1 disabled-build invite error")
        XCTAssertLessThan(
            errorText.frame.maxY,
            fab.frame.minY,
            "Friends invite error (\(errorText.frame)) overlaps FAB (\(fab.frame)) in Rows mode"
        )

        app.buttons["timeline.mode"].tap()
        XCTAssertTrue(app.staticTexts["6 am"].waitForExistence(timeout: 3))
        XCTAssertTrue(errorText.waitForExistence(timeout: 3))
        XCTAssertLessThan(
            errorText.frame.maxY,
            fab.frame.minY,
            "Friends invite error (\(errorText.frame)) overlaps FAB (\(fab.frame)) in Time-of-day mode"
        )
    }

    /// Regression test: -openTimeline with 2,000 seeded dots has the newest seeded dot visible
    /// and hittable at launch in BOTH Rows and Time-of-day views (never blank), and stays on
    /// timeline.scroll for 5s without bouncing back to input.
    func testOpenTimelineWith2000SeedStaysOnTimeline() {
        let app = launch(args: ["-inMemory", "-openTimeline", "-seed", "2000", "-seedFriends"])
        let scroll = app.scrollViews["timeline.scroll"]
        XCTAssertTrue(scroll.waitForExistence(timeout: 10))
        let todayDot = app.buttons["dot.00000000-0000-4000-8000-000000000001"]
        XCTAssertTrue(todayDot.waitForExistence(timeout: 5), "Newest seeded dot missing in 2000-dot Rows view")
        XCTAssertTrue(todayDot.isHittable, "Newest seeded dot not hittable in 2000-dot Rows view")
        Thread.sleep(forTimeInterval: 5.0)
        XCTAssertTrue(scroll.exists, "Timeline bounced away during 5s idle with 2000 seeded dots")
        XCTAssertTrue(todayDot.isHittable, "Newest seeded dot scrolled out of view during 5s idle")
        XCTAssertFalse(app.textViews["input.text"].exists)

        // Toggle to Time of day -> newest seeded dot must also be visible and hittable.
        app.buttons["timeline.mode"].tap()
        XCTAssertTrue(app.staticTexts["6 am"].waitForExistence(timeout: 3))
        XCTAssertTrue(todayDot.waitForExistence(timeout: 5), "Newest seeded dot missing in 2000-dot Time-of-day view")
        XCTAssertTrue(todayDot.isHittable, "Newest seeded dot not hittable in 2000-dot Time-of-day view")

        // Toggle back to Rows -> still visible and hittable.
        app.buttons["timeline.mode"].tap()
        XCTAssertTrue(todayDot.waitForExistence(timeout: 5))
        XCTAssertTrue(todayDot.isHittable)
    }

    /// Regression test: -openTimeline with no seed stays on timeline.scroll for 5s.
    func testOpenTimelineEmptyStaysOnTimeline() {
        let app = launch(args: ["-inMemory", "-openTimeline"])
        let scroll = app.scrollViews["timeline.scroll"]
        XCTAssertTrue(scroll.waitForExistence(timeout: 5))
        Thread.sleep(forTimeInterval: 5.0)
        XCTAssertTrue(scroll.exists, "Empty timeline bounced away during 5s idle")
        XCTAssertFalse(app.textViews["input.text"].exists)
    }

    /// Verifies -measureLaunch exposes process-start-to-ready-screen milliseconds on input.text.
    func testMeasureLaunchExposesTiming() {
        let app = launch(args: ["-inMemory", "-measureLaunch"])
        let input = app.textViews["input.text"]
        XCTAssertTrue(input.waitForExistence(timeout: 5))
        let readyPredicate = NSPredicate(format: "value BEGINSWITH 'launchReadyMS='")
        let exp = XCTNSPredicateExpectation(predicate: readyPredicate, object: input)
        XCTAssertEqual(XCTWaiter.wait(for: [exp], timeout: 5), .completed)
    }

    /// Photo check-in end-to-end with `-photoFixtures`:
    /// camera button -> dual circles + swap -> shutter -> Retake -> shutter -> Keep
    /// -> Tag screen with photo preview -> Save -> photo dot in Rows & Time-of-day
    /// -> tap -> PhotoDetailSheet with both photos, swap, empty caption, and Delete.
    func testPhotoCheckInFixtureFlow() {
        let app = launch(args: ["-inMemory", "-photoFixtures", "-noClassifier"])

        let cameraButton = app.buttons["input.camera"]
        XCTAssertTrue(cameraButton.waitForExistence(timeout: 5))
        cameraButton.tap()

        let shutter = app.buttons["camera.shutter"]
        XCTAssertTrue(shutter.waitForExistence(timeout: 5), "Camera button must open dual-camera capture screen")
        XCTAssertTrue(app.buttons["camera.close"].exists)
        XCTAssertTrue(app.staticTexts["Both cameras"].exists)

        let swap = app.buttons["camera.swap"]
        XCTAssertTrue(swap.waitForExistence(timeout: 3), "Small front camera circle must be tappable to swap")
        XCTAssertEqual(swap.value as? String, "default")
        swap.tap()
        XCTAssertEqual(swap.value as? String, "swapped")
        swap.tap()
        XCTAssertEqual(swap.value as? String, "default")

        // Take shot -> Retake -> returns to live shutter
        shutter.tap()
        let retake = app.buttons["camera.retake"]
        let keep = app.buttons["camera.keep"]
        XCTAssertTrue(retake.waitForExistence(timeout: 5), "Captured shot must offer Retake")
        XCTAssertTrue(keep.exists, "Captured shot must offer Keep")
        XCTAssertTrue(app.staticTexts["Keep this one?"].exists)

        retake.tap()
        XCTAssertTrue(shutter.waitForExistence(timeout: 5), "Retake must return to live shutter")

        // Take shot -> Keep -> Tag screen with photo preview
        shutter.tap()
        XCTAssertTrue(keep.waitForExistence(timeout: 5))
        keep.tap()

        XCTAssertTrue(app.otherElements["tag.pad"].waitForExistence(timeout: 5), "Keep must navigate to Tag screen")
        XCTAssertTrue(app.otherElements["tag.photoPreview"].waitForExistence(timeout: 3), "Tag screen must show the captured photo pair")
        XCTAssertEqual(app.switches["tag.share"].value as? String, "0")

        let wordButtons = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'tag.word.'"))
        XCTAssertGreaterThanOrEqual(wordButtons.count, 5)
        wordButtons.element(boundBy: 0).tap()
        app.buttons["tag.save"].tap()

        // Timeline Rows: photo dot appears and is hittable
        XCTAssertTrue(app.scrollViews["timeline.scroll"].waitForExistence(timeout: 5))
        let photoDot = app.buttons.matching(
            NSPredicate(format: "identifier BEGINSWITH 'dot.' AND label == 'Photo check-in dot'")
        ).firstMatch
        XCTAssertTrue(photoDot.waitForExistence(timeout: 5), "Saved photo check-in must appear in Timeline Rows")
        XCTAssertTrue(photoDot.isHittable)

        // Timeline Time-of-day: photo dot also appears and is hittable
        app.buttons["timeline.mode"].tap()
        XCTAssertTrue(app.staticTexts["6 am"].waitForExistence(timeout: 3))
        XCTAssertTrue(photoDot.waitForExistence(timeout: 5), "Saved photo check-in must appear in Timeline Time-of-day")
        XCTAssertTrue(photoDot.isHittable)

        // Tap photo dot -> PhotoDetailSheet with both photos, swap, caption, Delete
        photoDot.tap()
        XCTAssertTrue(app.otherElements["photoDetail.composite"].waitForExistence(timeout: 5), "Tapping photo dot must open photo detail sheet")
        let detailSwap = app.buttons["photoDetail.swap"]
        XCTAssertTrue(detailSwap.exists)
        XCTAssertEqual(detailSwap.value as? String, "default")
        detailSwap.tap()
        XCTAssertEqual(detailSwap.value as? String, "swapped")
        XCTAssertTrue(app.staticTexts["No words, just the moment."].exists)
        XCTAssertTrue(app.staticTexts["Private, stays on this phone"].exists)
        XCTAssertFalse(app.buttons["detail.edit"].exists, "Photo detail sheet matches prototype openPhoto (Delete only)")

        let deleteButton = app.buttons["detail.delete"]
        XCTAssertTrue(deleteButton.exists)
        deleteButton.tap()
        XCTAssertTrue(app.buttons["timeline.undoDelete"].waitForExistence(timeout: 5), "Deleting photo check-in must show undo toast")
    }

    /// Typed text on Input carries through Camera -> Tag -> PhotoDetailSheet.
    func testPhotoCheckInWithCaptionCarriesTextThroughTagAndDetail() {
        let app = launch(args: ["-inMemory", "-photoFixtures", "-noClassifier"])

        let input = app.textViews["input.text"]
        XCTAssertTrue(input.waitForExistence(timeout: 5))
        input.tap()
        input.typeText("Golden hour coffee")

        app.buttons["input.camera"].tap()
        let shutter = app.buttons["camera.shutter"]
        XCTAssertTrue(shutter.waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Golden hour coffee"].waitForExistence(timeout: 3), "Typed text should appear on capture screen")

        shutter.tap()
        let keep = app.buttons["camera.keep"]
        XCTAssertTrue(keep.waitForExistence(timeout: 5))
        keep.tap()

        XCTAssertTrue(app.otherElements["tag.photoPreview"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Golden hour coffee"].exists)
        app.buttons["tag.save"].tap()

        let photoDot = app.buttons.matching(
            NSPredicate(format: "identifier BEGINSWITH 'dot.' AND label == 'Photo check-in dot'")
        ).firstMatch
        XCTAssertTrue(photoDot.waitForExistence(timeout: 5))
        photoDot.tap()

        XCTAssertTrue(app.otherElements["photoDetail.composite"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Golden hour coffee"].exists)
        XCTAssertFalse(app.staticTexts["No words, just the moment."].exists)
    }

    /// Denied camera permission shows a quiet hint, disables shutter, and offers an Open Settings button.
    func testCameraPermissionDeniedShowsSettingsLink() {
        let app = launch(args: ["-inMemory", "-cameraDenied"])

        let cameraButton = app.buttons["input.camera"]
        XCTAssertTrue(cameraButton.waitForExistence(timeout: 5))
        cameraButton.tap()

        let hint = app.staticTexts["camera.hint"]
        XCTAssertTrue(hint.waitForExistence(timeout: 5), "Denied camera must show a quiet explanation")
        XCTAssertTrue(hint.label.contains("Settings"), "Denied hint should mention Settings, got: \(hint.label)")

        let settingsButton = app.buttons["camera.openSettings"]
        XCTAssertTrue(settingsButton.waitForExistence(timeout: 3), "Denied camera must show an Open Settings button")
        XCTAssertTrue(settingsButton.isHittable)

        let shutter = app.buttons["camera.shutter"]
        XCTAssertTrue(shutter.exists)
        XCTAssertFalse(shutter.isEnabled, "Shutter must be disabled when camera permission is denied")

        app.buttons["camera.close"].tap()
        XCTAssertTrue(app.buttons["input.camera"].waitForExistence(timeout: 5))
    }

    /// Unsupported dual-camera hardware (e.g. simulator without fixtures) shows a clear hint without a Settings link.
    func testCameraUnsupportedShowsHintWithoutSettingsLink() {
        // Pinned like -cameraDenied: the simulator's real camera permission varies by device state.
        let app = launch(args: ["-inMemory", "-cameraUnsupported"])

        let cameraButton = app.buttons["input.camera"]
        XCTAssertTrue(cameraButton.waitForExistence(timeout: 5))
        cameraButton.tap()

        let hint = app.staticTexts["camera.hint"]
        XCTAssertTrue(hint.waitForExistence(timeout: 5), "Unsupported multi-cam must show a clear message")
        XCTAssertTrue(hint.label.contains("Both cameras"), "Unsupported hint should mention both cameras, got: \(hint.label)")
        XCTAssertFalse(app.buttons["camera.openSettings"].exists, "Unsupported hardware should not show a Settings link")
        XCTAssertFalse(app.buttons["camera.shutter"].isEnabled, "Shutter must be disabled when multi-cam is unsupported")
    }

    /// Measures scrolling & deceleration smoothness across 2,000 seeded dots.
    func testScroll2000DotsPerformance() {
        let app = launch(args: ["-inMemory", "-seed", "2000", "-openTimeline"])
        let scroll = app.scrollViews["timeline.scroll"]
        XCTAssertTrue(scroll.waitForExistence(timeout: 10))
        XCTAssertTrue(app.otherElements["timeline.scrubber"].waitForExistence(timeout: 5))

        let options = XCTMeasureOptions()
        options.iterationCount = 3
        let metric = XCTOSSignpostMetric.scrollingAndDecelerationMetric

        measure(metrics: [metric], options: options) {
            scroll.swipeDown(velocity: .fast)
            scroll.swipeDown(velocity: .fast)
            scroll.swipeUp(velocity: .fast)
            scroll.swipeUp(velocity: .fast)
        }
    }
}
