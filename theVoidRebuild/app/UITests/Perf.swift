import XCTest

/// Run optimized builds for shipping evidence. All launch numbers are read from
/// the app's kernel process-start timestamp at first interactive ready frame; XCUI
/// command overhead is not included. First launch after a rig reboot is labelled
/// separately by the external run, never assumed to be a device cold launch.
@MainActor final class PerfTests: XCTestCase {
    override func setUpWithError() throws { continueAfterFailure = false }

    func testLaunchToReadyScreen() throws {
        let app = XCUIApplication()
        app.launchArguments = ["-measureLaunch"]
        app.launch()
        let first = try readyMilliseconds(app)
        screenshot(app, name: "perf-input-ready-screen")
        app.terminate()
        var samples: [Double] = []
        let options = XCTMeasureOptions()
        options.iterationCount = 5
        let readyInterval = XCTOSSignpostMetric(subsystem: "com.lowercaselabs.void", category: "PointsOfInterest", name: "LaunchToInputReady")
        measure(metrics: [XCTApplicationLaunchMetric(waitUntilResponsive: true), readyInterval], options: options) {
            app.launch()
            do { samples.append(try readyMilliseconds(app)) }
            catch { XCTFail("Missing process-to-ready-screen measurement: \(error)") }
            app.terminate()
        }
        // XCTest may execute a discarded warm-up iteration; report the five measured launches.
        let warm = Array(samples.suffix(5)).sorted()
        XCTAssertEqual(warm.count, 5)
        let median = warm[2]
        evidence("LAUNCH_EVIDENCE kernel-process-start-to-ready-screen-ms first=\(first) warm5=\(warm) median=\(median); calm launch without keyboard; first is cold only when externally run first after simulator reboot")
        XCTAssertLessThan(median, 400, "SPEC warm launch-to-ready budget; physical A16 remains unmeasured")
    }

    func testScrollRows2000MixedDots() throws { try scroll(mode: "rows") }
    func testScrollTimeOfDay2000MixedDots() throws { try scroll(mode: "timeOfDay") }

    func testClassifierLatencyThroughTagScreen() {
        let app = XCUIApplication()
        app.launchArguments = ["-inMemory"]
        app.launch()
        let field = app.textViews["input.text"]
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        field.tap()
        field.typeText("I feel grateful for my family.")
        let options = XCTMeasureOptions()
        options.iterationCount = 5
        let metric = XCTOSSignpostMetric(subsystem: "com.lowercaselabs.void", category: "PointsOfInterest", name: "ClassifyCheckIn")
        measure(metrics: [metric], options: options) {
            app.buttons["input.done"].tap()
            XCTAssertTrue(app.otherElements["tag.pad"].waitForExistence(timeout: 5))
            app.buttons["tag.back"].tap()
            XCTAssertTrue(app.buttons["input.done"].waitForExistence(timeout: 5))
        }
        app.terminate()
    }

    private func scroll(mode: String) throws {
        let app = XCUIApplication()
        app.launchArguments = ["-inMemory", "-seed", "2000", "-noClassifier", "-openTimeline", "-measureScroll"]
        app.launch()
        let toggle = app.buttons["timeline.mode"]
        XCTAssertTrue(toggle.waitForExistence(timeout: 8))
        if toggle.value as? String != mode { toggle.tap() }
        let modeMatches = NSPredicate(format: "value == %@", mode)
        let modeReady = XCTNSPredicateExpectation(predicate: modeMatches, object: toggle)
        XCTAssertEqual(XCTWaiter.wait(for: [modeReady], timeout: 5), .completed)
        let scroll = app.scrollViews["timeline.scroll"]
        XCTAssertTrue(scroll.waitForExistence(timeout: 5))
        let newest = app.buttons["dot.00000000-0000-4000-8000-000000000001"]
        XCTAssertTrue(newest.waitForExistence(timeout: 5), "The seeded Today dot must actually render before measuring")
        XCTAssertTrue(newest.isHittable, "The newest seeded dot must be on screen")
        screenshot(app, name: "perf-timeline-\(mode)-2000")
        let options = XCTMeasureOptions()
        options.iterationCount = 5
        options.invocationOptions = .manuallyStop
        measure(metrics: [XCTOSSignpostMetric.scrollDecelerationMetric, XCTOSSignpostMetric.scrollingAndDecelerationMetric, XCTHitchMetric(application: app)], options: options) {
            scroll.swipeDown(velocity: .fast)
            scroll.swipeDown(velocity: .fast)
            stopMeasuring()
            // Reset outside measurement, matching Apple's XCTHitchMetric example.
            scroll.swipeUp(velocity: .fast)
        }
        evidence("SCROLL_EVIDENCE mode=\(mode) checkins=2000 photo-dots=500 cross-quadrant-gradients=800; native scroll/deceleration metrics attached; simulator substitutes display/GPU hardware")
        app.terminate()
    }

    private func readyMilliseconds(_ app: XCUIApplication) throws -> Double {
        let field = app.textViews["input.text"]
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        let mic = app.buttons["input.mic"]
        let camera = app.buttons["input.camera"]
        let done = app.buttons["input.done"]
        XCTAssertTrue(mic.waitForExistence(timeout: 5) && mic.isHittable, "Mic button must be hittable on ready screen")
        XCTAssertTrue(camera.waitForExistence(timeout: 5) && camera.isHittable, "Camera button must be hittable on ready screen")
        XCTAssertTrue(done.exists && done.isHittable, "Done button must be hittable on ready screen")
        XCTAssertFalse(app.keyboards.firstMatch.exists, "Calm launch must not open the software keyboard")
        let measured = NSPredicate { object, _ in
            guard let element = object as? XCUIElement, let value = element.value as? String else { return false }
            return value.hasPrefix("launchReadyMS=")
        }
        let ready = XCTNSPredicateExpectation(predicate: measured, object: field)
        XCTAssertEqual(XCTWaiter.wait(for: [ready], timeout: 5), .completed)
        let text = try XCTUnwrap(field.value as? String)
        let value = try XCTUnwrap(Double(text.replacingOccurrences(of: "launchReadyMS=", with: "")))
        XCTAssertGreaterThan(value, 0)
        return value
    }

    private func evidence(_ value: String) {
        print(value)
        let attachment = XCTAttachment(string: value)
        attachment.name = "Performance evidence"
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func screenshot(_ app: XCUIApplication, name: String) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
