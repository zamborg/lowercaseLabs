import SwiftUI
import UIKit
import XCTest
@testable import TheVoid

@MainActor
@Observable
private final class SpyDictationController: DictationControlling {
    var isListening = false
    var isFinishing = false
    var desiredSelection = NSRange(location: 0, length: 0)
    var hintMessage: String?

    private(set) var toggleCallCount = 0
    private(set) var stopCallCount = 0
    private(set) var finishCallCount = 0
    private(set) var cancelCallCount = 0
    private(set) var stringUserEdits: [(range: NSRange, replacement: String)] = []
    private(set) var legacyLengthOnlyEdits: [(range: NSRange, replacementLength: Int)] = []
    private(set) var lastApplyEdit: ((_ range: NSRange, _ replacement: String) -> Void)?

    var suspendFinish = false
    private var finishContinuation: CheckedContinuation<Void, Never>?

    func toggle(
        currentText: String,
        selection: NSRange,
        applyEdit: @escaping (_ range: NSRange, _ replacement: String) -> Void
    ) {
        toggleCallCount += 1
        lastApplyEdit = applyEdit
        isListening.toggle()
    }

    func stop() {
        stopCallCount += 1
        isListening = false
    }

    func finish() async {
        finishCallCount += 1
        if suspendFinish {
            isFinishing = true
            await withCheckedContinuation { continuation in
                finishContinuation = continuation
            }
            isFinishing = false
        }
        isListening = false
    }

    func resumeFinish() {
        let cont = finishContinuation
        finishContinuation = nil
        cont?.resume()
    }

    func cancel() {
        cancelCallCount += 1
        isListening = false
        isFinishing = false
        resumeFinish()
    }

    func noteUserEdit(range: NSRange, replacementLength: Int) {
        legacyLengthOnlyEdits.append((range, replacementLength))
    }

    func noteUserEdit(range: NSRange, replacement: String) {
        stringUserEdits.append((range, replacement))
    }
}

@MainActor
final class InputDictationUITests: XCTestCase {

    @MainActor
    private final class HostBox {
        var text: String
        var showInput: Bool = true
        var onDone: () -> Void
        var onOpenTimeline: () -> Void
        let spy: SpyDictationController
        let controls = InputControlHandle()
        let window: UIWindow
        let hosting: UIHostingController<AnyView>

        init(
            initialText: String = "",
            spy: SpyDictationController,
            onDone: @escaping () -> Void = {},
            onOpenTimeline: @escaping () -> Void = {}
        ) {
            self.text = initialText
            self.spy = spy
            self.onDone = onDone
            self.onOpenTimeline = onOpenTimeline

            let window: UIWindow
            if let scene = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first {
                window = UIWindow(windowScene: scene)
                window.frame = CGRect(x: 0, y: 0, width: 402, height: 874)
            } else {
                window = UIWindow(frame: CGRect(x: 0, y: 0, width: 402, height: 874))
            }
            window.windowLevel = .alert + 1
            self.window = window
            self.hosting = UIHostingController(rootView: AnyView(EmptyView()))
            window.rootViewController = hosting
            window.makeKeyAndVisible()
            refreshRootView()
            pump(0.05)
        }

        func refreshRootView() {
            let binding = Binding<String>(
                get: { self.text },
                set: { self.text = $0 }
            )
            let view: AnyView
            if showInput {
                view = AnyView(
                    InputView(
                        text: binding,
                        isEditing: false,
                        focusNonce: 0,
                        autoFocus: false,
                        dictation: spy,
                        controlHandle: controls,
                        onDone: { self.onDone() },
                        onOpenTimeline: { self.onOpenTimeline() }
                    )
                )
            } else {
                view = AnyView(Color.clear)
            }
            hosting.rootView = view
            hosting.view.setNeedsLayout()
            hosting.view.layoutIfNeeded()
        }

        func pump(_ seconds: TimeInterval = 0.03) {
            RunLoop.main.run(until: Date().addingTimeInterval(seconds))
            hosting.view.layoutIfNeeded()
        }

        func tearDown() {
            showInput = false
            refreshRootView()
            pump(0.02)
            window.isHidden = true
            window.rootViewController = nil
        }

        func findTextView() -> UITextView? {
            func search(_ view: UIView) -> UITextView? {
                if let tv = view as? UITextView, tv.accessibilityIdentifier == "input.text" {
                    return tv
                }
                for sub in view.subviews {
                    if let found = search(sub) { return found }
                }
                return nil
            }
            return search(window)
        }
    }

    // MARK: - 1. Synchronous UI Bridge (No Coalescing / Dropping Rapid Edits)

    func testRapidSpeechEditsApplySynchronouslyWithoutCoalescing() throws {
        let spy = SpyDictationController()
        let host = HostBox(initialText: "prefix ", spy: spy)
        defer { host.tearDown() }

        let tv = try XCTUnwrap(host.findTextView(), "Expected input.text UITextView")
        XCTAssertTrue(host.controls.tap("input.mic"), "Tapping input.mic should start dictation")
        let applyEdit = try XCTUnwrap(spy.lastApplyEdit, "Dictation toggle should provide an applyEdit closure")

        // Dispatch three rapid speech edits synchronously in the same run-loop turn.
        spy.desiredSelection = NSRange(location: 12, length: 0)
        applyEdit(NSRange(location: 7, length: 0), "hello")
        XCTAssertEqual(tv.text, "prefix hello", "First speech edit must update UITextView synchronously")

        spy.desiredSelection = NSRange(location: 18, length: 0)
        applyEdit(NSRange(location: 7, length: 5), "hello world")
        XCTAssertEqual(tv.text, "prefix hello world", "Second speech edit must build on the first synchronously")

        spy.desiredSelection = NSRange(location: 19, length: 0)
        applyEdit(NSRange(location: 18, length: 0), "!")
        XCTAssertEqual(tv.text, "prefix hello world!", "Third speech edit must not coalesce or drop earlier edits")

        host.pump(0.05)
        XCTAssertEqual(tv.text, "prefix hello world!")
        XCTAssertEqual(host.text, "prefix hello world!")
    }

    // MARK: - 2. Selection Set to controller.desiredSelection

    func testSpeechEditAppliesControllerDesiredSelection() throws {
        let spy = SpyDictationController()
        let host = HostBox(initialText: "hello world", spy: spy)
        defer { host.tearDown() }

        let tv = try XCTUnwrap(host.findTextView())
        XCTAssertTrue(host.controls.tap("input.mic"))
        let applyEdit = try XCTUnwrap(spy.lastApplyEdit)

        // Replace "hello" (0..<5) with "hi", while controller requests cursor at end of "hi world" (8, 0).
        spy.desiredSelection = NSRange(location: 8, length: 0)
        applyEdit(NSRange(location: 0, length: 5), "hi")
        host.pump(0.05)

        XCTAssertEqual(tv.text, "hi world")
        XCTAssertEqual(
            tv.selectedRange,
            NSRange(location: 8, length: 0),
            "After a speech edit, UITextView selection must be set to controller.desiredSelection"
        )
    }

    // MARK: - 3. Pass Actual Replacement String to noteUserEdit(range:replacement:)

    func testUserTypingForwardsActualReplacementString() throws {
        let spy = SpyDictationController()
        let host = HostBox(initialText: "hi ", spy: spy)
        defer { host.tearDown() }

        let tv = try XCTUnwrap(host.findTextView())
        let delegate = try XCTUnwrap(tv.delegate)
        let allowed = delegate.textView?(
            tv,
            shouldChangeTextIn: NSRange(location: 3, length: 0),
            replacementText: "🙂 ok"
        )
        XCTAssertEqual(allowed, true)
        XCTAssertEqual(spy.stringUserEdits.count, 1, "InputView must call noteUserEdit(range:replacement:) with the actual String")
        XCTAssertEqual(spy.stringUserEdits.first?.range, NSRange(location: 3, length: 0))
        XCTAssertEqual(spy.stringUserEdits.first?.replacement, "🙂 ok")
        XCTAssertTrue(spy.legacyLengthOnlyEdits.isEmpty, "InputView should no longer call the length-only overload")
    }

    // MARK: - 4. Done Awaits controller.finish() Before onDone

    func testDoneAwaitsFinishBeforeCallingOnDone() throws {
        let spy = SpyDictationController()
        spy.suspendFinish = true

        var onDoneCount = 0
        var textWhenDoneFired = ""
        let host = HostBox(initialText: "", spy: spy)
        host.onDone = {
            onDoneCount += 1
            textWhenDoneFired = host.text
        }
        defer { host.tearDown() }

        XCTAssertTrue(host.controls.tap("input.mic"))
        let applyEdit = try XCTUnwrap(spy.lastApplyEdit)

        XCTAssertTrue(host.controls.tap("input.done"))
        host.pump(0.05)

        XCTAssertEqual(spy.finishCallCount, 1, "Done must call await controller.finish()")
        XCTAssertEqual(onDoneCount, 0, "onDone must NOT fire before controller.finish() completes")

        // Simulate final recognition draining while finish() is still awaiting.
        spy.desiredSelection = NSRange(location: 11, length: 0)
        applyEdit(NSRange(location: 0, length: 0), "final words")
        spy.resumeFinish()
        host.pump(0.05)

        XCTAssertEqual(onDoneCount, 1, "onDone must fire once controller.finish() returns")
        XCTAssertEqual(textWhenDoneFired, "final words", "Final drained speech must be in text when onDone runs")
    }

    // MARK: - 5. Cancel Unconditionally on Disappear

    func testDisappearCancelsDictationUnconditionally() throws {
        // Case A: Not listening (idle) — disappear must still call cancel() unconditionally.
        let idleSpy = SpyDictationController()
        idleSpy.isListening = false
        let idleHost = HostBox(initialText: "", spy: idleSpy)
        idleHost.showInput = false
        idleHost.refreshRootView()
        idleHost.pump(0.05)
        idleHost.tearDown()

        XCTAssertEqual(idleSpy.cancelCallCount, 1, "InputView disappear must call cancel() even when not listening")

        // Case B: Listening — disappear must call cancel() (not stop()).
        let listeningSpy = SpyDictationController()
        listeningSpy.isListening = true
        let listeningHost = HostBox(initialText: "", spy: listeningSpy)
        listeningHost.showInput = false
        listeningHost.refreshRootView()
        listeningHost.pump(0.05)
        listeningHost.tearDown()

        XCTAssertEqual(listeningSpy.cancelCallCount, 1, "InputView disappear must call cancel() while listening")
        XCTAssertEqual(listeningSpy.stopCallCount, 0, "InputView disappear should use cancel(), not stop()")
    }

    // MARK: - 6. Disable Mic and Done Only While isFinishing

    func testMicAndDoneDisabledOnlyWhileIsFinishing() throws {
        let spy = SpyDictationController()
        let host = HostBox(initialText: "", spy: spy)
        defer { host.tearDown() }

        // Idle: enabled
        XCTAssertEqual(host.controls.isEnabled("input.mic"), true, "Mic must be enabled when idle")
        XCTAssertEqual(host.controls.isEnabled("input.done"), true, "Done must be enabled when idle")

        // Listening (not finishing): still enabled
        spy.isListening = true
        spy.isFinishing = false
        host.pump(0.05)
        XCTAssertEqual(host.controls.isEnabled("input.mic"), true, "Mic must be enabled while listening")
        XCTAssertEqual(host.controls.isEnabled("input.done"), true, "Done must be enabled while listening")

        // Finishing: mic and Done disabled; timeline button remains enabled
        spy.isListening = false
        spy.isFinishing = true
        host.pump(0.05)
        XCTAssertEqual(host.controls.isEnabled("input.mic"), false, "Mic must be disabled while isFinishing")
        XCTAssertEqual(host.controls.isEnabled("input.done"), false, "Done must be disabled while isFinishing")
        XCTAssertEqual(host.controls.isEnabled("input.toTimeline"), true, "Timeline button should remain enabled while isFinishing")
        XCTAssertFalse(host.controls.tap("input.mic"), "Disabled mic must not fire")
        XCTAssertFalse(host.controls.tap("input.done"), "Disabled Done must not fire")

        // Back to idle: re-enabled
        spy.isFinishing = false
        host.pump(0.05)
        XCTAssertEqual(host.controls.isEnabled("input.mic"), true, "Mic must re-enable once isFinishing clears")
        XCTAssertEqual(host.controls.isEnabled("input.done"), true, "Done must re-enable once isFinishing clears")
    }
}
