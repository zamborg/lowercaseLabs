import SwiftUI
import UIKit
import XCTest
@testable import TheVoid

@MainActor
final class CalmLaunchTests: XCTestCase {

    @MainActor
    private final class Host {
        var text: String
        var inputReadyCount = 0
        let controls = InputControlHandle()
        let window: UIWindow
        let hosting: UIHostingController<AnyView>

        init(initialText: String = "", isEditing: Bool = false) {
            self.text = initialText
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

            let binding = Binding<String>(
                get: { self.text },
                set: { self.text = $0 }
            )
            // Uses InputView's default autoFocus behavior for fresh launch vs editing.
            hosting.rootView = AnyView(
                InputView(
                    text: binding,
                    isEditing: isEditing,
                    focusNonce: 0,
                    controlHandle: controls,
                    onInputReady: { self.inputReadyCount += 1 },
                    onDone: {},
                    onOpenTimeline: {}
                )
            )
            hosting.view.setNeedsLayout()
            hosting.view.layoutIfNeeded()
            pump(0.15)
        }

        func pump(_ seconds: TimeInterval = 0.05) {
            RunLoop.main.run(until: Date().addingTimeInterval(seconds))
            hosting.view.layoutIfNeeded()
        }

        func tearDown() {
            hosting.rootView = AnyView(Color.clear)
            pump(0.03)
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

    func testCalmLaunchLeavesFieldUnfocusedExposesCameraAndEmitsInputReady() throws {
        let host = Host(initialText: "", isEditing: false)
        defer { host.tearDown() }

        let tv = try XCTUnwrap(host.findTextView(), "Expected input.text UITextView")
        XCTAssertFalse(tv.isFirstResponder, "Calm launch must NOT focus the text field automatically")
        XCTAssertEqual(host.controls.isEnabled("input.mic"), true, "Mic button must be enabled on calm launch")
        XCTAssertEqual(host.controls.isEnabled("input.camera"), true, "Camera button must be present and enabled on calm launch")
        XCTAssertEqual(host.controls.isEnabled("input.done"), true, "Done button must be enabled on calm launch")
        XCTAssertEqual(host.inputReadyCount, 1, "InputReady must emit on calm launch even without keyboard focus")
    }
}
