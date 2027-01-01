import OSLog
import SwiftUI
import UIKit

/// Screen 1: Check-in input.
/// Calm launch: opens unfocused with no keyboard (placeholder, mic, camera, Done).
/// Keyboard appears only when the user taps the text area (or when editing an existing check-in).
@MainActor
protocol DictationControlling: AnyObject {
    var isListening: Bool { get }
    var isFinishing: Bool { get }
    var desiredSelection: NSRange { get }
    var hintMessage: String? { get }

    func toggle(
        currentText: String,
        selection: NSRange,
        applyEdit: @escaping (_ range: NSRange, _ replacement: String) -> Void
    )
    func stop()
    func finish() async
    func cancel()
    func noteUserEdit(range: NSRange, replacementLength: Int)
    func noteUserEdit(range: NSRange, replacement: String)
}

extension DictationController: DictationControlling {}

@MainActor
final class InputControlHandle {
    struct Entry {
        var isEnabled: Bool
        var trigger: () -> Void
    }

    private var entries: [String: Entry] = [:]

    func update(id: String, isEnabled: Bool, trigger: @escaping () -> Void) {
        entries[id] = Entry(isEnabled: isEnabled, trigger: trigger)
    }

    func isEnabled(_ id: String) -> Bool? {
        entries[id]?.isEnabled
    }

    @discardableResult
    func tap(_ id: String) -> Bool {
        guard let entry = entries[id], entry.isEnabled else { return false }
        entry.trigger()
        return true
    }
}

private struct ProbeButtonStyle<Base: ButtonStyle>: PrimitiveButtonStyle {
    let base: Base
    let id: String
    let handle: InputControlHandle?
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        handle?.update(id: id, isEnabled: isEnabled, trigger: configuration.trigger)
        return Button(action: configuration.trigger) {
            configuration.label
        }
        .buttonStyle(base)
    }
}

struct InputView: View {
    @Binding var text: String
    let isEditing: Bool
    let focusNonce: Int
    var autoFocus: Bool = false
    var startsDictation: Bool = false
    let capturedPhotos: CapturedPhotoPair?
    var controlHandle: InputControlHandle? = nil
    var onInputReady: () -> Void = {}
    var onOpenCamera: () -> Void = {}
    let onDone: () -> Void
    let onOpenTimeline: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var dictation: any DictationControlling
    @State private var selection = NSRange(location: 0, length: 0)
    @State private var textBridge = InputTextBridge()
    @State private var doneTask: Task<Void, Never>?
    @State private var now = VoidClock.now
    @State private var breathe = false

    init(
        text: Binding<String>,
        isEditing: Bool,
        focusNonce: Int,
        autoFocus: Bool = false,
        startsDictation: Bool = false,
        capturedPhotos: CapturedPhotoPair? = nil,
        dictation: (any DictationControlling)? = nil,
        controlHandle: InputControlHandle? = nil,
        onInputReady: @escaping () -> Void = {},
        onOpenCamera: @escaping () -> Void = {},
        onDone: @escaping () -> Void,
        onOpenTimeline: @escaping () -> Void
    ) {
        self._text = text
        self.isEditing = isEditing
        self.focusNonce = focusNonce
        self.autoFocus = autoFocus
        self.startsDictation = startsDictation
        self.capturedPhotos = capturedPhotos
        self._dictation = State(initialValue: dictation ?? DictationController())
        self.controlHandle = controlHandle
        self.onInputReady = onInputReady
        self.onOpenCamera = onOpenCamera
        self.onDone = onDone
        self.onOpenTimeline = onOpenTimeline
    }

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    var body: some View {
        VStack(spacing: 0) {
            topBar

            if let capturedPhotos {
                DualPhotoCircleView(
                    backImage: UIImage(data: capturedPhotos.backData),
                    frontImage: UIImage(data: capturedPhotos.frontData),
                    backLayer: nil,
                    frontLayer: nil,
                    swapped: false,
                    diameter: 64,
                    palette: palette
                )
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Captured photo pair")
                .accessibilityIdentifier("input.photoPreview")
            }

            VoidTextEditor(
                text: $text,
                selection: $selection,
                bridge: textBridge,
                focusNonce: focusNonce,
                autoFocus: autoFocus,
                palette: palette,
                onUserEdit: { range, replacement in
                    dictation.noteUserEdit(range: range, replacement: replacement)
                },
                onInputReady: {
                    InputReadySignpost.emitOnce()
                    DictationController.warmUpIfAuthorized()
                    if startsDictation { toggleDictation() }
                    onInputReady()
                }
            )
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if let hint = dictation.hintMessage, !hint.isEmpty {
                Text(hint)
                    .font(.system(size: 13))
                    .foregroundStyle(palette.mute)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 22)
                    .padding(.bottom, 10)
                    .accessibilityIdentifier("input.dictationHint")
            }

            bottomControls
        }
        .background(palette.bg.ignoresSafeArea())
        .onAppear {
            now = VoidClock.now
        }
        .onDisappear {
            doneTask?.cancel()
            doneTask = nil
            dictation.cancel()
        }
    }

    private var topBar: some View {
        HStack {
            Button {
                doneTask?.cancel()
                doneTask = nil
                dictation.cancel()
                onOpenTimeline()
            } label: {
                TimelineTriangleIcon()
                    .foregroundStyle(palette.mute)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(ProbeButtonStyle(base: VoidPressStyle.round, id: "input.toTimeline", handle: controlHandle))
            .accessibilityLabel(isEditing ? "Cancel edit" : "Timeline")
            .accessibilityIdentifier("input.toTimeline")

            Spacer()

            Text(isEditing ? "Editing check-in" : VoidDates.inputHeader(now))
                .font(.system(size: 14))
                .foregroundStyle(palette.faint)
                .lineLimit(1)

            Spacer()

            Color.clear.frame(width: 44, height: 44)
        }
        .frame(height: 44)
        .padding(.horizontal, 12)
        .padding(.top, 4)
    }

    private func toggleDictation() {
        dictation.toggle(
            currentText: textBridge.currentText ?? text,
            selection: textBridge.currentSelection ?? selection
        ) { range, replacement in
            textBridge.applySpeechEdit(
                range: range,
                replacement: replacement,
                desiredSelection: dictation.desiredSelection
            )
        }
    }

    private var bottomControls: some View {
        HStack(spacing: 14) {
            HStack(spacing: 10) {
                Button(action: toggleDictation) {
                    ZStack {
                        if dictation.isListening {
                            Circle()
                                .stroke(palette.ink, lineWidth: 2)
                                .frame(width: 64, height: 64)
                                .scaleEffect(breathe && !reduceMotion ? 1.22 : 1.0)
                                .opacity(breathe && !reduceMotion ? 0 : 0.65)
                                .animation(
                                    reduceMotion ? nil : .easeOut(duration: 1.3).repeatForever(autoreverses: false),
                                    value: breathe
                                )
                                .onAppear { breathe = true }
                                .onDisappear { breathe = false }
                        }

                        Circle()
                            .fill(dictation.isListening ? palette.ink : palette.soft2)
                            .frame(width: 64, height: 64)

                        Image(systemName: dictation.isListening ? "stop.fill" : "mic.fill")
                            .font(.system(size: dictation.isListening ? 20 : 22, weight: .medium))
                            .foregroundStyle(dictation.isListening ? palette.bg : palette.ink)
                    }
                    .frame(width: 64, height: 64)
                }
                .buttonStyle(ProbeButtonStyle(base: VoidPressStyle.round, id: "input.mic", handle: controlHandle))
                .opacity(dictation.isFinishing ? 0.55 : 1)
                .disabled(dictation.isFinishing)
                .accessibilityLabel(dictation.isListening ? "Stop dictation" : "Dictate")
                .accessibilityIdentifier("input.mic")

                if !isEditing {
                    Button {
                        doneTask?.cancel()
                        doneTask = nil
                        dictation.cancel()
                        onOpenCamera()
                    } label: {
                        Circle()
                            .fill(palette.soft)
                            .frame(width: 52, height: 52)
                            .overlay {
                                Image(systemName: "camera")
                                    .font(.system(size: 20, weight: .medium))
                                    .foregroundStyle(palette.mute)
                            }
                    }
                    .buttonStyle(ProbeButtonStyle(base: VoidPressStyle.round, id: "input.camera", handle: controlHandle))
                    .opacity(dictation.isFinishing ? 0.55 : 1)
                    .disabled(dictation.isFinishing)
                    .accessibilityLabel("Photo check-in")
                    .accessibilityIdentifier("input.camera")
                }
            }

            Button {
                guard !dictation.isFinishing, doneTask == nil else { return }
                doneTask = Task { @MainActor in
                    defer { doneTask = nil }
                    await dictation.finish()
                    guard !Task.isCancelled else { return }
                    onDone()
                }
            } label: {
                Text("Done")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(palette.bg)
                    .frame(maxWidth: .infinity)
                    .frame(height: 56)
                    .background(palette.ink, in: RoundedRectangle(cornerRadius: 28, style: .continuous))
            }
            .buttonStyle(ProbeButtonStyle(base: VoidPressStyle.pill, id: "input.done", handle: controlHandle))
            .opacity(dictation.isFinishing ? 0.55 : 1)
            .disabled(dictation.isFinishing)
            .accessibilityIdentifier("input.done")
        }
        .padding(.horizontal, 20)
        .padding(.top, 8)
        .padding(.bottom, 14)
    }
}

// MARK: - Three-dot triangle icon (PROTOTYPE.md Screen 1)

private struct TimelineTriangleIcon: View {
    var body: some View {
        Canvas { context, size in
            let r: CGFloat = 2.6
            let cx = size.width / 2
            let cy = size.height / 2
            let pts = [
                CGPoint(x: cx, y: cy - 5.0),
                CGPoint(x: cx - 5.4, y: cy + 4.2),
                CGPoint(x: cx + 5.4, y: cy + 4.2)
            ]
            for pt in pts {
                let rect = CGRect(x: pt.x - r, y: pt.y - r, width: r * 2, height: r * 2)
                context.fill(Path(ellipseIn: rect), with: .foreground)
            }
        }
        .frame(width: 24, height: 24)
    }
}

// MARK: - Signpost (shared-contract.md)

@MainActor
enum InputReadySignpost {
    private static let log = OSLog(subsystem: "com.lowercaselabs.void", category: .pointsOfInterest)
    private static var hasEmitted = false

    static func emitOnce() {
        guard !hasEmitted else { return }
        hasEmitted = true
        os_signpost(.event, log: log, name: "InputReady")
    }
}

// MARK: - Instant-Focus UITextView

@MainActor
private final class InputTextBridge {
    weak var coordinator: VoidTextEditor.Coordinator?

    var currentText: String? {
        coordinator?.textView?.text
    }

    var currentSelection: NSRange? {
        coordinator?.textView?.selectedRange
    }

    func applySpeechEdit(range: NSRange, replacement: String, desiredSelection: NSRange) {
        coordinator?.applySpeechEdit(range: range, replacement: replacement, desiredSelection: desiredSelection)
    }
}

private struct VoidTextEditor: UIViewRepresentable {
    @Binding var text: String
    @Binding var selection: NSRange
    let bridge: InputTextBridge
    let focusNonce: Int
    let autoFocus: Bool
    let palette: VoidPalette
    let onUserEdit: (_ range: NSRange, _ replacement: String) -> Void
    let onInputReady: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(parent: self)
    }

    func makeUIView(context: Context) -> FocusTextView {
        let tv = FocusTextView()
        tv.delegate = context.coordinator
        tv.backgroundColor = .clear
        tv.textContainerInset = UIEdgeInsets(top: 12, left: 22, bottom: 16, right: 22)
        tv.textContainer.lineFragmentPadding = 0
        tv.keyboardDismissMode = .interactive
        tv.alwaysBounceVertical = true
        tv.autocapitalizationType = .sentences
        tv.autocorrectionType = .yes
        tv.accessibilityIdentifier = "input.text"
        tv.accessibilityLabel = "How are you, right now?"
        tv.onMovedToWindow = { [weak tv, weak coordinator = context.coordinator] in
            guard let tv, let coordinator else { return }
            if coordinator.parent.autoFocus, !tv.isFirstResponder {
                LaunchTiming.mark("focus.request")
                tv.becomeFirstResponder()
            }
            coordinator.scheduleInputReadyOnNextFrame()
        }

        context.coordinator.textView = tv
        context.coordinator.lastFocusNonce = focusNonce
        bridge.coordinator = context.coordinator
        context.coordinator.applyStyleIfNeeded(to: tv, palette: palette)
        if !text.isEmpty {
            context.coordinator.setText(text, in: tv, palette: palette)
        }
        context.coordinator.observeKeyboard()
        return tv
    }

    func updateUIView(_ tv: FocusTextView, context: Context) {
        context.coordinator.parent = self
        bridge.coordinator = context.coordinator
        context.coordinator.applyStyleIfNeeded(to: tv, palette: palette)

        if tv.text != text && !context.coordinator.isUpdatingBinding {
            context.coordinator.setText(text, in: tv, palette: palette)
        }

        if context.coordinator.lastFocusNonce != focusNonce {
            context.coordinator.lastFocusNonce = focusNonce
            if autoFocus {
                if !tv.isFirstResponder {
                    tv.becomeFirstResponder()
                }
                let len = (tv.text as NSString).length
                tv.selectedRange = NSRange(location: len, length: 0)
            } else if tv.isFirstResponder {
                tv.resignFirstResponder()
            }
        }
    }

    static func dismantleUIView(_ tv: FocusTextView, coordinator: Coordinator) {
        coordinator.cancelReadyLink()
        if coordinator.parent.bridge.coordinator === coordinator {
            coordinator.parent.bridge.coordinator = nil
        }
    }

    @MainActor
    final class Coordinator: NSObject, UITextViewDelegate {
        var parent: VoidTextEditor
        weak var textView: FocusTextView?
        var lastFocusNonce: Int = 0
        var isUpdatingBinding = false
        private var lastAppliedIsDark: Bool?
        private var didEmitReady = false
        private var readyDisplayLink: CADisplayLink?

        init(parent: VoidTextEditor) {
            self.parent = parent
        }

        deinit {
            NotificationCenter.default.removeObserver(self)
        }

        func cancelReadyLink() {
            readyDisplayLink?.invalidate()
            readyDisplayLink = nil
        }

        func scheduleInputReadyOnNextFrame() {
            guard !didEmitReady, readyDisplayLink == nil else { return }
            let link = CADisplayLink(target: self, selector: #selector(handleReadyFrame))
            readyDisplayLink = link
            link.add(to: .main, forMode: .common)
        }

        @objc private func handleReadyFrame() {
            cancelReadyLink()
            emitInputReadyIfAttached()
        }

        func observeKeyboard() {
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(handleKeyboardWillShow),
                name: UIResponder.keyboardWillShowNotification,
                object: nil
            )
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(handleKeyboardDidShow),
                name: UIResponder.keyboardDidShowNotification,
                object: nil
            )
        }

        @objc private func handleKeyboardWillShow() {
            LaunchTiming.mark("keyboard.willShow")
        }

        @objc private func handleKeyboardDidShow() {
            LaunchTiming.mark("keyboard.didShow")
        }

        func emitInputReadyIfAttached() {
            guard !didEmitReady, let tv = textView, tv.window != nil else { return }
            didEmitReady = true
            if let ms = LaunchTiming.inputReadyMilliseconds() {
                tv.accessibilityValue = String(format: "launchReadyMS=%.3f", ms)
            }
            parent.onInputReady()
        }

        private func textAttributes(for palette: VoidPalette) -> [NSAttributedString.Key: Any] {
            let paragraph = NSMutableParagraphStyle()
            paragraph.lineHeightMultiple = 1.35
            let inkColor: UIColor = palette.isDark ? UIColor(hex: 0xecebf0) : UIColor(hex: 0x1d1c20)
            return [
                .font: UIFont.systemFont(ofSize: 25, weight: .medium),
                .foregroundColor: inkColor,
                .paragraphStyle: paragraph
            ]
        }

        func applyStyleIfNeeded(to tv: FocusTextView, palette: VoidPalette) {
            guard lastAppliedIsDark != palette.isDark else { return }
            lastAppliedIsDark = palette.isDark
            let inkColor: UIColor = palette.isDark ? UIColor(hex: 0xecebf0) : UIColor(hex: 0x1d1c20)
            let faintColor: UIColor = inkColor.withAlphaComponent(palette.isDark ? 0.28 : 0.30)
            tv.tintColor = inkColor
            tv.overrideUserInterfaceStyle = palette.isDark ? .dark : .light
            tv.keyboardAppearance = palette.isDark ? .dark : .light
            tv.typingAttributes = textAttributes(for: palette)
            tv.placeholderLabel.textColor = faintColor
            tv.placeholderLabel.isHidden = !tv.text.isEmpty
            tv.textColor = inkColor
        }

        func setText(_ newText: String, in tv: FocusTextView, palette: VoidPalette) {
            let attrs = textAttributes(for: palette)
            tv.attributedText = NSAttributedString(string: newText, attributes: attrs)
            tv.typingAttributes = attrs
            tv.placeholderLabel.isHidden = !newText.isEmpty
            let len = (newText as NSString).length
            tv.selectedRange = NSRange(location: len, length: 0)
        }

        func applySpeechEdit(range: NSRange, replacement: String, desiredSelection: NSRange) {
            guard let tv = textView else { return }
            let current = (tv.text ?? "") as NSString
            let safeLoc = max(0, min(range.location, current.length))
            let safeLen = max(0, min(range.length, current.length - safeLoc))
            let safeRange = NSRange(location: safeLoc, length: safeLen)

            let attrs = textAttributes(for: parent.palette)
            isUpdatingBinding = true
            defer { isUpdatingBinding = false }

            tv.textStorage.beginEditing()
            tv.textStorage.replaceCharacters(
                in: safeRange,
                with: NSAttributedString(string: replacement, attributes: attrs)
            )
            tv.textStorage.endEditing()
            tv.typingAttributes = attrs

            let updated = tv.text ?? ""
            let updatedLength = (updated as NSString).length
            let selLoc = max(0, min(desiredSelection.location, updatedLength))
            let selLen = max(0, min(desiredSelection.length, updatedLength - selLoc))
            let clampedSelection = NSRange(location: selLoc, length: selLen)
            tv.selectedRange = clampedSelection
            tv.placeholderLabel.isHidden = !updated.isEmpty

            parent.text = updated
            parent.selection = clampedSelection
        }

        func textView(
            _ textView: UITextView,
            shouldChangeTextIn range: NSRange,
            replacementText text: String
        ) -> Bool {
            parent.onUserEdit(range, text)
            return true
        }

        func textViewDidChange(_ textView: UITextView) {
            if let tv = textView as? FocusTextView {
                tv.placeholderLabel.isHidden = !textView.text.isEmpty
            }
            isUpdatingBinding = true
            parent.text = textView.text ?? ""
            parent.selection = textView.selectedRange
            isUpdatingBinding = false
        }

        func textViewDidChangeSelection(_ textView: UITextView) {
            guard !isUpdatingBinding else { return }
            let sel = textView.selectedRange
            if parent.selection != sel {
                parent.selection = sel
            }
        }
    }
}

private final class FocusTextView: UITextView {
    var onMovedToWindow: (() -> Void)?
    private var launchReadyValue: String?

    override var accessibilityValue: String? {
        get {
            if let launchReadyValue, text.isEmpty {
                return launchReadyValue
            }
            return super.accessibilityValue
        }
        set {
            launchReadyValue = newValue
        }
    }

    let placeholderLabel: UILabel = {
        let label = UILabel()
        label.text = "How are you, right now?"
        label.font = UIFont.systemFont(ofSize: 25, weight: .medium)
        label.numberOfLines = 0
        label.translatesAutoresizingMaskIntoConstraints = false
        label.isAccessibilityElement = false
        return label
    }()

    override init(frame: CGRect, textContainer: NSTextContainer?) {
        super.init(frame: frame, textContainer: textContainer)
        addSubview(placeholderLabel)
        NSLayoutConstraint.activate([
            placeholderLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 22),
            placeholderLabel.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -22),
            placeholderLabel.topAnchor.constraint(equalTo: topAnchor, constant: 12)
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { nil }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        if window != nil {
            onMovedToWindow?()
        }
    }
}
