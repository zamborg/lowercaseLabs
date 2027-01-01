import SwiftData
import SwiftUI

/// Top-level coordinator across Input, Tag, and Timeline, plus Detail and Settings sheets.
/// Real launches always open Input directly; `-openTimeline` opens Timeline for tests/screenshots.
struct RootView: View {
    private enum Screen: Equatable {
        case input
        case camera(fromTimeline: Bool)
        case tag(fromCamera: Bool)
        case timeline
    }

    private struct SelectedFriendDot: Identifiable {
        let dot: FriendDot
        let displayName: String
        var id: String { dot.id }
    }

    @Environment(Engine.self) private var engine
    @Environment(\.modelContext) private var modelContext
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var screen: Screen = ProcessInfo.processInfo.arguments.contains("-openTimeline") ? .timeline : .input
    @State private var draftText: String = ""
    @State private var capturedPhotos: CapturedPhotoPair?
    @State private var isSavingPhoto = false
    @State private var editingCheckIn: CheckIn?
    @State private var inputFocusNonce: Int = 0
    @State private var startsDictation = false
    @State private var newlySavedID: UUID?
    @State private var timelineRevision: Int = 0
    @State private var warmedClassifier = false

    // Sheets
    @State private var selectedCheckIn: CheckIn?
    @State private var selectedFriendDot: SelectedFriendDot?
    @State private var showSettings = false

    // Undoable delete (4-second window before committing to SwiftData + engine.didDelete)
    @State private var pendingDeleteCheckIn: CheckIn?
    @State private var pendingDeleteTask: Task<Void, Never>?

    private var pendingDeleteIDs: Set<UUID> {
        if let id = pendingDeleteCheckIn?.id { return [id] }
        return []
    }

    var body: some View {
        Group {
            switch screen {
            case .input:
                InputView(
                    text: $draftText,
                    isEditing: editingCheckIn != nil,
                    focusNonce: inputFocusNonce,
                    autoFocus: editingCheckIn != nil,
                    startsDictation: startsDictation,
                    capturedPhotos: capturedPhotos,
                    onInputReady: {
                        startsDictation = false
                        warmClassifierIfNeeded()
                    },
                    onOpenCamera: {
                        warmClassifierIfNeeded()
                        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                            screen = .camera(fromTimeline: false)
                        }
                    },
                    onDone: {
                        warmClassifierIfNeeded()
                        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                            screen = .tag(fromCamera: false)
                        }
                    },
                    onOpenTimeline: {
                        editingCheckIn = nil
                        capturedPhotos = nil
                        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                            screen = .timeline
                        }
                    }
                )
            case let .camera(fromTimeline):
                PhotoCaptureView(
                    controller: makePhotoCaptureController(),
                    caption: draftText,
                    onClose: {
                        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                            screen = fromTimeline ? .timeline : .input
                        }
                    },
                    onKeep: { pair in
                        let returnsToComposer = fromTimeline || capturedPhotos != nil
                        capturedPhotos = pair
                        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                            screen = returnsToComposer ? .input : .tag(fromCamera: true)
                        }
                    }
                )
            case let .tag(fromCamera):
                TagView(
                    text: draftText,
                    isEditing: editingCheckIn != nil,
                    initialPoint: editingCheckIn?.point ?? .center,
                    initialWords: editingCheckIn?.words ?? [],
                    initialShared: editingCheckIn?.isShared,
                    capturedPhotos: capturedPhotos,
                    onBack: {
                        if fromCamera {
                            capturedPhotos = nil
                            withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                                screen = .camera(fromTimeline: false)
                            }
                        } else {
                            inputFocusNonce += 1
                            withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                                screen = .input
                            }
                        }
                    },
                    onSave: { point, words, isShared, mlSuggested in
                        commitSave(point: point, words: words, isShared: isShared, mlSuggested: mlSuggested)
                    }
                )
            case .timeline:
                TimelineView(
                    newlySavedID: newlySavedID,
                    timelineRevision: timelineRevision,
                    pendingDeleteIDs: pendingDeleteIDs,
                    undoToastVisible: pendingDeleteCheckIn != nil,
                    onUndoDelete: undoPendingDelete,
                    onNewCheckIn: openFreshInput,
                    onOpenCamera: openFreshCamera,
                    onDictate: openFreshDictation,
                    onSelectCheckIn: { checkIn in
                        selectedCheckIn = checkIn
                    },
                    onSelectFriendDot: { dot, name in
                        selectedFriendDot = SelectedFriendDot(dot: dot, displayName: name)
                    },
                    onOpenSettings: {
                        showSettings = true
                    }
                )
            }
        }
        .sheet(item: $selectedCheckIn) { checkIn in
            if checkIn.hasPhotos {
                PhotoDetailSheet(
                    checkIn: checkIn,
                    onDelete: {
                        selectedCheckIn = nil
                        scheduleDelete(checkIn)
                    }
                )
            } else {
                CheckInDetailSheet(
                    checkIn: checkIn,
                    onEdit: {
                        selectedCheckIn = nil
                        startEditing(checkIn)
                    },
                    onDelete: {
                        selectedCheckIn = nil
                        scheduleDelete(checkIn)
                    }
                )
            }
        }
        .sheet(item: $selectedFriendDot) { item in
            FriendDotDetailSheet(dot: item.dot, displayName: item.displayName)
        }
        .sheet(isPresented: $showSettings) {
            SettingsSheet()
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background {
                commitPendingDeleteNow()
            }
        }
    }

    private func makePhotoCaptureController() -> PhotoCaptureController {
        if ProcessInfo.processInfo.arguments.contains("-cameraDenied") {
            return PhotoCaptureController(
                source: LivePhotoCaptureSource(),
                authorization: { .denied },
                supportsMultiCam: { true }
            )
        }
        if ProcessInfo.processInfo.arguments.contains("-cameraUnsupported") {
            return PhotoCaptureController(
                source: LivePhotoCaptureSource(),
                authorization: { .authorized },
                supportsMultiCam: { false }
            )
        }
        return PhotoCaptureController()
    }

    private func warmClassifierIfNeeded() {
        guard !warmedClassifier else { return }
        warmedClassifier = true
        engine.warmUpClassifier()
    }

    // MARK: - Navigation Actions

    private func resetDraft() {
        editingCheckIn = nil
        capturedPhotos = nil
        draftText = ""
        inputFocusNonce += 1
        startsDictation = false
    }

    /// Opens a fresh, empty, unfocused check-in input (calm launch; never pre-filled or an edit draft).
    private func openFreshInput() {
        resetDraft()
        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
            screen = .input
        }
    }

    private func openFreshCamera() {
        resetDraft()
        warmClassifierIfNeeded()
        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
            screen = .camera(fromTimeline: true)
        }
    }

    private func openFreshDictation() {
        resetDraft()
        startsDictation = true
        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
            screen = .input
        }
    }

    private func startEditing(_ checkIn: CheckIn) {
        editingCheckIn = checkIn
        capturedPhotos = nil
        draftText = checkIn.text
        inputFocusNonce += 1
        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
            screen = .input
        }
    }

    private func commitSave(point: PadPoint, words: [String], isShared: Bool, mlSuggested: Bool) {
        if let pair = capturedPhotos, editingCheckIn == nil {
            guard !isSavingPhoto else { return }
            isSavingPhoto = true
            let textToSave = draftText
            Task { @MainActor in
                defer { isSavingPhoto = false }
                let prepared = try? await CheckInPhotos.prepare(pair)
                let checkIn = CheckIn(
                    text: textToSave,
                    energy: point.energy,
                    pleasantness: point.pleasantness,
                    words: words,
                    isShared: isShared,
                    mlSuggested: mlSuggested
                )
                if let prepared {
                    checkIn.attachPhotos(prepared)
                }
                modelContext.insert(checkIn)
                try? modelContext.save()
                engine.didSave(checkIn)

                newlySavedID = checkIn.id
                editingCheckIn = nil
                capturedPhotos = nil
                draftText = ""
                timelineRevision += 1
                withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                    screen = .timeline
                }
            }
            return
        }

        let saved: CheckIn
        if let existing = editingCheckIn {
            existing.text = draftText
            existing.pleasantness = point.pleasantness.clamped()
            existing.energy = point.energy.clamped()
            existing.words = words
            existing.isShared = isShared
            saved = existing
        } else {
            let checkIn = CheckIn(
                text: draftText,
                energy: point.energy,
                pleasantness: point.pleasantness,
                words: words,
                isShared: isShared,
                mlSuggested: mlSuggested
            )
            modelContext.insert(checkIn)
            saved = checkIn
        }
        try? modelContext.save()
        engine.didSave(saved)

        newlySavedID = saved.id
        editingCheckIn = nil
        capturedPhotos = nil
        draftText = ""
        timelineRevision += 1
        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
            screen = .timeline
        }
    }

    // MARK: - Delete with 4-second Undo Window

    private func scheduleDelete(_ checkIn: CheckIn) {
        // Commit any earlier pending delete before starting a new undo window.
        commitPendingDeleteNow()

        pendingDeleteCheckIn = checkIn
        pendingDeleteTask = Task {
            try? await Task.sleep(for: .seconds(4))
            guard !Task.isCancelled else { return }
            commitPendingDeleteNow()
        }
    }

    private func undoPendingDelete() {
        pendingDeleteTask?.cancel()
        pendingDeleteTask = nil
        pendingDeleteCheckIn = nil
    }

    private func commitPendingDeleteNow() {
        pendingDeleteTask?.cancel()
        pendingDeleteTask = nil
        guard let target = pendingDeleteCheckIn else { return }
        let deletedID = target.id
        pendingDeleteCheckIn = nil
        modelContext.delete(target)
        try? modelContext.save()
        PhotoThumbnailCache.shared.remove(id: deletedID)
        engine.didDelete(id: deletedID)
        timelineRevision += 1
    }
}
