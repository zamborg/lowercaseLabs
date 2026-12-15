import SwiftData
import SwiftUI

/// Top-level coordinator across Input, Tag, and Timeline, plus Detail and Settings sheets.
/// Real launches always open Input directly; `-openTimeline` opens Timeline for tests/screenshots.
struct RootView: View {
    private enum Screen: Equatable {
        case input
        case tag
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
    @State private var editingCheckIn: CheckIn?
    @State private var inputFocusNonce: Int = 0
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
                    onInputReady: warmClassifierIfNeeded,
                    onDone: {
                        warmClassifierIfNeeded()
                        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                            screen = .tag
                        }
                    },
                    onOpenTimeline: {
                        editingCheckIn = nil
                        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                            screen = .timeline
                        }
                    }
                )
            case .tag:
                TagView(
                    text: draftText,
                    isEditing: editingCheckIn != nil,
                    initialPoint: editingCheckIn?.point ?? .center,
                    initialWords: editingCheckIn?.words ?? [],
                    initialShared: editingCheckIn?.isShared,
                    onBack: {
                        inputFocusNonce += 1
                        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                            screen = .input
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

    private func warmClassifierIfNeeded() {
        guard !warmedClassifier else { return }
        warmedClassifier = true
        engine.warmUpClassifier()
    }

    // MARK: - Navigation Actions

    /// Opens a fresh, empty, unfocused check-in input (calm launch; never pre-filled or an edit draft).
    private func openFreshInput() {
        editingCheckIn = nil
        draftText = ""
        inputFocusNonce += 1
        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
            screen = .input
        }
    }

    private func startEditing(_ checkIn: CheckIn) {
        editingCheckIn = checkIn
        draftText = checkIn.text
        inputFocusNonce += 1
        withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
            screen = .input
        }
    }

    private func commitSave(point: PadPoint, words: [String], isShared: Bool, mlSuggested: Bool) {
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
        engine.didDelete(id: deletedID)
        timelineRevision += 1
    }
}
