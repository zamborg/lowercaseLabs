import SwiftData
import SwiftUI

/// Top-level coordinator across the three primary screens: Input, Tag, and Timeline.
/// Launches directly into Input (unless `-openTimeline` is passed for screenshots/perf).
struct RootView: View {
    private enum Screen: Equatable {
        case input
        case tag
        case timeline
    }

    @Environment(Engine.self) private var engine
    @Environment(\.modelContext) private var modelContext
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var screen: Screen = ProcessInfo.processInfo.arguments.contains("-openTimeline") ? .timeline : .input
    @State private var draftText: String = ""
    @State private var editingCheckIn: CheckIn?
    @State private var inputFocusNonce: Int = 0
    @State private var newlySavedID: UUID?
    @State private var timelineRevision: Int = 0
    @State private var warmedClassifier = false

    var body: some View {
        Group {
            switch screen {
            case .input:
                InputView(
                    text: $draftText,
                    isEditing: editingCheckIn != nil,
                    focusNonce: inputFocusNonce,
                    onDone: {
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
                TimelinePlaceholderView(
                    newlySavedID: newlySavedID,
                    onNewCheckIn: openFreshInput
                )
            }
        }
        .task {
            // Warm up classifier strictly AFTER the first frame so launch-to-type stays < 400 ms.
            guard !warmedClassifier else { return }
            warmedClassifier = true
            await Task.yield()
            engine.warmUpClassifier()
        }
    }

    private func openFreshInput() {
        editingCheckIn = nil
        draftText = ""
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
}

/// Temporary minimal placeholder replaced in Slice 2 by the full TimelineView.
private struct TimelinePlaceholderView: View {
    let newlySavedID: UUID?
    let onNewCheckIn: () -> Void
    @Environment(\.colorScheme) private var colorScheme
    @Query(sort: \CheckIn.createdAt, order: .forward) private var checkIns: [CheckIn]

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    var body: some View {
        ZStack(alignment: .bottom) {
            ScrollView {
                LazyVStack(spacing: 12) {
                    ForEach(checkIns, id: \.id) { c in
                        DotView(stops: c.dotColors, seedID: c.id.uuidString, size: 28)
                            .accessibilityIdentifier("dot.\(c.id.uuidString)")
                    }
                }
                .padding(.vertical, 24)
            }
            .accessibilityIdentifier("timeline.scroll")

            Button(action: onNewCheckIn) {
                Image(systemName: "plus")
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(palette.bg)
                    .frame(width: 66, height: 66)
                    .background(palette.ink, in: Circle())
            }
            .buttonStyle(VoidPressStyle.round)
            .accessibilityIdentifier("timeline.new")
            .padding(.bottom, 20)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.bg.ignoresSafeArea())
    }
}
