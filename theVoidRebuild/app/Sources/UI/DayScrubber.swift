import SwiftUI
import UIKit

/// Holds scroll progress in an isolated @Observable box so scrolling updates ONLY the scrubber knob
/// and never invalidates visible timeline day rows during 2,000-dot scrolling.
@MainActor
@Observable
final class ScrubberState {
    /// 0 = top (oldest), 1 = bottom (newest)
    var progress: CGFloat = 1
    var isDragging: Bool = false
    var maxOffsetY: CGFloat = 0
}

/// Right-edge timeline scrubber with day bubble (PROTOTYPE.md Screen 3).
struct DayScrubber: View {
    let dayIDs: [Date]
    let dayLabels: [String]
    let state: ScrubberState
    let palette: VoidPalette
    let onScrub: (_ fraction: CGFloat, _ dayID: Date) -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var activeIndex: Int?
    @State private var selectionFeedback = UISelectionFeedbackGenerator()

    private var knobHeight: CGFloat { state.isDragging ? 40 : 30 }

    var body: some View {
        if state.maxOffsetY > 24 {
            GeometryReader { geo in
                let height = max(1, geo.size.height)
                let travel = max(1, height - knobHeight)
                let clampedProgress = max(0, min(1, state.progress))
                let knobCenterY = knobHeight / 2 + clampedProgress * travel

                ZStack(alignment: .trailing) {
                    // 3pt track
                    Capsule()
                        .fill(palette.soft2)
                        .frame(width: 3)
                        .padding(.trailing, 8)

                    // Knob: 11x30 (radius 6) mute -> 11x40 ink while dragging
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(state.isDragging ? palette.ink : palette.mute)
                        .frame(width: 11, height: knobHeight)
                        .position(x: geo.size.width - 9.5, y: knobCenterY)
                        .animation(VoidMotion.quick(reduceMotion: reduceMotion), value: state.isDragging)

                    // Day bubble while dragging
                    if state.isDragging, let idx = activeIndex, dayLabels.indices.contains(idx) {
                        Text(dayLabels[idx])
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(palette.bg)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(palette.ink, in: Capsule())
                            .fixedSize()
                            .position(
                                x: geo.size.width - 78,
                                y: max(20, min(height - 20, knobCenterY))
                            )
                            .allowsHitTesting(false)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0, coordinateSpace: .local)
                        .onChanged { value in
                            guard !dayIDs.isEmpty else { return }
                            if !state.isDragging {
                                state.isDragging = true
                                selectionFeedback.prepare()
                            }
                            let frac = max(0, min(1, value.location.y / height))
                            state.progress = frac
                            let idx = Int((frac * CGFloat(dayIDs.count - 1)).rounded())
                            let safeIdx = max(0, min(dayIDs.count - 1, idx))
                            if activeIndex != safeIdx {
                                activeIndex = safeIdx
                                selectionFeedback.selectionChanged()
                            }
                            onScrub(frac, dayIDs[safeIdx])
                        }
                        .onEnded { _ in
                            state.isDragging = false
                            activeIndex = nil
                        }
                )
            }
            .frame(width: 30)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Timeline scrubber")
            .accessibilityIdentifier("timeline.scrubber")
        }
    }
}
