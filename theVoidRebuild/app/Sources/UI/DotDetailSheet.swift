import SwiftUI

/// Sheet showing one of the user's own check-ins with Edit and Delete (undo) actions.
struct CheckInDetailSheet: View {
    let checkIn: CheckIn
    let onEdit: () -> Void
    let onDelete: () -> Void

    @Environment(\.colorScheme) private var colorScheme

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    private var trimmedText: String {
        checkIn.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        VStack(spacing: 0) {
            SheetGrabber(palette: palette)

            ScrollView(.vertical, showsIndicators: false) {
                VStack(spacing: 18) {
                    DotView(
                        stops: PadColor.stops(words: checkIn.words),
                        seedID: checkIn.id.uuidString,
                        size: 84
                    )
                    .padding(.top, 8)

                    VStack(spacing: 4) {
                        Text(VoidDates.detailTimestamp(checkIn.createdAt))
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundStyle(palette.ink)

                        Text(checkIn.isShared ? "Shared with friends" : "Private, stays on this phone")
                            .font(.system(size: 13))
                            .foregroundStyle(palette.mute)
                    }

                    if trimmedText.isEmpty {
                        Text("No words, just a feeling.")
                            .font(.system(size: 19))
                            .foregroundStyle(palette.mute)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 24)
                            .padding(.top, 4)
                    } else {
                        Text(trimmedText)
                            .font(.system(size: 19))
                            .foregroundStyle(palette.ink)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 24)
                            .padding(.top, 4)
                    }

                    if !checkIn.words.isEmpty {
                        FlowLayout(spacing: 8, alignment: .center) {
                            ForEach(checkIn.words, id: \.self) { word in
                                let bg = Feelings.position(of: word).map(PadColor.color) ?? palette.soft2
                                Text(word)
                                    .font(.system(size: 14, weight: .semibold))
                                    .foregroundStyle(palette.chipDarkInk)
                                    .padding(.horizontal, 14)
                                    .frame(height: 34)
                                    .background(bg, in: RoundedRectangle(cornerRadius: 17, style: .continuous))
                            }
                        }
                        .padding(.horizontal, 20)
                    }

                    miniPad(point: checkIn.point)
                        .padding(.top, 4)
                }
                .frame(maxWidth: .infinity)
                .padding(.bottom, 20)
            }

            HStack(spacing: 12) {
                Button {
                    onEdit()
                } label: {
                    Text("Edit")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(palette.ink)
                        .frame(maxWidth: .infinity)
                        .frame(height: 50)
                        .background(palette.soft2, in: RoundedRectangle(cornerRadius: 25, style: .continuous))
                }
                .buttonStyle(VoidPressStyle.pill)
                .accessibilityIdentifier("detail.edit")

                Button {
                    onDelete()
                } label: {
                    Text("Delete")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(palette.danger)
                        .frame(maxWidth: .infinity)
                        .frame(height: 50)
                        .background(palette.soft, in: RoundedRectangle(cornerRadius: 25, style: .continuous))
                }
                .buttonStyle(VoidPressStyle.pill)
                .accessibilityIdentifier("detail.delete")
            }
            .padding(.horizontal, 20)
            .padding(.top, 10)
            .padding(.bottom, 18)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.bg.ignoresSafeArea())
        .presentationDetents([.fraction(0.72), .large])
        .presentationCornerRadius(30)
        .presentationDragIndicator(.hidden)
    }

    private func miniPad(point: PadPoint) -> some View {
        let size: CGFloat = 120
        let x = (point.pleasantness + 1) / 2 * size
        let y = (1 - point.energy) / 2 * size

        return ZStack {
            PadBackgroundView(cornerRadius: 20)

            Circle()
                .fill(PadColor.color(point))
                .overlay(
                    Circle()
                        .strokeBorder(Color.white, lineWidth: 2)
                )
                .frame(width: 16, height: 16)
                .position(x: x, y: y)
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

/// Sheet showing one of the user's own photo check-ins (prototype `openPhoto`):
/// both full photos as circles (tap small circle to swap), time, shared/private, optional text, Delete.
struct PhotoDetailSheet: View {
    let checkIn: CheckIn
    let onDelete: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var swapped = false

    private let backImage: UIImage?
    private let frontImage: UIImage?

    init(checkIn: CheckIn, onDelete: @escaping () -> Void) {
        self.checkIn = checkIn
        self.onDelete = onDelete
        self.backImage = checkIn.backPhotoData.flatMap(UIImage.init(data:))
        self.frontImage = checkIn.frontPhotoData.flatMap(UIImage.init(data:))
    }

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    private var trimmedText: String {
        checkIn.text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        VStack(spacing: 0) {
            SheetGrabber(palette: palette)

            ScrollView(.vertical, showsIndicators: false) {
                VStack(spacing: 18) {
                    DualPhotoCircleView(
                        backImage: backImage,
                        frontImage: frontImage,
                        backLayer: nil,
                        frontLayer: nil,
                        swapped: swapped,
                        diameter: 280,
                        palette: palette,
                        showPlaceholderIcon: true,
                        swapIdentifier: "photoDetail.swap",
                        compositeIdentifier: "photoDetail.composite",
                        onSwap: {
                            withAnimation(VoidMotion.quick(reduceMotion: reduceMotion)) {
                                swapped.toggle()
                            }
                        }
                    )
                    .padding(.top, 12)

                    VStack(spacing: 4) {
                        Text(VoidDates.detailTimestamp(checkIn.createdAt))
                            .font(.system(size: 17, weight: .semibold))
                            .foregroundStyle(palette.ink)

                        Text(checkIn.isShared ? "Shared with friends" : "Private, stays on this phone")
                            .font(.system(size: 13))
                            .foregroundStyle(palette.mute)
                    }

                    if trimmedText.isEmpty {
                        Text("No words, just the moment.")
                            .font(.system(size: 19))
                            .foregroundStyle(palette.mute)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 24)
                            .padding(.top, 2)
                    } else {
                        Text(trimmedText)
                            .font(.system(size: 19))
                            .foregroundStyle(palette.ink)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 24)
                            .padding(.top, 2)
                    }

                    if !checkIn.words.isEmpty {
                        FlowLayout(spacing: 8, alignment: .center) {
                            ForEach(checkIn.words, id: \.self) { word in
                                let bg = Feelings.position(of: word).map(PadColor.color) ?? palette.soft2
                                Text(word)
                                    .font(.system(size: 14, weight: .semibold))
                                    .foregroundStyle(palette.chipDarkInk)
                                    .padding(.horizontal, 14)
                                    .frame(height: 34)
                                    .background(bg, in: RoundedRectangle(cornerRadius: 17, style: .continuous))
                            }
                        }
                        .padding(.horizontal, 20)
                    }
                }
                .frame(maxWidth: .infinity)
                .padding(.bottom, 20)
            }

            Button {
                onDelete()
            } label: {
                Text("Delete")
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(palette.danger)
                    .frame(maxWidth: .infinity)
                    .frame(height: 50)
                    .background(palette.soft, in: RoundedRectangle(cornerRadius: 25, style: .continuous))
            }
            .buttonStyle(VoidPressStyle.pill)
            .accessibilityIdentifier("detail.delete")
            .padding(.horizontal, 20)
            .padding(.top, 10)
            .padding(.bottom, 18)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.bg.ignoresSafeArea())
        .presentationDetents([.fraction(0.82), .large])
        .presentationCornerRadius(30)
        .presentationDragIndicator(.hidden)
    }
}

/// Short sheet for a friend's dot: colour, name, approximate hour ONLY.
struct FriendDotDetailSheet: View {
    let dot: FriendDot
    let displayName: String

    @Environment(\.colorScheme) private var colorScheme

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    var body: some View {
        VStack(spacing: 0) {
            SheetGrabber(palette: palette)

            Spacer(minLength: 8)

            VStack(spacing: 14) {
                DotView(stops: dot.colors, seedID: dot.id, size: 84)

                VStack(spacing: 4) {
                    Text(displayName)
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundStyle(palette.ink)

                    Text(VoidDates.friendHourTimestamp(dot.hour))
                        .font(.system(size: 15))
                        .foregroundStyle(palette.mute)
                }

                Text("Friends share dots only. No words, text or exact times.")
                    .font(.system(size: 13))
                    .foregroundStyle(palette.faint)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 36)
                    .padding(.top, 6)
            }

            Spacer(minLength: 16)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(palette.bg.ignoresSafeArea())
        .presentationDetents([.height(310)])
        .presentationCornerRadius(30)
        .presentationDragIndicator(.hidden)
    }
}

struct SheetGrabber: View {
    let palette: VoidPalette

    var body: some View {
        Capsule()
            .fill(palette.faint)
            .frame(width: 38, height: 5)
            .padding(.top, 10)
            .padding(.bottom, 12)
            .accessibilityHidden(true)
    }
}
