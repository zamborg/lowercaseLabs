import SwiftUI
import UIKit

/// Screen 2: Emotion tagging pad.
/// One thumb, continuous (pleasantness, energy), live colour & preview dot,
/// optional feeling chips, async non-blocking ML suggestion, share toggle, Save.
struct TagView: View {
    let text: String
    let isEditing: Bool
    let initialPoint: PadPoint
    let initialWords: [String]
    let initialShared: Bool
    let capturedPhotos: CapturedPhotoPair?
    let onBack: () -> Void
    let onSave: (_ point: PadPoint, _ words: [String], _ isShared: Bool, _ mlSuggested: Bool) -> Void

    private let photoPreviewImages: (back: UIImage?, front: UIImage?)?

    @Environment(Engine.self) private var engine
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var point: PadPoint
    @State private var pickedWords: [String]
    @State private var isShared: Bool
    @State private var mlSuggested = false
    @State private var userInteracted = false
    @State private var lastQuadrant: PadPoint.Quadrant
    @State private var thumbPulse = false
    @State private var saveDip = false
    @State private var previewSeed: String
    @State private var haptic = UIImpactFeedbackGenerator(style: .light)

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    init(
        text: String,
        isEditing: Bool,
        initialPoint: PadPoint = .center,
        initialWords: [String] = [],
        initialShared: Bool? = nil,
        capturedPhotos: CapturedPhotoPair? = nil,
        previewSeed: String = UUID().uuidString,
        onBack: @escaping () -> Void,
        onSave: @escaping (_ point: PadPoint, _ words: [String], _ isShared: Bool, _ mlSuggested: Bool) -> Void
    ) {
        self.text = text
        self.isEditing = isEditing
        self.initialPoint = initialPoint
        self.initialWords = initialWords
        let sharedDefault = initialShared ?? VoidSettings.shareByDefault
        self.initialShared = sharedDefault
        self.capturedPhotos = capturedPhotos
        if let capturedPhotos {
            self.photoPreviewImages = (
                back: UIImage(data: capturedPhotos.backData),
                front: UIImage(data: capturedPhotos.frontData)
            )
        } else {
            self.photoPreviewImages = nil
        }
        self.onBack = onBack
        self.onSave = onSave
        _point = State(initialValue: initialPoint)
        _pickedWords = State(initialValue: initialWords)
        _isShared = State(initialValue: sharedDefault)
        _lastQuadrant = State(initialValue: initialPoint.quadrant)
        _previewSeed = State(initialValue: previewSeed)
    }

    private var trimmedSnippet: String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { return trimmed }
        return capturedPhotos != nil ? "Photo check-in" : "Just a feeling"
    }

    private var subtitleText: String {
        if isEditing {
            return "Move it if it changed."
        } else if mlSuggested {
            return "Placed from what you wrote. Nudge it if it feels off."
        } else {
            return "Drag to where you are right now."
        }
    }

    private var chipWords: [Feelings.Word] {
        let nearest = Feelings.nearest(to: point, count: 5)
        let nearestNames = Set(nearest.map(\.name))
        let extras = pickedWords.compactMap { name -> Feelings.Word? in
            guard !nearestNames.contains(name), let pos = Feelings.position(of: name) else { return nil }
            return Feelings.Word(name: name, point: pos)
        }
        return extras + nearest
    }

    var body: some View {
        GeometryReader { geo in
            let padSize = min(330, min(geo.size.height * 0.44, geo.size.width - 68))

            VStack(spacing: 0) {
                topBar

                VStack(spacing: 10) {
                    if let imgs = photoPreviewImages {
                        HStack(spacing: 16) {
                            DualPhotoCircleView(
                                backImage: imgs.back,
                                frontImage: imgs.front,
                                backLayer: nil,
                                frontLayer: nil,
                                swapped: false,
                                diameter: 64,
                                palette: palette
                            )
                            .accessibilityElement(children: .ignore)
                            .accessibilityLabel("Captured photo pair")
                            .accessibilityIdentifier("tag.photoPreview")

                            DotView(
                                stops: PadColor.stops(words: pickedWords),
                                seedID: previewSeed,
                                size: 42
                            )
                        }
                    } else {
                        DotView(
                            stops: PadColor.stops(words: pickedWords),
                            seedID: previewSeed,
                            size: 64
                        )
                    }

                    Text(subtitleText)
                        .font(.system(size: 13))
                        .foregroundStyle(palette.mute)
                        .multilineTextAlignment(.center)
                        .padding(.horizontal, 24)
                }
                .padding(.top, 4)
                .padding(.bottom, 10)

                padWithAxes(padSize: max(200, padSize))

                ScrollView(.vertical, showsIndicators: false) {
                    chipsSection
                        .padding(.top, 14)
                        .padding(.bottom, 8)
                        .padding(.horizontal, 16)
                }
                .scrollBounceBehavior(.basedOnSize)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)

                footer
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(palette.bg.ignoresSafeArea())
        }
        .task {
            haptic.prepare()
            guard !isEditing else { return }
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            guard let suggestion = await engine.suggest(for: trimmed) else { return }
            guard !Task.isCancelled, !userInteracted else { return }

            let validWords = suggestion.words.filter { Feelings.position(of: $0) != nil }
            withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                point = suggestion.point
                lastQuadrant = suggestion.point.quadrant
                pickedWords = validWords
                mlSuggested = true
            }
        }
    }

    private var topBar: some View {
        HStack(spacing: 8) {
            Button {
                onBack()
            } label: {
                Image(systemName: "chevron.left")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(palette.mute)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(VoidPressStyle.round)
            .accessibilityLabel("Back")
            .accessibilityIdentifier("tag.back")

            Text(trimmedSnippet)
                .font(.system(size: 14))
                .foregroundStyle(palette.mute)
                .lineLimit(1)
                .truncationMode(.tail)
                .frame(maxWidth: .infinity)

            Color.clear.frame(width: 44, height: 44)
        }
        .frame(height: 44)
        .padding(.horizontal, 12)
        .padding(.top, 4)
    }

    private func padWithAxes(padSize: CGFloat) -> some View {
        VStack(spacing: 6) {
            Text("high energy")
                .font(.system(size: 12))
                .foregroundStyle(palette.faint)

            HStack(spacing: 6) {
                Text("unpleasant")
                    .font(.system(size: 12))
                    .foregroundStyle(palette.faint)
                    .fixedSize()
                    .rotationEffect(.degrees(-90))
                    .frame(width: 16, height: padSize)

                padCanvas(size: padSize)

                Text("pleasant")
                    .font(.system(size: 12))
                    .foregroundStyle(palette.faint)
                    .fixedSize()
                    .rotationEffect(.degrees(90))
                    .frame(width: 16, height: padSize)
            }

            Text("low energy")
                .font(.system(size: 12))
                .foregroundStyle(palette.faint)
        }
    }

    private static let padWordFont = UIFont.systemFont(ofSize: 12, weight: .semibold)
    private static let padWordSizes: [String: CGSize] = Dictionary(
        uniqueKeysWithValues: Feelings.all.map { word in
            let size = (word.name as NSString).size(withAttributes: [.font: padWordFont])
            return (word.name, CGSize(width: ceil(size.width), height: ceil(size.height)))
        }
    )

    private struct PlacedPadWord: Identifiable {
        let word: Feelings.Word
        let position: CGPoint
        let alpha: Double
        var id: String { word.name }
    }

    private func placedPadWords(size: CGFloat, thumb: CGPoint) -> [PlacedPadWord] {
        let nearestThree = Feelings.nearest(to: point, count: 3)
        // 40pt thumb + 6pt breathing margin on every side.
        let thumbHalf: CGFloat = 26
        let thumbRect = CGRect(
            x: thumb.x - thumbHalf,
            y: thumb.y - thumbHalf,
            width: thumbHalf * 2,
            height: thumbHalf * 2
        )

        var placedRects: [CGRect] = []
        var result: [PlacedPadWord] = []

        for word in nearestThree {
            let dist = word.point.distance(to: point)
            let alpha = max(0, 1 - dist * 1.6)
            guard alpha > 0.01 else { continue }

            let measured = Self.padWordSizes[word.name] ?? CGSize(width: 60, height: 15)
            let hw = measured.width / 2 + 2
            let hh = measured.height / 2 + 2
            let minX = max(14 + hw, 42)
            let maxX = max(minX, size - minX)
            let minY = max(12 + hh, 18)
            let maxY = max(minY, size - minY)

            func clamp(_ p: CGPoint) -> CGPoint {
                CGPoint(x: max(minX, min(maxX, p.x)), y: max(minY, min(maxY, p.y)))
            }
            func rectFor(_ p: CGPoint) -> CGRect {
                CGRect(x: p.x - hw, y: p.y - hh, width: hw * 2, height: hh * 2)
            }

            let raw = CGPoint(
                x: (word.point.pleasantness + 1) / 2 * size,
                y: (1 - word.point.energy) / 2 * size
            )
            let natural = clamp(raw)

            let chosen: CGPoint
            let naturalRect = rectFor(natural)
            if !naturalRect.intersects(thumbRect) && !placedRects.contains(where: { $0.intersects(naturalRect) }) {
                chosen = natural
            } else {
                let dx = raw.x - thumb.x
                let dy = raw.y - thumb.y
                let pixelDist = hypot(dx, dy)
                let ux = pixelDist > 0.5 ? dx / pixelDist : 0
                let uy = pixelDist > 0.5 ? dy / pixelDist : -1
                let radialClearance = max(thumbHalf + hw, thumbHalf + hh) + 2

                let stepY = hh * 2 + 4
                let candidates: [CGPoint] = [
                    clamp(CGPoint(x: thumb.x + ux * radialClearance, y: thumb.y + uy * radialClearance)),
                    clamp(CGPoint(x: raw.x, y: thumb.y - thumbHalf - hh)),
                    clamp(CGPoint(x: raw.x, y: thumb.y + thumbHalf + hh)),
                    clamp(CGPoint(x: thumb.x - thumbHalf - hw, y: raw.y)),
                    clamp(CGPoint(x: thumb.x + thumbHalf + hw, y: raw.y)),
                    clamp(CGPoint(x: thumb.x - thumbHalf - hw, y: thumb.y - thumbHalf - hh)),
                    clamp(CGPoint(x: thumb.x + thumbHalf + hw, y: thumb.y - thumbHalf - hh)),
                    clamp(CGPoint(x: thumb.x - thumbHalf - hw, y: thumb.y + thumbHalf + hh)),
                    clamp(CGPoint(x: thumb.x + thumbHalf + hw, y: thumb.y + thumbHalf + hh)),
                    clamp(CGPoint(x: raw.x, y: thumb.y - thumbHalf - hh - stepY)),
                    clamp(CGPoint(x: raw.x, y: thumb.y + thumbHalf + hh + stepY)),
                    clamp(CGPoint(x: thumb.x - thumbHalf - hw, y: thumb.y - stepY)),
                    clamp(CGPoint(x: thumb.x - thumbHalf - hw, y: thumb.y + stepY)),
                    clamp(CGPoint(x: thumb.x + thumbHalf + hw, y: thumb.y - stepY)),
                    clamp(CGPoint(x: thumb.x + thumbHalf + hw, y: thumb.y + stepY)),
                ]

                let clearThumb = candidates.filter { !rectFor($0).intersects(thumbRect) }
                let clearAll = clearThumb.filter { candidate in
                    let r = rectFor(candidate)
                    return !placedRects.contains(where: { $0.intersects(r) })
                }
                let pool = clearAll.isEmpty ? clearThumb : clearAll
                chosen = pool.min { a, b in
                    hypot(a.x - raw.x, a.y - raw.y) < hypot(b.x - raw.x, b.y - raw.y)
                } ?? natural
            }

            placedRects.append(rectFor(chosen))
            result.append(PlacedPadWord(word: word, position: chosen, alpha: alpha))
        }

        return result
    }

    private func padCanvas(size: CGFloat) -> some View {
        let thumbX = (point.pleasantness + 1) / 2 * size
        let thumbY = (1 - point.energy) / 2 * size
        let placedWords = placedPadWords(size: size, thumb: CGPoint(x: thumbX, y: thumbY))

        return ZStack {
            PadBackgroundView(cornerRadius: 32)

            // 3 nearest vocabulary words drawn at their own positions on the pad,
            // nudged clear of the 40pt thumb circle and pad edges so words stay legible.
            ForEach(placedWords) { item in
                Text(item.word.name)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(palette.chipDarkInk.opacity(0.78 * item.alpha))
                    .position(item.position)
                    .allowsHitTesting(false)
            }

            // Thumb: 40pt circle, 3pt white border, filled with live colour.
            Circle()
                .fill(PadColor.color(point))
                .overlay(
                    Circle()
                        .strokeBorder(Color.white, lineWidth: 3)
                )
                .frame(width: 40, height: 40)
                .scaleEffect(thumbPulse && !reduceMotion ? 1.2 : 1.0)
                .position(x: thumbX, y: thumbY)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Feeling position")
                .accessibilityValue(String(format: "%.2f, %.2f", point.pleasantness, point.energy))
                .accessibilityIdentifier("tag.thumb")
                .allowsHitTesting(false)
        }
        .frame(width: size, height: size)
        .contentShape(RoundedRectangle(cornerRadius: 32, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("tag.pad")
        .gesture(
            DragGesture(minimumDistance: 0, coordinateSpace: .local)
                .onChanged { value in
                    userInteracted = true
                    let p = (Double(value.location.x / size) * 2 - 1).clamped()
                    let e = (1 - Double(value.location.y / size) * 2).clamped()
                    let next = PadPoint(pleasantness: p, energy: e)
                    point = next

                    let nextQuad = next.quadrant
                    if nextQuad != lastQuadrant {
                        lastQuadrant = nextQuad
                        haptic.impactOccurred()
                        haptic.prepare()
                        if !reduceMotion {
                            withAnimation(.easeOut(duration: 0.08)) {
                                thumbPulse = true
                            }
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.08) {
                                withAnimation(.easeOut(duration: 0.08)) {
                                    thumbPulse = false
                                }
                            }
                        }
                    }
                }
        )
    }

    private var chipsSection: some View {
        FlowLayout(spacing: 8, alignment: .center) {
            ForEach(chipWords, id: \.name) { word in
                let isPicked = pickedWords.contains(word.name)
                Button {
                    userInteracted = true
                    withAnimation(VoidMotion.quick(reduceMotion: reduceMotion)) {
                        if let idx = pickedWords.firstIndex(of: word.name) {
                            pickedWords.remove(at: idx)
                        } else {
                            pickedWords.append(word.name)
                        }
                    }
                } label: {
                    Text(word.name)
                        .font(.system(size: 15, weight: isPicked ? .semibold : .regular))
                        .foregroundStyle(isPicked ? palette.chipDarkInk : palette.ink)
                        .padding(.horizontal, 16)
                        .frame(height: 38)
                        .background(
                            isPicked ? PadColor.color(word.point) : palette.soft,
                            in: RoundedRectangle(cornerRadius: 19, style: .continuous)
                        )
                }
                .buttonStyle(VoidPressStyle.pill)
                .accessibilityIdentifier("tag.word.\(word.name)")
                .accessibilityAddTraits(isPicked ? .isSelected : [])
            }
        }
    }

    private var footer: some View {
        VStack(spacing: 14) {
            HStack {
                Text("Share this dot with friends")
                    .font(.system(size: 15))
                    .foregroundStyle(palette.ink)
                Spacer()
                Toggle("Share this dot with friends", isOn: $isShared)
                    .labelsHidden()
                    .tint(palette.mute)
                    .accessibilityIdentifier("tag.share")
            }
            .padding(.horizontal, 4)

            Button {
                haptic.impactOccurred()
                if !reduceMotion {
                    withAnimation(.easeOut(duration: 0.07)) {
                        saveDip = true
                    }
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.07) {
                        saveDip = false
                        onSave(point, pickedWords, isShared, mlSuggested)
                    }
                } else {
                    onSave(point, pickedWords, isShared, mlSuggested)
                }
            } label: {
                Text("Save")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(palette.bg)
                    .frame(maxWidth: .infinity)
                    .frame(height: 56)
                    .background(palette.ink, in: RoundedRectangle(cornerRadius: 28, style: .continuous))
            }
            .buttonStyle(VoidPressStyle.savePill)
            .scaleEffect(saveDip ? 0.95 : 1.0)
            .accessibilityIdentifier("tag.save")
        }
        .padding(.horizontal, 20)
        .padding(.bottom, 16)
    }
}
