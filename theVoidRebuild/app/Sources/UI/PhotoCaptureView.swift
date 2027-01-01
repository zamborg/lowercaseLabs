import AVFoundation
import SwiftUI
import UIKit

/// Reusable circular dual-camera / dual-photo composite matching prototype `.comp.circles`:
/// big circle for the main camera/photo, overlapping 38% small circle top-left with a crisp
/// `palette.bg` halo. Tapping the small circle swaps the two when `onSwap` is provided.
struct DualPhotoCircleView: View {
    let backImage: UIImage?
    let frontImage: UIImage?
    let backLayer: AVCaptureVideoPreviewLayer?
    let frontLayer: AVCaptureVideoPreviewLayer?
    let swapped: Bool
    let diameter: CGFloat
    let palette: VoidPalette
    var isLoading: Bool = false
    var showPlaceholderIcon: Bool = false
    var swapIdentifier: String? = nil
    var compositeIdentifier: String? = nil
    var onSwap: (() -> Void)? = nil
    var onRearMagnify: ((CGFloat) -> Void)? = nil
    var onRearMagnifyEnded: (() -> Void)? = nil

    private var rearMagnify: some Gesture {
        MagnifyGesture()
            .onChanged { onRearMagnify?($0.magnification) }
            .onEnded { _ in onRearMagnifyEnded?() }
    }

    private var smallSize: CGFloat { diameter * 0.38 }
    private var ringWidth: CGFloat { diameter >= 160 ? 4 : 2 }
    private var insetOffset: CGFloat { -(diameter * 0.03 + ringWidth) }

    private var mainLayer: AVCaptureVideoPreviewLayer? { swapped ? frontLayer : backLayer }
    private var insetLayer: AVCaptureVideoPreviewLayer? { swapped ? backLayer : frontLayer }
    private var mainImage: UIImage? { swapped ? frontImage : backImage }
    private var insetImage: UIImage? { swapped ? backImage : frontImage }

    var body: some View {
        let content = ZStack(alignment: .topLeading) {
            circleSlot(layer: mainLayer, image: mainImage, size: diameter, showIndicator: true)
                .gesture(rearMagnify, including: !swapped && onRearMagnify != nil ? .all : .none)

            smallCircleView
                .offset(x: insetOffset, y: insetOffset)
        }
        .frame(width: diameter, height: diameter)

        if let compositeIdentifier {
            content
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier(compositeIdentifier)
        } else {
            content
        }
    }

    @ViewBuilder
    private var smallCircleView: some View {
        let badge = circleSlot(layer: insetLayer, image: insetImage, size: smallSize, showIndicator: false)
            .padding(ringWidth)
            .background(palette.bg, in: Circle())

        if let onSwap {
            Button(action: onSwap) {
                badge
            }
            .buttonStyle(SmallCircleSwapStyle())
            .accessibilityLabel("Swap photos")
            .accessibilityValue(swapped ? "swapped" : "default")
            .accessibilityIdentifier(swapIdentifier ?? "photo.swap")
            .simultaneousGesture(rearMagnify, including: swapped && onRearMagnify != nil ? .all : .subviews)
        } else {
            badge
        }
    }

    @ViewBuilder
    private func circleSlot(
        layer: AVCaptureVideoPreviewLayer?,
        image: UIImage?,
        size: CGFloat,
        showIndicator: Bool
    ) -> some View {
        ZStack {
            Circle().fill(palette.soft2)

            if let layer {
                PhotoCameraPreview(layer: layer)
                    .id(ObjectIdentifier(layer))
                    .frame(width: size, height: size)
            } else if let image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
                    .frame(width: size, height: size)
            } else if showIndicator && isLoading {
                ProgressView()
                    .tint(palette.mute)
            } else if showIndicator && showPlaceholderIcon {
                Image(systemName: "camera")
                    .font(.system(size: max(20, size * 0.14), weight: .regular))
                    .foregroundStyle(palette.faint)
            }
        }
        .frame(width: size, height: size)
        .clipShape(Circle())
    }
}

private struct SmallCircleSwapStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.92 : 1.0)
            .animation(.easeOut(duration: 0.16), value: configuration.isPressed)
    }
}

/// Dual-camera circular capture screen (VOID-FIX3, prototype `#s-cam` `.comp.circles`).
/// Live preview (or `-photoFixtures` pair) -> shutter -> Retake / Keep -> Tag screen.
struct PhotoCaptureView: View {
    let caption: String
    let autoStart: Bool
    let onClose: () -> Void
    let onKeep: (_ pair: CapturedPhotoPair) -> Void
    let onOpenSettings: () -> Void

    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var controller: PhotoCaptureController
    @State private var swapped = false
    @State private var pinchStartZoom: CGFloat?
    @State private var cachedBackImage: UIImage?
    @State private var cachedFrontImage: UIImage?
    @State private var cachedPair: CapturedPhotoPair?
    @State private var flashOpacity: Double = 0
    @State private var snapDip = false
    @State private var haptic = UIImpactFeedbackGenerator(style: .medium)

    init(
        controller: PhotoCaptureController = PhotoCaptureController(),
        caption: String = "",
        autoStart: Bool = true,
        onClose: @escaping () -> Void,
        onKeep: @escaping (_ pair: CapturedPhotoPair) -> Void,
        onOpenSettings: @escaping () -> Void = {
            if let url = URL(string: UIApplication.openSettingsURLString) {
                UIApplication.shared.open(url)
            }
        }
    ) {
        self._controller = State(initialValue: controller)
        self.caption = caption
        self.autoStart = autoStart
        self.onClose = onClose
        self.onKeep = onKeep
        self.onOpenSettings = onOpenSettings
    }

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    private var trimmedCaption: String {
        caption.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var activePair: CapturedPhotoPair? {
        controller.state == .captured ? controller.photo : controller.fixturePreviewPair
    }

    private var showsLiveLayers: Bool {
        controller.state != .captured && (controller.backPreviewLayer != nil || controller.frontPreviewLayer != nil)
    }

    private var isStarting: Bool {
        controller.state == .starting || controller.state == .requestingPermission
    }

    private var isErrorState: Bool {
        switch controller.state {
        case .permissionDenied, .restricted, .unsupported, .failed:
            return true
        default:
            return false
        }
    }

    private var displayedHint: String? {
        if let hint = controller.hintMessage, !hint.isEmpty {
            return hint
        }
        switch controller.state {
        case .permissionDenied, .restricted:
            return "Camera access is off. Allow it in Settings to take photo check-ins."
        case .unsupported:
            return "Both cameras aren't available on this device."
        case .failed:
            return "Couldn't take both photos. Try again."
        default:
            return nil
        }
    }

    var body: some View {
        ZStack {
            GeometryReader { geo in
                let diameter = max(180, min(geo.size.width - 40, 320, geo.size.height * 0.50))

                VStack(spacing: 0) {
                    topBar

                    Spacer(minLength: 12)

                    VStack(spacing: 16) {
                        preview(diameter: diameter)

                        if controller.state == .ready, let zoom = controller.zoom {
                            zoomChips(zoom)
                        }

                        if !trimmedCaption.isEmpty {
                            Text(trimmedCaption)
                                .font(.system(size: 15))
                                .foregroundStyle(palette.mute)
                                .lineLimit(2)
                                .multilineTextAlignment(.center)
                                .frame(maxWidth: 300)
                                .accessibilityIdentifier("camera.caption")
                        }

                        if let hint = displayedHint {
                            Text(hint)
                                .font(.system(size: 13))
                                .foregroundStyle(palette.mute)
                                .multilineTextAlignment(.center)
                                .padding(.horizontal, 28)
                                .accessibilityIdentifier("camera.hint")
                        }

                        if controller.state == .permissionDenied || controller.state == .restricted {
                            Button {
                                onOpenSettings()
                            } label: {
                                Text("Open Settings")
                                    .font(.system(size: 15, weight: .semibold))
                                    .foregroundStyle(palette.ink)
                                    .padding(.horizontal, 20)
                                    .frame(height: 42)
                                    .background(palette.soft2, in: RoundedRectangle(cornerRadius: 21, style: .continuous))
                            }
                            .buttonStyle(VoidPressStyle.pill)
                            .accessibilityIdentifier("camera.openSettings")
                        } else if controller.state == .failed {
                            Button {
                                Task {
                                    await controller.start()
                                    syncCachedImages()
                                }
                            } label: {
                                Text("Try again")
                                    .font(.system(size: 15, weight: .semibold))
                                    .foregroundStyle(palette.ink)
                                    .padding(.horizontal, 20)
                                    .frame(height: 42)
                                    .background(palette.soft2, in: RoundedRectangle(cornerRadius: 21, style: .continuous))
                            }
                            .buttonStyle(VoidPressStyle.pill)
                            .accessibilityIdentifier("camera.retry")
                        }
                    }
                    .frame(maxWidth: .infinity)

                    Spacer(minLength: 16)

                    footer
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(palette.bg.ignoresSafeArea())
            }

            Color.white
                .opacity(flashOpacity)
                .ignoresSafeArea()
                .allowsHitTesting(false)
        }
        .onAppear {
            syncCachedImages()
        }
        .onChange(of: activePair) { _, _ in
            syncCachedImages()
        }
        .task {
            haptic.prepare()
            if autoStart && controller.state == .idle {
                await controller.start()
                syncCachedImages()
            }
        }
        .onDisappear {
            Task { await controller.stop() }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background {
                Task { await controller.stop() }
            } else if phase == .inactive {
                // Do not cancel the system camera permission alert when it resigns activity.
                if controller.state != .requestingPermission && controller.state != .captured {
                    Task { await controller.stop() }
                }
            } else if phase == .active && autoStart {
                if controller.state == .idle || controller.state == .permissionDenied {
                    Task {
                        await controller.start()
                        syncCachedImages()
                    }
                }
            }
        }
    }

    private func preview(diameter: CGFloat) -> some View {
        DualPhotoCircleView(
            backImage: showsLiveLayers ? nil : cachedBackImage,
            frontImage: showsLiveLayers ? nil : cachedFrontImage,
            backLayer: showsLiveLayers ? controller.backPreviewLayer : nil,
            frontLayer: showsLiveLayers ? controller.frontPreviewLayer : nil,
            swapped: swapped,
            diameter: diameter,
            palette: palette,
            isLoading: isStarting,
            showPlaceholderIcon: isErrorState,
            swapIdentifier: "camera.swap",
            compositeIdentifier: "camera.composite",
            onSwap: {
                pinchStartZoom = nil
                withAnimation(VoidMotion.quick(reduceMotion: reduceMotion)) {
                    swapped.toggle()
                }
            },
            onRearMagnify: controller.state == .ready ? { updatePinchZoom($0) } : nil,
            onRearMagnifyEnded: { pinchStartZoom = nil }
        )
        .scaleEffect(snapDip && !reduceMotion ? 0.95 : 1.0)
    }

    private func updatePinchZoom(_ magnification: CGFloat) {
        let base = pinchStartZoom ?? controller.currentZoom
        pinchStartZoom = base
        Task { await controller.setZoom(base * magnification, animated: false) }
    }

    private func zoomChips(_ zoom: PhotoZoom) -> some View {
        let active = zoom.presets.min { abs($0 - controller.currentZoom) < abs($1 - controller.currentZoom) }
        return HStack(spacing: 8) {
            ForEach(zoom.presets, id: \.self) { factor in
                let selected = active == factor
                Button {
                    Task { await controller.setZoom(factor, animated: true) }
                } label: {
                    Text(zoom.label(for: selected ? controller.currentZoom : factor))
                        .font(.system(size: 13, weight: .semibold).monospacedDigit())
                        .foregroundStyle(selected ? palette.bg : palette.ink)
                        .frame(width: 38, height: 38)
                        .background(selected ? palette.ink : palette.soft2, in: Circle())
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(VoidPressStyle.round)
                .accessibilityIdentifier("camera.zoom.\(zoom.label(for: factor))")
                .accessibilityAddTraits(selected ? .isSelected : [])
            }
        }
    }

    private var topBar: some View {
        HStack(spacing: 8) {
            Button {
                Task { await controller.stop() }
                onClose()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(palette.mute)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(VoidPressStyle.round)
            .accessibilityLabel("Close camera")
            .accessibilityIdentifier("camera.close")

            Text(controller.state == .captured ? "Keep this one?" : "Both cameras")
                .font(.system(size: 14))
                .foregroundStyle(palette.mute)
                .lineLimit(1)
                .frame(maxWidth: .infinity)

            Color.clear.frame(width: 44, height: 44)
        }
        .frame(height: 44)
        .padding(.horizontal, 12)
        .padding(.top, 4)
    }

    @ViewBuilder
    private var footer: some View {
        if controller.state == .captured, let pair = controller.photo {
            HStack(spacing: 10) {
                Button {
                    Task {
                        await controller.retake()
                        syncCachedImages()
                    }
                } label: {
                    Text("Retake")
                        .font(.system(size: 16, weight: .semibold))
                        .foregroundStyle(palette.ink)
                        .padding(.horizontal, 24)
                        .frame(height: 56)
                        .background(palette.soft2, in: RoundedRectangle(cornerRadius: 28, style: .continuous))
                }
                .buttonStyle(VoidPressStyle.pill)
                .accessibilityIdentifier("camera.retake")

                Button {
                    let finalPair = swapped
                        ? CapturedPhotoPair(backData: pair.frontData, frontData: pair.backData)
                        : pair
                    onKeep(finalPair)
                } label: {
                    Text("Keep")
                        .font(.system(size: 17, weight: .semibold))
                        .foregroundStyle(palette.bg)
                        .frame(maxWidth: .infinity)
                        .frame(height: 56)
                        .background(palette.ink, in: RoundedRectangle(cornerRadius: 28, style: .continuous))
                }
                .buttonStyle(VoidPressStyle.savePill)
                .accessibilityIdentifier("camera.keep")
            }
            .padding(.horizontal, 20)
            .padding(.bottom, 22)
        } else {
            HStack {
                Spacer()
                Button {
                    triggerShutter()
                } label: {
                    ZStack {
                        Circle()
                            .strokeBorder(palette.ink, lineWidth: 4)
                            .frame(width: 78, height: 78)

                        Circle()
                            .fill(palette.ink)
                            .frame(width: 62, height: 62)
                    }
                    .opacity(controller.state == .ready ? 1.0 : 0.35)
                }
                .buttonStyle(VoidPressStyle.round)
                .disabled(controller.state != .ready)
                .accessibilityLabel("Take both photos")
                .accessibilityIdentifier("camera.shutter")
                Spacer()
            }
            .padding(.horizontal, 20)
            .padding(.bottom, 22)
        }
    }

    private func triggerShutter() {
        guard controller.state == .ready else { return }
        haptic.impactOccurred()
        if !reduceMotion {
            flashOpacity = 0.75
            withAnimation(.easeOut(duration: 0.36)) {
                flashOpacity = 0
            }
            withAnimation(.easeOut(duration: 0.12)) {
                snapDip = true
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) {
                withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                    snapDip = false
                }
            }
        }
        Task {
            await controller.capture()
            syncCachedImages()
        }
    }

    private func syncCachedImages() {
        let pair = activePair
        guard pair != cachedPair else { return }
        cachedPair = pair
        if let pair {
            cachedBackImage = UIImage(data: pair.backData)
            cachedFrontImage = UIImage(data: pair.frontData)
        } else {
            cachedBackImage = nil
            cachedFrontImage = nil
        }
    }
}
