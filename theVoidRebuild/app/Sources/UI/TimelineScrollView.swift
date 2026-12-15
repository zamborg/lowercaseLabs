import QuartzCore
import SwiftUI
import UIKit

/// Imperative controller connecting `DayScrubber` and mode changes directly to the
/// recycled `UIScrollView` without pushing scroll offset back into SwiftUI `@State`.
@MainActor
final class TimelineScrollController {
    weak var scrollView: RecycledTimelineUIScrollView?

    var isScrolling: Bool {
        scrollView?.isScrollingActive ?? false
    }

    func scrollToFraction(_ fraction: CGFloat) {
        scrollView?.scrollToFraction(fraction)
    }

    func scrollToBottom() {
        scrollView?.scrollToBottom()
    }

    func stopPacing() {
        scrollView?.stopPacing()
    }
}

/// True O(1)-recycled `UIScrollView` for the user's timeline (Rows & Time-of-day).
/// Only the ~12 day sections intersecting the viewport exist in the view hierarchy at any time,
/// keeping scrolling completely free of SwiftUI `LazyVStack` AttributeGraph accumulation.
struct RecycledTimelineScrollView: UIViewRepresentable {
    let days: [TimelineDayBucket]
    let mode: TimelineViewMode
    let palette: VoidPalette
    let reduceMotion: Bool
    let newlySavedID: UUID?
    let scrubber: ScrubberState
    let controller: TimelineScrollController
    let onTapDot: (UUID) -> Void
    let onOverscrollNewCheckIn: () -> Void

    func makeUIView(context: Context) -> RecycledTimelineUIScrollView {
        let view = RecycledTimelineUIScrollView()
        view.accessibilityIdentifier = "timeline.scroll"
        controller.scrollView = view
        view.configure(
            days: days,
            mode: mode,
            palette: palette,
            reduceMotion: reduceMotion,
            newlySavedID: newlySavedID,
            scrubber: scrubber,
            onTapDot: onTapDot,
            onOverscrollNewCheckIn: onOverscrollNewCheckIn
        )
        return view
    }

    func updateUIView(_ uiView: RecycledTimelineUIScrollView, context: Context) {
        controller.scrollView = uiView
        uiView.configure(
            days: days,
            mode: mode,
            palette: palette,
            reduceMotion: reduceMotion,
            newlySavedID: newlySavedID,
            scrubber: scrubber,
            onTapDot: onTapDot,
            onOverscrollNewCheckIn: onOverscrollNewCheckIn
        )
    }
}

// MARK: - Recycled UIScrollView Implementation

@MainActor
final class RecycledTimelineUIScrollView: UIScrollView, UIScrollViewDelegate {
    private let horizontalInset: CGFloat = 20
    private let trailingReserve: CGFloat = 44 // 20pt inset + 24pt scrubber reserve
    private let topPad: CGFloat = 8
    private let bottomPad: CGFloat = 114

    private var days: [TimelineDayBucket] = []
    private var mode: TimelineViewMode = .rows
    private var palette: VoidPalette = .dark
    private var reduceMotion = false
    private var newlySavedID: UUID?
    private var animatedPopInID: UUID?
    private var scrubber: ScrubberState?
    private var onTapDot: ((UUID) -> Void)?
    private var onOverscrollNewCheckIn: (() -> Void)?

    private var dayFrames: [CGRect] = []
    private var lastLayoutWidth: CGFloat = 0
    private var lastLayoutHeight: CGFloat = 0
    private var didInitialScrollToBottom = false
    private var overscrollArmed = false
    private let pullHaptic = UIImpactFeedbackGenerator(style: .light)

    private var activeCells: [Int: TimelineDayCellView] = [:]
    private var reusePool: [TimelineDayCellView] = []
    private var isScrollPacingActive = false

    var isScrollingActive: Bool {
        isScrollPacingActive || isDragging || isDecelerating
    }

    func stopPacing() {
        setPacingActive(false)
    }

    override func willMove(toWindow newWindow: UIWindow?) {
        super.willMove(toWindow: newWindow)
        if newWindow == nil {
            setPacingActive(false)
        }
    }

    override init(frame: CGRect) {
        super.init(frame: frame)
        delegate = self
        backgroundColor = .clear
        showsVerticalScrollIndicator = false
        showsHorizontalScrollIndicator = false
        alwaysBounceVertical = true
        contentInsetAdjustmentBehavior = .never
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    func configure(
        days: [TimelineDayBucket],
        mode: TimelineViewMode,
        palette: VoidPalette,
        reduceMotion: Bool,
        newlySavedID: UUID?,
        scrubber: ScrubberState,
        onTapDot: @escaping (UUID) -> Void,
        onOverscrollNewCheckIn: @escaping () -> Void
    ) {
        let daysChanged = (days != self.days)
        let modeChanged = (mode != self.mode)
        let paletteChanged = (palette.isDark != self.palette.isDark)
        let reduceMotionChanged = (reduceMotion != self.reduceMotion)
        let newlySavedChanged = (newlySavedID != nil && newlySavedID != self.newlySavedID)
        let wasNearBottom = isNearBottom()

        self.days = days
        self.mode = mode
        self.palette = palette
        self.reduceMotion = reduceMotion
        self.newlySavedID = newlySavedID
        self.scrubber = scrubber
        self.onTapDot = onTapDot
        self.onOverscrollNewCheckIn = onOverscrollNewCheckIn

        if daysChanged || modeChanged {
            rebuildFrames(anchorBottom: !didInitialScrollToBottom || wasNearBottom || newlySavedChanged)
        } else if paletteChanged || reduceMotionChanged {
            for (idx, cell) in activeCells {
                applyCell(cell, at: idx)
            }
        }
    }

    func scrollToFraction(_ fraction: CGFloat) {
        let maxY = max(0, contentSize.height - bounds.height)
        guard maxY > 0 else { return }
        let clamped = max(0, min(1, fraction))
        setContentOffset(CGPoint(x: 0, y: clamped * maxY), animated: false)
        updateVisibleCells()
    }

    func scrollToBottom() {
        let maxY = max(0, contentSize.height - bounds.height)
        setContentOffset(CGPoint(x: 0, y: maxY), animated: false)
        syncScrubber()
        updateVisibleCells()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let w = bounds.width
        let h = bounds.height
        guard w > 0, h > 0 else { return }

        if abs(w - lastLayoutWidth) > 0.5 || abs(h - lastLayoutHeight) > 0.5 {
            let wasNearBottom = !didInitialScrollToBottom || isNearBottom()
            lastLayoutWidth = w
            lastLayoutHeight = h
            rebuildFrames(anchorBottom: wasNearBottom)
        } else {
            updateVisibleCells()
        }
    }

    private func isNearBottom() -> Bool {
        let maxY = max(0, contentSize.height - bounds.height)
        guard maxY > 24 else { return true }
        return contentOffset.y >= maxY - 40
    }

    private func rebuildFrames(anchorBottom: Bool) {
        let w = bounds.width
        let h = bounds.height
        guard w > 0, h > 0 else { return }
        let prevMaxY = max(0, contentSize.height - lastLayoutHeight)
        let prevFraction: CGFloat = prevMaxY > 24 ? max(0, min(1, contentOffset.y / prevMaxY)) : 1
        lastLayoutWidth = w
        lastLayoutHeight = h

        let contentWidth = max(200, w - horizontalInset - trailingReserve)
        let perRow = max(1, Int((contentWidth + 10) / 38))

        var rawHeights: [CGFloat] = []
        rawHeights.reserveCapacity(days.count)
        var rawTotal: CGFloat = topPad
        for day in days {
            let dotsHeight: CGFloat
            if mode == .rows {
                let rows = max(1, (day.items.count + perRow - 1) / perRow)
                dotsHeight = CGFloat(rows) * 28 + CGFloat(rows - 1) * 10
            } else {
                dotsHeight = 30
            }
            let sectionHeight = 56 + dotsHeight
            rawHeights.append(sectionHeight)
            rawTotal += sectionHeight
        }
        rawTotal += bottomPad

        // Match SwiftUI `.defaultScrollAnchor(.bottom)`: short content rests at the bottom above the FAB.
        let topSpacer = max(0, h - rawTotal)
        var y = topSpacer + topPad
        var nextFrames: [CGRect] = []
        nextFrames.reserveCapacity(days.count)
        for sectionHeight in rawHeights {
            nextFrames.append(CGRect(x: 0, y: y, width: w, height: sectionHeight))
            y += sectionHeight
        }
        dayFrames = nextFrames
        contentSize = CGSize(width: w, height: max(h, rawTotal))

        // Recycle all active cells so mode/data updates reconfigure cleanly.
        for (_, cell) in activeCells {
            cell.isHidden = true
            reusePool.append(cell)
        }
        activeCells.removeAll(keepingCapacity: true)

        let newMaxY = max(0, contentSize.height - bounds.height)
        if anchorBottom {
            contentOffset = CGPoint(x: 0, y: newMaxY)
            didInitialScrollToBottom = true
        } else if prevMaxY > 24 && newMaxY > 24 {
            contentOffset = CGPoint(x: 0, y: prevFraction * newMaxY)
        } else {
            contentOffset = CGPoint(x: 0, y: min(contentOffset.y, newMaxY))
        }

        syncScrubber()
        updateVisibleCells()
    }

    private func updateVisibleCells() {
        guard !dayFrames.isEmpty, bounds.height > 0 else { return }

        let overscan: CGFloat = 120
        let minY = bounds.minY - overscan
        let maxY = bounds.maxY + overscan

        // Binary search first day whose maxY >= minY.
        var lo = 0
        var hi = dayFrames.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if dayFrames[mid].maxY < minY {
                lo = mid + 1
            } else {
                hi = mid
            }
        }
        let firstIdx = lo

        // Advance until day.minY > maxY.
        var lastIdx = firstIdx
        while lastIdx < dayFrames.count && dayFrames[lastIdx].minY <= maxY {
            lastIdx += 1
        }
        let visibleRange = firstIdx..<lastIdx

        // Recycle offscreen cells.
        for idx in Array(activeCells.keys) where !visibleRange.contains(idx) {
            if let cell = activeCells.removeValue(forKey: idx) {
                cell.isHidden = true
                reusePool.append(cell)
            }
        }

        // Mount newly visible cells.
        for idx in visibleRange {
            if let existing = activeCells[idx] {
                if existing.frame != dayFrames[idx] {
                    existing.frame = dayFrames[idx]
                }
            } else {
                let cell = reusePool.popLast() ?? TimelineDayCellView()
                cell.frame = dayFrames[idx]
                cell.isHidden = false
                if cell.superview !== self {
                    addSubview(cell)
                }
                applyCell(cell, at: idx)
                activeCells[idx] = cell
            }
        }
    }

    private func applyCell(_ cell: TimelineDayCellView, at index: Int) {
        let day = days[index]
        let contentWidth = max(200, bounds.width - horizontalInset - trailingReserve)
        let shouldAnimateID: UUID? = {
            guard let id = newlySavedID, id != animatedPopInID else { return nil }
            if day.items.contains(where: { $0.id == id }) {
                animatedPopInID = id
                return id
            }
            return nil
        }()

        cell.configure(
            day: day,
            mode: mode,
            leadingInset: horizontalInset,
            contentWidth: contentWidth,
            palette: palette,
            reduceMotion: reduceMotion,
            popInID: shouldAnimateID,
            onTapDot: { [weak self] id in
                self?.onTapDot?(id)
            }
        )
    }

    private func syncScrubber() {
        guard let scrubber else { return }
        let maxY = max(0, contentSize.height - bounds.height)
        if abs(scrubber.maxOffsetY - maxY) > 0.5 {
            scrubber.maxOffsetY = maxY
        }
        if !scrubber.isDragging {
            let nextProgress: CGFloat = maxY > 24 ? max(0, min(1, contentOffset.y / maxY)) : 1
            if abs(scrubber.progress - nextProgress) > 0.0005 {
                scrubber.progress = nextProgress
            }
        }
    }

    private func setPacingActive(_ active: Bool) {
        guard isScrollPacingActive != active else { return }
        isScrollPacingActive = active
        ScrollPacing.setActive(active)
    }

    // MARK: - UIScrollViewDelegate

    func scrollViewWillBeginDragging(_ scrollView: UIScrollView) {
        setPacingActive(true)
    }

    func scrollViewDidScroll(_ scrollView: UIScrollView) {
        syncScrubber()
        updateVisibleCells()

        if isDragging {
            let maxY = max(0, contentSize.height - bounds.height)
            let bottomOverscroll = contentOffset.y - maxY
            if bottomOverscroll > 88 {
                if !overscrollArmed {
                    overscrollArmed = true
                    pullHaptic.impactOccurred()
                    onOverscrollNewCheckIn?()
                }
            } else if bottomOverscroll < 24 {
                overscrollArmed = false
            }
        } else {
            overscrollArmed = false
        }
    }

    func scrollViewDidEndDragging(_ scrollView: UIScrollView, willDecelerate decelerate: Bool) {
        overscrollArmed = false
        if !decelerate {
            setPacingActive(false)
        }
    }

    func scrollViewDidEndDecelerating(_ scrollView: UIScrollView) {
        setPacingActive(false)
    }

    func scrollViewDidEndScrollingAnimation(_ scrollView: UIScrollView) {
        setPacingActive(false)
    }
}

// MARK: - Recycled Day Cell & Pooled Dot Buttons

@MainActor
private final class TimelineDayCellView: UIView {
    private let label = UILabel()
    private let trackView = TimeStripTrackUIView()
    private var dotButtons: [TimelineDotUIButton] = []
    private var onTapDot: ((UUID) -> Void)?

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .clear
        clipsToBounds = false

        label.font = .systemFont(ofSize: 13, weight: .regular)
        addSubview(label)

        trackView.isHidden = true
        trackView.isUserInteractionEnabled = false
        addSubview(trackView)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    func configure(
        day: TimelineDayBucket,
        mode: TimelineViewMode,
        leadingInset: CGFloat,
        contentWidth: CGFloat,
        palette: VoidPalette,
        reduceMotion: Bool,
        popInID: UUID?,
        onTapDot: @escaping (UUID) -> Void
    ) {
        self.onTapDot = onTapDot

        label.text = day.label
        label.textColor = UIColor(palette.mute)
        label.frame = CGRect(x: leadingInset, y: 12, width: contentWidth, height: 18)

        let dotsOriginY: CGFloat = 40
        if mode == .timeOfDay {
            trackView.isHidden = false
            trackView.frame = CGRect(x: leadingInset, y: dotsOriginY, width: contentWidth, height: 30)
            trackView.apply(palette: palette)
        } else {
            trackView.isHidden = true
        }

        let needed = day.items.count
        while dotButtons.count < needed {
            let btn = TimelineDotUIButton()
            btn.addTarget(self, action: #selector(handleDotTap(_:)), for: .touchUpInside)
            addSubview(btn)
            dotButtons.append(btn)
        }

        let dotSize: CGFloat = (mode == .rows) ? 28 : 22
        let gap: CGFloat = 10
        let step = dotSize + gap
        let perRow = max(1, Int((contentWidth + gap) / step))

        for idx in 0..<needed {
            let item = day.items[idx]
            let btn = dotButtons[idx]
            btn.isHidden = false
            btn.transform = .identity

            if mode == .rows {
                let row = idx / perRow
                let col = idx % perRow
                btn.frame = CGRect(
                    x: leadingInset + CGFloat(col) * step,
                    y: dotsOriginY + CGFloat(row) * step,
                    width: dotSize,
                    height: dotSize
                )
            } else {
                let cx = leadingInset + item.timeFraction * contentWidth
                let cy = dotsOriginY + 15 + (idx.isMultiple(of: 2) ? -3 : 3)
                btn.frame = CGRect(x: cx - dotSize / 2, y: cy - dotSize / 2, width: dotSize, height: dotSize)
            }

            btn.configure(item: item, size: dotSize, reduceMotion: reduceMotion)

            if item.id == popInID && !reduceMotion {
                btn.transform = CGAffineTransform(scaleX: 0.01, y: 0.01)
                UIView.animate(
                    withDuration: 0.35,
                    delay: 0,
                    usingSpringWithDamping: 0.72,
                    initialSpringVelocity: 0.4,
                    options: [.allowUserInteraction]
                ) {
                    btn.transform = .identity
                }
            }
        }

        for idx in needed..<dotButtons.count {
            dotButtons[idx].isHidden = true
        }
    }

    @objc private func handleDotTap(_ sender: TimelineDotUIButton) {
        guard let id = sender.dotID else { return }
        onTapDot?(id)
    }
}

@MainActor
private final class TimelineDotUIButton: UIButton {
    var dotID: UUID?
    private let dotImageView = UIImageView()
    private var reduceMotion = false

    override init(frame: CGRect) {
        super.init(frame: frame)
        clipsToBounds = false
        dotImageView.clipsToBounds = false
        dotImageView.isUserInteractionEnabled = false
        dotImageView.contentMode = .scaleToFill
        addSubview(dotImageView)
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override var isHighlighted: Bool {
        didSet {
            guard !reduceMotion else { return }
            let target: CGAffineTransform = isHighlighted
                ? CGAffineTransform(scaleX: 0.86, y: 0.86)
                : .identity
            UIView.animate(withDuration: 0.14, delay: 0, options: [.beginFromCurrentState, .allowUserInteraction]) {
                self.transform = target
            }
        }
    }

    func configure(item: TimelineDotItem, size: CGFloat, reduceMotion: Bool) {
        self.dotID = item.id
        self.reduceMotion = reduceMotion
        self.accessibilityIdentifier = "dot.\(item.id.uuidString)"
        self.accessibilityLabel = item.hasPhotos ? "Photo check-in dot" : "Check-in dot"

        if let thumb = item.thumbnailData.flatMap({ PhotoThumbnailCache.shared.image(id: item.id, data: $0) }) {
            // Precomposed transparent two-circle PNG (front bottom-right overflowing outward);
            // render at size * canvasScale, top-leading inside the size × size hit box, no clip.
            let canvasSize = size * PhotoThumbnailCache.canvasScale
            dotImageView.isHidden = false
            dotImageView.image = thumb
            dotImageView.frame = CGRect(x: 0, y: 0, width: canvasSize, height: canvasSize)
            layer.backgroundColor = nil
            layer.cornerRadius = 0
        } else if item.stops.count <= 1 {
            let lab = item.stops.first ?? PadColor.neutral
            dotImageView.isHidden = true
            dotImageView.image = nil
            let rgb = lab.rgb
            layer.backgroundColor = UIColor(red: rgb.r, green: rgb.g, blue: rgb.b, alpha: 1).cgColor
            layer.cornerRadius = size / 2
        } else {
            dotImageView.isHidden = false
            dotImageView.image = TimelineDotImageCache.shared.image(
                stops: item.stops,
                seedID: item.id.uuidString,
                size: size
            )
            dotImageView.frame = CGRect(x: 0, y: 0, width: size, height: size)
            layer.backgroundColor = nil
            layer.cornerRadius = 0
        }
    }
}

@MainActor
private final class TimeStripTrackUIView: UIView {
    private var tickLayers: [CALayer] = []

    override init(frame: CGRect) {
        super.init(frame: frame)
        layer.cornerRadius = 15
        layer.cornerCurve = .continuous
        for _ in 1...5 {
            let tick = CALayer()
            layer.addSublayer(tick)
            tickLayers.append(tick)
        }
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    func apply(palette: VoidPalette) {
        backgroundColor = UIColor(palette.soft)
        let lineCG = UIColor(palette.line).cgColor
        let w = bounds.width
        let h = bounds.height
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        for (idx, tick) in tickLayers.enumerated() {
            let x = w * CGFloat(idx + 1) / 6.0
            tick.backgroundColor = lineCG
            tick.frame = CGRect(x: x - 0.5, y: 6, width: 1, height: max(0, h - 12))
        }
        CATransaction.commit()
    }
}

/// Caches rendered multi-stop OKLab conic + radial-wash dots at 28pt / 22pt so
/// scrolling 800+ multi-stop dots allocates zero SwiftUI Canvas surfaces on the main thread.
@MainActor
final class TimelineDotImageCache {
    static let shared = TimelineDotImageCache()

    private let cache = NSCache<NSString, UIImage>()

    private init() {
        cache.countLimit = 800
        cache.totalCostLimit = 24 * 1024 * 1024
    }

    func image(stops: [OKLab], seedID: String, size: CGFloat) -> UIImage {
        let key = "\(seedID)-\(Int(size.rounded()))-\(stops.map(\.hex).joined())" as NSString
        if let hit = cache.object(forKey: key) {
            return hit
        }
        let rendered = render(stops: stops, seedID: seedID, size: size)
        let px = Int((size * 3).rounded())
        cache.setObject(rendered, forKey: key, cost: px * px * 4)
        return rendered
    }

    private func render(stops: [OKLab], seedID: String, size: CGFloat) -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 3
        format.opaque = false
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: size, height: size), format: format)

        let conic = DotView.smoothConicOKLabs(for: stops)
        let cgColors: [CGColor] = conic.map { item in
            let c = item.oklab.rgb
            return UIColor(red: c.r, green: c.g, blue: c.b, alpha: 1).cgColor
        }
        let locations: [NSNumber] = conic.map { NSNumber(value: $0.location) }
        let angleRad = DotView.angleDegrees(for: seedID) * .pi / 180.0

        let conicLayer = CAGradientLayer()
        conicLayer.type = .conic
        conicLayer.frame = CGRect(x: 0, y: 0, width: size, height: size)
        conicLayer.colors = cgColors
        conicLayer.locations = locations
        conicLayer.startPoint = CGPoint(x: 0.5, y: 0.5)
        conicLayer.endPoint = CGPoint(x: 0.5 + 0.5 * cos(angleRad), y: 0.5 + 0.5 * sin(angleRad))

        let avg = DotView.averageOKLab(stops).rgb
        let centerColor = UIColor(red: avg.r, green: avg.g, blue: avg.b, alpha: 0.90).cgColor
        let edgeColor = UIColor(red: avg.r, green: avg.g, blue: avg.b, alpha: 0.0).cgColor

        return renderer.image { ctx in
            let cg = ctx.cgContext
            let rect = CGRect(x: 0, y: 0, width: size, height: size)
            cg.addEllipse(in: rect)
            cg.clip()

            conicLayer.render(in: cg)

            if let gradient = CGGradient(
                colorsSpace: CGColorSpaceCreateDeviceRGB(),
                colors: [centerColor, edgeColor] as CFArray,
                locations: [0, 1]
            ) {
                let center = CGPoint(x: size / 2, y: size / 2)
                cg.drawRadialGradient(
                    gradient,
                    startCenter: center,
                    startRadius: 0,
                    endCenter: center,
                    endRadius: (size / 2) * 0.64,
                    options: []
                )
            }
        }
    }
}
