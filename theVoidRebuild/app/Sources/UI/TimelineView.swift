import SwiftData
import SwiftUI
import UIKit

enum TimelineViewMode: String, Equatable {
    case rows
    case timeOfDay
}

enum TimelineSegment: String, Equatable {
    case you
    case friends
}

/// Precomputed value-type dot model so scrolling 2,000 dots touches zero SwiftData faults.
struct TimelineDotItem: Identifiable, Equatable {
    let id: UUID
    let stops: [OKLab]
    let timeFraction: CGFloat
    /// Cached 96px precomposed two-circle thumbnail only; full photos are never loaded in timeline.
    let thumbnailData: Data?

    var hasPhotos: Bool { thumbnailData != nil }

    static func == (lhs: TimelineDotItem, rhs: TimelineDotItem) -> Bool {
        lhs.id == rhs.id &&
        lhs.stops == rhs.stops &&
        lhs.timeFraction == rhs.timeFraction &&
        lhs.thumbnailData?.count == rhs.thumbnailData?.count
    }
}

struct TimelineDayBucket: Identifiable, Equatable {
    let id: Date
    let label: String
    let items: [TimelineDotItem]
}

struct FriendTimelineRow: Identifiable, Equatable {
    let id: String
    let displayName: String
    let dots: [FriendDotItem]
}

struct FriendDotItem: Identifiable, Equatable {
    let id: String
    let dot: FriendDot
    let hourFraction: CGFloat
}

struct FriendDayBucket: Identifiable, Equatable {
    let id: Date
    let label: String
    let rows: [FriendTimelineRow]
}

/// Screen 3: Vertical scrubbable timeline of You | Friends dots (Rows & Time-of-day views).
struct TimelineView: View {
    let newlySavedID: UUID?
    let timelineRevision: Int
    let pendingDeleteIDs: Set<UUID>
    let undoToastVisible: Bool
    let onUndoDelete: () -> Void
    let onNewCheckIn: () -> Void
    let onSelectCheckIn: (CheckIn) -> Void
    let onSelectFriendDot: (FriendDot, String) -> Void
    let onOpenSettings: () -> Void
    var initialSegment: TimelineSegment = .you
    var initialMode: TimelineViewMode = .rows
    var overrideFriends: [FriendSummary]? = nil
    var overrideFriendDots: [FriendDot]? = nil

    @Environment(Engine.self) private var engine
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Query(sort: \CheckIn.createdAt, order: .forward) private var checkIns: [CheckIn]

    @State private var segment: TimelineSegment
    @State private var mode: TimelineViewMode

    init(
        newlySavedID: UUID?,
        timelineRevision: Int,
        pendingDeleteIDs: Set<UUID>,
        undoToastVisible: Bool,
        onUndoDelete: @escaping () -> Void,
        onNewCheckIn: @escaping () -> Void,
        onSelectCheckIn: @escaping (CheckIn) -> Void,
        onSelectFriendDot: @escaping (FriendDot, String) -> Void,
        onOpenSettings: @escaping () -> Void,
        initialSegment: TimelineSegment = .you,
        initialMode: TimelineViewMode = .rows,
        overrideFriends: [FriendSummary]? = nil,
        overrideFriendDots: [FriendDot]? = nil
    ) {
        self.newlySavedID = newlySavedID
        self.timelineRevision = timelineRevision
        self.pendingDeleteIDs = pendingDeleteIDs
        self.undoToastVisible = undoToastVisible
        self.onUndoDelete = onUndoDelete
        self.onNewCheckIn = onNewCheckIn
        self.onSelectCheckIn = onSelectCheckIn
        self.onSelectFriendDot = onSelectFriendDot
        self.onOpenSettings = onOpenSettings
        self.initialSegment = initialSegment
        self.initialMode = initialMode
        self.overrideFriends = overrideFriends
        self.overrideFriendDots = overrideFriendDots
        _segment = State(initialValue: initialSegment)
        _mode = State(initialValue: initialMode)
    }
    @State private var youDays: [TimelineDayBucket] = []
    @State private var checkInByID: [UUID: CheckIn] = [:]
    @State private var friendDays: [FriendDayBucket] = []

    @State private var youScrollPosition = ScrollPosition(edge: .bottom)
    @State private var friendsScrollPosition = ScrollPosition(edge: .bottom)
    @State private var youScrubber = ScrubberState()
    @State private var friendsScrubber = ScrubberState()

    @State private var inviteLoading = false
    @State private var inviteError: String?
    @State private var inviteShareItem: InviteShareItem?
    @State private var isUserDraggingScroll = false
    @State private var isScrollActive = false
    @State private var overscrollArmed = false
    @State private var pinYouBottom = false
    @State private var pinFriendsBottom = false
    @State private var didAnchorLargeTimeline = false
    @State private var pinResetTask: Task<Void, Never>?
    @State private var thumbWarmTask: Task<Void, Never>?
    @State private var pullHaptic = UIImpactFeedbackGenerator(style: .light)

    private var palette: VoidPalette { VoidPalette.forScheme(colorScheme) }

    var body: some View {
        GeometryReader { geo in
            let horizontalInset: CGFloat = 20
            let scrubberReserve: CGFloat = 24
            let contentWidth = max(200, geo.size.width - horizontalInset * 2 - scrubberReserve)

            ZStack(alignment: .bottom) {
                VStack(spacing: 0) {
                    topBar

                    if mode == .timeOfDay {
                        timeOfDayHeader(
                            leadingInset: segment == .friends ? horizontalInset + 62 : horizontalInset,
                            trailingInset: horizontalInset + scrubberReserve
                        )
                    }

                    ZStack(alignment: .trailing) {
                        if segment == .you {
                            youScrollView(contentWidth: contentWidth, trailingInset: horizontalInset + scrubberReserve)
                        } else {
                            friendsScrollView(contentWidth: contentWidth, trailingInset: horizontalInset + scrubberReserve)
                        }

                        activeScrubber
                            .padding(.vertical, 16)
                            .padding(.bottom, 86)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipped()
                }

                // Bottom overlay: Undo toast + FAB
                VStack(spacing: 12) {
                    if undoToastVisible {
                        undoToast
                            .transition(.move(edge: .bottom).combined(with: .opacity))
                    }

                    fabButton
                }
                .padding(.bottom, 18)
                .animation(VoidMotion.spring(reduceMotion: reduceMotion), value: undoToastVisible)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(palette.bg.ignoresSafeArea())
        }
        .onAppear {
            rebuildYouBuckets()
            rebuildFriendBuckets()
            ScrollPacing.begin(mode: mode.rawValue)
        }
        .onDisappear {
            thumbWarmTask?.cancel()
            thumbWarmTask = nil
            ScrollPacing.end()
        }
        .onChange(of: mode) { _, newMode in
            ScrollPacing.setMode(newMode.rawValue)
            let anchorYou = youScrubber.progress > 0.9 || youScrubber.maxOffsetY <= 24
            let anchorFriends = friendsScrubber.progress > 0.9 || friendsScrubber.maxOffsetY <= 24
            anchorBottomThroughTransition(you: anchorYou, friends: anchorFriends)
        }
        .onChange(of: inviteError) { _, newError in
            guard newError != nil else { return }
            anchorBottomThroughTransition(you: false, friends: true)
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                ScrollPacing.begin(mode: mode.rawValue)
            } else {
                thumbWarmTask?.cancel()
                thumbWarmTask = nil
                ScrollPacing.end()
            }
        }
        .onChange(of: checkIns.count) { _, _ in
            rebuildYouBuckets()
        }
        .onChange(of: timelineRevision) { _, _ in
            rebuildYouBuckets()
        }
        .onChange(of: pendingDeleteIDs) { _, _ in
            rebuildYouBuckets()
        }
        .onChange(of: engine.friendDots) { _, _ in
            rebuildFriendBuckets()
        }
        .onChange(of: engine.friends) { _, _ in
            rebuildFriendBuckets()
        }
        .sheet(item: $inviteShareItem) { item in
            ActivityShareSheet(url: item.url)
                .presentationDetents([.medium, .large])
        }
    }

    // MARK: - Top Bar

    private var topBar: some View {
        HStack {
            // Left: View mode toggle showing the OTHER view's icon
            Button {
                withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                    mode = (mode == .rows) ? .timeOfDay : .rows
                }
            } label: {
                TimelineModeToggleIcon(showsTimeOfDayGlyph: mode == .rows)
                    .foregroundStyle(palette.mute)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(VoidPressStyle.round)
            .accessibilityLabel(mode == .rows ? "Switch to time of day view" : "Switch to rows view")
            .accessibilityValue(mode == .rows ? "rows" : "timeOfDay")
            .accessibilityIdentifier("timeline.mode")

            Spacer()

            // Centre: You | Friends segmented pill
            HStack(spacing: 2) {
                segmentButton(title: "You", value: .you, id: "timeline.segment.you")
                segmentButton(title: "Friends", value: .friends, id: "timeline.segment.friends")
            }
            .padding(3)
            .background(palette.soft, in: RoundedRectangle(cornerRadius: 22, style: .continuous))

            Spacer()

            // Right: Quiet settings gear
            Button {
                onOpenSettings()
            } label: {
                Image(systemName: "gearshape")
                    .font(.system(size: 18, weight: .regular))
                    .foregroundStyle(palette.mute)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(VoidPressStyle.round)
            .accessibilityLabel("Settings")
            .accessibilityIdentifier("timeline.settings")
        }
        .frame(height: 48)
        .padding(.horizontal, 12)
        .padding(.top, 4)
        .contentShape(Rectangle())
        // Gesture 1 back to blank input: pull down on the top bar
        .gesture(
            DragGesture(minimumDistance: 20)
                .onEnded { value in
                    if value.translation.height > 44 && abs(value.translation.width) < 60 {
                        pullHaptic.impactOccurred()
                        onNewCheckIn()
                    }
                }
        )
    }

    private func segmentButton(title: String, value: TimelineSegment, id: String) -> some View {
        let isSelected = segment == value
        return Button {
            withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                segment = value
            }
            if value == .friends {
                Task { await engine.refreshFriends() }
            }
        } label: {
            Text(title)
                .font(.system(size: 14, weight: isSelected ? .semibold : .regular))
                .foregroundStyle(isSelected ? palette.ink : palette.mute)
                .padding(.horizontal, 18)
                .frame(height: 34)
                .background(
                    isSelected ? palette.soft2 : Color.clear,
                    in: RoundedRectangle(cornerRadius: 19, style: .continuous)
                )
        }
        .buttonStyle(VoidPressStyle.pill)
        .accessibilityIdentifier(id)
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private func timeOfDayHeader(leadingInset: CGFloat, trailingInset: CGFloat) -> some View {
        HStack {
            Text("6 am")
            Spacer()
            Text("noon")
            Spacer()
            Text("midnight")
        }
        .font(.system(size: 11))
        .foregroundStyle(palette.faint)
        .padding(.leading, leadingInset)
        .padding(.trailing, trailingInset)
        .padding(.top, 6)
        .padding(.bottom, 8)
    }

    // MARK: - You Scroll View

    @ViewBuilder
    private func youScrollView(contentWidth: CGFloat, trailingInset: CGFloat) -> some View {
        if youDays.isEmpty {
            ScrollView(.vertical) {
                VStack(spacing: 8) {
                    Text("Your dots gather here.")
                        .font(.system(size: 15))
                        .foregroundStyle(palette.mute)
                }
                .frame(maxWidth: .infinity)
                .padding(.top, 180)
                .padding(.bottom, 120)
            }
            .scrollIndicators(.hidden)
            .accessibilityIdentifier("timeline.scroll")
        } else {
            ScrollViewReader { proxy in
                ScrollView(.vertical) {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(youDays) { day in
                            YouDaySection(
                                day: day,
                                mode: mode,
                                contentWidth: contentWidth,
                                palette: palette,
                                newlySavedID: newlySavedID,
                                onTapDot: { id in
                                    if let checkIn = checkInByID[id] {
                                        onSelectCheckIn(checkIn)
                                    }
                                }
                            )
                            .equatable()
                            .id(day.id)
                        }
                    }
                    .padding(.leading, 20)
                    .padding(.trailing, trailingInset)
                    .padding(.top, 8)
                    .padding(.bottom, 114)
                }
                .scrollIndicators(.hidden)
                .defaultScrollAnchor(.bottom)
                .scrollPosition($youScrollPosition)
                .onAppear {
                    scrollToNewestDayIfLarge(proxy: proxy)
                }
                .onChange(of: mode) { _, _ in
                    guard youScrubber.progress > 0.9 || youScrubber.maxOffsetY <= 24 else { return }
                    scrollToNewestDayIfLarge(proxy: proxy)
                }
                .onScrollPhaseChange { _, newPhase in
                    let active = (newPhase != .idle)
                    isScrollActive = active
                    ScrollPacing.setActive(active)
                    isUserDraggingScroll = (newPhase == .interacting)
                    if newPhase == .interacting {
                        pinYouBottom = false
                    } else {
                        overscrollArmed = false
                    }
                }
                .onScrollGeometryChange(for: ScrollOffsetSnapshot.self) { geo in
                    let scrollable = max(0, geo.contentSize.height - geo.containerSize.height)
                    let progress = scrollable > 24 ? max(0, min(1, (geo.contentOffset.y + geo.contentInsets.top) / scrollable)) : 1
                    let restingBottomOffset = max(
                        -geo.contentInsets.top,
                        geo.contentSize.height - geo.containerSize.height + geo.contentInsets.bottom
                    )
                    let bottomOverscroll = geo.contentOffset.y - restingBottomOffset
                    return ScrollOffsetSnapshot(
                        progress: progress,
                        bottomOverscroll: bottomOverscroll,
                        maxOffsetY: scrollable,
                        contentHeight: geo.contentSize.height,
                        containerHeight: geo.containerSize.height
                    )
                } action: { _, snap in
                    youScrubber.maxOffsetY = snap.maxOffsetY
                    if !youScrubber.isDragging {
                        youScrubber.progress = snap.progress
                    }
                    if !didAnchorLargeTimeline && youDays.count > 20 && !isUserDraggingScroll && snap.contentHeight > snap.containerHeight {
                        didAnchorLargeTimeline = true
                        scrollToNewestDayIfLarge(proxy: proxy)
                    }
                    if pinYouBottom && !isUserDraggingScroll && snap.bottomOverscroll < -1 {
                        if youDays.count > 20 {
                            scrollToNewestDayIfLarge(proxy: proxy)
                        } else {
                            var tx = Transaction()
                            tx.disablesAnimations = true
                            withTransaction(tx) { youScrollPosition.scrollTo(edge: .bottom) }
                        }
                    }
                    handleBottomOverscroll(snap.bottomOverscroll)
                }
                .accessibilityIdentifier("timeline.scroll")
            }
        }
    }

    private func scrollToNewestDayIfLarge(proxy: ScrollViewProxy) {
        guard youDays.count > 20, let lastID = youDays.last?.id else { return }
        var tx = Transaction()
        tx.disablesAnimations = true
        withTransaction(tx) {
            proxy.scrollTo(lastID, anchor: .bottom)
        }
    }

    // MARK: - Friends Scroll View

    private func friendsScrollView(contentWidth: CGFloat, trailingInset: CGFloat) -> some View {
        let friendDotsWidth = max(140, contentWidth - 62)

        return ScrollView(.vertical) {
            LazyVStack(alignment: .leading, spacing: 0) {
                if friendDays.isEmpty {
                    Text("No friend dots yet.")
                        .font(.system(size: 15))
                        .foregroundStyle(palette.mute)
                        .frame(maxWidth: .infinity, alignment: .center)
                        .padding(.top, 120)
                        .padding(.bottom, 40)
                } else {
                    ForEach(friendDays) { day in
                        FriendDaySection(
                            day: day,
                            mode: mode,
                            dotsWidth: friendDotsWidth,
                            palette: palette,
                            onTapFriendDot: onSelectFriendDot
                        )
                        .equatable()
                        .id(day.id)
                    }
                }

                inviteCard
                    .padding(.top, 16)
            }
            .padding(.leading, 20)
            .padding(.trailing, trailingInset)
            .padding(.top, 8)
            .padding(.bottom, 114)
        }
        .scrollIndicators(.hidden)
        .defaultScrollAnchor(.bottom)
        .scrollPosition($friendsScrollPosition)
        .refreshable {
            await engine.refreshFriends()
        }
        .onScrollPhaseChange { _, newPhase in
            ScrollPacing.setActive(newPhase != .idle)
            isUserDraggingScroll = (newPhase == .interacting)
            if newPhase == .interacting {
                pinFriendsBottom = false
            } else {
                overscrollArmed = false
            }
        }
        .onScrollGeometryChange(for: ScrollOffsetSnapshot.self) { geo in
            let scrollable = max(0, geo.contentSize.height - geo.containerSize.height)
            let progress = scrollable > 24 ? max(0, min(1, (geo.contentOffset.y + geo.contentInsets.top) / scrollable)) : 1
            let restingBottomOffset = max(
                -geo.contentInsets.top,
                geo.contentSize.height - geo.containerSize.height + geo.contentInsets.bottom
            )
            let bottomOverscroll = geo.contentOffset.y - restingBottomOffset
            return ScrollOffsetSnapshot(
                progress: progress,
                bottomOverscroll: bottomOverscroll,
                maxOffsetY: scrollable,
                contentHeight: geo.contentSize.height,
                containerHeight: geo.containerSize.height
            )
        } action: { _, snap in
            friendsScrubber.maxOffsetY = snap.maxOffsetY
            if !friendsScrubber.isDragging {
                friendsScrubber.progress = snap.progress
            }
            if pinFriendsBottom && !isUserDraggingScroll && snap.bottomOverscroll < -1 {
                var tx = Transaction()
                tx.disablesAnimations = true
                withTransaction(tx) { friendsScrollPosition.scrollTo(edge: .bottom) }
            }
            handleBottomOverscroll(snap.bottomOverscroll)
        }
        .accessibilityIdentifier("timeline.scroll")
    }

    private var inviteCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Invite a friend")
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(palette.ink)

            Text("They only ever see your shared dots and the hour.")
                .font(.system(size: 13))
                .foregroundStyle(palette.mute)

            HStack(spacing: 10) {
                Button {
                    guard !inviteLoading else { return }
                    inviteLoading = true
                    inviteError = nil
                    Task {
                        defer { inviteLoading = false }
                        do {
                            let url = try await engine.makeInvite()
                            inviteShareItem = InviteShareItem(url: url)
                        } catch {
                            inviteError = Engine.inviteMessage(for: error)
                        }
                    }
                } label: {
                    HStack(spacing: 8) {
                        if inviteLoading {
                            ProgressView()
                                .tint(palette.ink)
                                .scaleEffect(0.85)
                        } else {
                            Image(systemName: "square.and.arrow.up")
                                .font(.system(size: 14, weight: .semibold))
                        }
                        Text("Share invite link")
                            .font(.system(size: 15, weight: .semibold))
                    }
                    .foregroundStyle(palette.ink)
                    .padding(.horizontal, 18)
                    .frame(height: 42)
                    .background(palette.soft2, in: RoundedRectangle(cornerRadius: 21, style: .continuous))
                }
                .buttonStyle(VoidPressStyle.pill)
                .accessibilityIdentifier("friends.invite")
            }
            .padding(.top, 2)

            if let inviteError {
                Text(inviteError)
                    .font(.system(size: 13))
                    .foregroundStyle(palette.mute)
                    .padding(.top, 2)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(18)
        .background(palette.soft, in: RoundedRectangle(cornerRadius: 22, style: .continuous))
    }

    // MARK: - Scrubber

    @ViewBuilder
    private var activeScrubber: some View {
        if segment == .you {
            if youDays.count > 1 {
                DayScrubber(
                    dayIDs: youDays.map(\.id),
                    dayLabels: youDays.map(\.label),
                    state: youScrubber,
                    palette: palette
                ) { fraction, _ in
                    youScrollPosition.scrollTo(y: fraction * youScrubber.maxOffsetY)
                }
            }
        } else {
            if friendDays.count > 1 {
                DayScrubber(
                    dayIDs: friendDays.map(\.id),
                    dayLabels: friendDays.map(\.label),
                    state: friendsScrubber,
                    palette: palette
                ) { fraction, _ in
                    friendsScrollPosition.scrollTo(y: fraction * friendsScrubber.maxOffsetY)
                }
            }
        }
    }

    // MARK: - Bottom Overlay (Undo Toast + FAB)

    private var undoToast: some View {
        HStack(spacing: 14) {
            Text("Dot deleted")
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(palette.bg)

            Button("Undo") {
                onUndoDelete()
            }
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(palette.bg)
            .underline()
            .accessibilityIdentifier("timeline.undoDelete")
        }
        .padding(.horizontal, 18)
        .frame(height: 42)
        .background(palette.ink, in: Capsule())
    }

    private var fabButton: some View {
        Button {
            onNewCheckIn()
        } label: {
            Image(systemName: "plus")
                .font(.system(size: 26, weight: .medium))
                .foregroundStyle(palette.bg)
                .frame(width: 66, height: 66)
                .background(palette.ink, in: Circle())
        }
        .buttonStyle(VoidPressStyle.round)
        .accessibilityLabel("New check-in")
        .accessibilityIdentifier("timeline.new")
        // Gesture 2: swipe up on FAB also opens fresh blank check-in
        .simultaneousGesture(
            DragGesture(minimumDistance: 24)
                .onEnded { value in
                    if value.translation.height < -32 {
                        pullHaptic.impactOccurred()
                        onNewCheckIn()
                    }
                }
        )
    }

    // MARK: - Bottom Overscroll Pull-Up Gesture

    private func anchorBottomThroughTransition(you: Bool, friends: Bool) {
        if you { pinYouBottom = true }
        if friends { pinFriendsBottom = true }
        var tx = Transaction()
        tx.disablesAnimations = true
        withTransaction(tx) {
            if you { youScrollPosition.scrollTo(edge: .bottom) }
            if friends { friendsScrollPosition.scrollTo(edge: .bottom) }
        }
        pinResetTask?.cancel()
        pinResetTask = Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(350))
            guard !Task.isCancelled else { return }
            pinYouBottom = false
            pinFriendsBottom = false
        }
    }

    private func handleBottomOverscroll(_ overscroll: CGFloat) {
        guard isUserDraggingScroll else {
            overscrollArmed = false
            return
        }
        if overscroll > 88 {
            if !overscrollArmed {
                overscrollArmed = true
                pullHaptic.impactOccurred()
                onNewCheckIn()
            }
        } else if overscroll < 24 {
            overscrollArmed = false
        }
    }

    // MARK: - Data Grouping (cached value structs)

    private func rebuildYouBuckets() {
        let cal = Calendar.current
        let now = VoidClock.now
        var grouped: [Date: [TimelineDotItem]] = [:]
        var lookup: [UUID: CheckIn] = [:]
        lookup.reserveCapacity(checkIns.count)

        for c in checkIns {
            if pendingDeleteIDs.contains(c.id) { continue }
            lookup[c.id] = c
            let day = cal.startOfDay(for: c.createdAt)
            let comps = cal.dateComponents([.hour, .minute], from: c.createdAt)
            let hourValue = Double(comps.hour ?? 12) + Double(comps.minute ?? 0) / 60.0
            let rawFrac = (hourValue - 6.0) / 18.0
            let clamped = CGFloat(min(0.97, max(0.03, rawFrac)))
            let item = TimelineDotItem(
                id: c.id,
                stops: PadColor.stops(words: c.words),
                timeFraction: clamped,
                thumbnailData: c.photoThumbnailData
            )
            grouped[day, default: []].append(item)
        }

        let sortedDays = grouped.keys.sorted()
        let nextDays = sortedDays.map { day in
            TimelineDayBucket(
                id: day,
                label: VoidDates.dayLabel(day, relativeTo: now),
                items: grouped[day] ?? []
            )
        }
        youDays = nextDays
        checkInByID = lookup
        scheduleThumbnailWarmUp(days: nextDays)
    }

    /// Pre-warms cached 96px thumbnails newest-first in small idle slices so fast
    /// scrolling across photo-heavy months never stalls on cold PNG decoding.
    private func scheduleThumbnailWarmUp(days: [TimelineDayBucket]) {
        thumbWarmTask?.cancel()
        var targets: [(UUID, Data)] = []
        for day in days.reversed() {
            for item in day.items.reversed() {
                if let data = item.thumbnailData, !data.isEmpty {
                    targets.append((item.id, data))
                }
            }
        }
        guard !targets.isEmpty else { return }

        thumbWarmTask = Task(priority: .utility) { @MainActor in
            var idx = 0
            while idx < targets.count {
                guard !Task.isCancelled else { return }
                if isScrollActive {
                    try? await Task.sleep(for: .milliseconds(250))
                    continue
                }
                let (id, data) = targets[idx]
                _ = PhotoThumbnailCache.shared.image(id: id, data: data)
                idx += 1
                await Task.yield()
            }
        }
    }

    private func rebuildFriendBuckets() {
        let cal = Calendar.current
        let now = VoidClock.now
        let activeFriends = overrideFriends ?? engine.friends
        let activeFriendDots = overrideFriendDots ?? engine.friendDots
        let nameByID = Dictionary(uniqueKeysWithValues: activeFriends.map { ($0.id, $0.displayName) })
        let orderByID = Dictionary(uniqueKeysWithValues: activeFriends.enumerated().map { ($0.element.id, $0.offset) })

        var byDay: [Date: [String: [FriendDotItem]]] = [:]
        for dot in activeFriendDots {
            let day = cal.startOfDay(for: dot.hour)
            // Hour ONLY (no minutes ever for friends)
            let hour = Double(cal.component(.hour, from: dot.hour))
            let rawFrac = (hour - 6.0) / 18.0
            let clamped = CGFloat(min(0.97, max(0.03, rawFrac)))
            let item = FriendDotItem(id: dot.id, dot: dot, hourFraction: clamped)
            byDay[day, default: [:]][dot.friendID, default: []].append(item)
        }

        let sortedDays = byDay.keys.sorted()
        let nextFriendDays = sortedDays.map { day in
            let map = byDay[day] ?? [:]
            let sortedFriendIDs = map.keys.sorted { lhs, rhs in
                let lo = orderByID[lhs] ?? Int.max
                let ro = orderByID[rhs] ?? Int.max
                if lo != ro { return lo < ro }
                return (nameByID[lhs] ?? lhs) < (nameByID[rhs] ?? rhs)
            }
            let rows = sortedFriendIDs.map { fid in
                FriendTimelineRow(
                    id: "\(day.timeIntervalSince1970)-\(fid)",
                    displayName: nameByID[fid] ?? "Friend",
                    dots: map[fid] ?? []
                )
            }
            return FriendDayBucket(
                id: day,
                label: VoidDates.dayLabel(day, relativeTo: now),
                rows: rows
            )
        }
        friendDays = nextFriendDays
    }
}

// MARK: - Day Section Rows (Equatable for 120fps scrolling)

private struct YouDaySection: View, Equatable {
    let day: TimelineDayBucket
    let mode: TimelineViewMode
    let contentWidth: CGFloat
    let palette: VoidPalette
    let newlySavedID: UUID?
    let onTapDot: (UUID) -> Void

    nonisolated static func == (lhs: YouDaySection, rhs: YouDaySection) -> Bool {
        lhs.day == rhs.day &&
        lhs.mode == rhs.mode &&
        lhs.contentWidth == rhs.contentWidth &&
        lhs.palette.isDark == rhs.palette.isDark &&
        lhs.newlySavedID == rhs.newlySavedID
    }

    private var rowCountForRowsMode: Int {
        let perRow = max(1, Int((contentWidth + 10) / 38))
        return max(1, (day.items.count + perRow - 1) / perRow)
    }

    private var exactHeight: CGFloat {
        let dotsHeight: CGFloat = mode == .rows
            ? CGFloat(rowCountForRowsMode) * 28 + CGFloat(rowCountForRowsMode - 1) * 10
            : 30
        // top(12) + label(18) + spacing(10) + dotsHeight + bottom(16)
        return 56 + dotsHeight
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(day.label)
                .font(.system(size: 13))
                .foregroundStyle(palette.mute)
                .frame(height: 18, alignment: .leading)

            if mode == .rows {
                dotRowsGrid
            } else {
                timeOfDayStrip
            }
        }
        .padding(.top, 12)
        .padding(.bottom, 16)
        .frame(width: contentWidth, height: exactHeight, alignment: .topLeading)
    }

    private var dotRowsGrid: some View {
        let dotSize: CGFloat = 28
        let gap: CGFloat = 10
        let step = dotSize + gap
        let perRow = max(1, Int((contentWidth + gap) / step))
        let rowsHeight = CGFloat(rowCountForRowsMode) * dotSize + CGFloat(rowCountForRowsMode - 1) * gap

        return ZStack(alignment: .topLeading) {
            ForEach(Array(day.items.enumerated()), id: \.element.id) { idx, item in
                let row = idx / perRow
                let col = idx % perRow
                dotButton(item: item, size: dotSize)
                    .position(
                        x: CGFloat(col) * step + dotSize / 2,
                        y: CGFloat(row) * step + dotSize / 2
                    )
            }
        }
        .frame(width: contentWidth, height: rowsHeight, alignment: .topLeading)
    }

    private var timeOfDayStrip: some View {
        ZStack(alignment: .leading) {
            TimeStripTrack(palette: palette)

            ForEach(Array(day.items.enumerated()), id: \.element.id) { idx, item in
                let x = item.timeFraction * contentWidth
                let yOffset: CGFloat = idx.isMultiple(of: 2) ? -3 : 3
                dotButton(item: item, size: 22)
                    .position(x: x, y: 15 + yOffset)
            }
        }
        .frame(width: contentWidth, height: 30)
    }

    @ViewBuilder
    private func dotButton(item: TimelineDotItem, size: CGFloat) -> some View {
        let base = Button {
            onTapDot(item.id)
        } label: {
            if let thumb = item.thumbnailData.flatMap({ PhotoThumbnailCache.shared.image(id: item.id, data: $0) }) {
                // Precomposed transparent two-circle PNG (front bottom-right overflowing outward);
                // draw at size * canvasScale top-leading inside a size frame with no clipping.
                let canvasSize = size * PhotoThumbnailCache.canvasScale
                Image(uiImage: thumb)
                    .resizable()
                    .interpolation(.medium)
                    .frame(width: canvasSize, height: canvasSize)
                    .frame(width: size, height: size, alignment: .topLeading)
            } else {
                DotView(stops: item.stops, seedID: item.id.uuidString, size: size)
            }
        }
        .buttonStyle(VoidPressStyle.dot)
        .accessibilityLabel(item.hasPhotos ? "Photo check-in dot" : "Check-in dot")
        .accessibilityIdentifier("dot.\(item.id.uuidString)")

        if item.id == newlySavedID {
            PopInDot(content: base)
        } else {
            base
        }
    }
}

private struct FriendDaySection: View, Equatable {
    let day: FriendDayBucket
    let mode: TimelineViewMode
    let dotsWidth: CGFloat
    let palette: VoidPalette
    let onTapFriendDot: (FriendDot, String) -> Void

    nonisolated static func == (lhs: FriendDaySection, rhs: FriendDaySection) -> Bool {
        lhs.day == rhs.day &&
        lhs.mode == rhs.mode &&
        lhs.dotsWidth == rhs.dotsWidth &&
        lhs.palette.isDark == rhs.palette.isDark
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(day.label)
                .font(.system(size: 13))
                .foregroundStyle(palette.mute)

            VStack(alignment: .leading, spacing: 10) {
                ForEach(day.rows) { row in
                    HStack(alignment: mode == .rows ? .top : .center, spacing: 10) {
                        Text(row.displayName)
                            .font(.system(size: 13))
                            .foregroundStyle(palette.mute)
                            .lineLimit(1)
                            .truncationMode(.tail)
                            .frame(width: 52, alignment: .leading)
                            .padding(.top, mode == .rows ? 5 : 0)

                        if mode == .rows {
                            friendDotRows(row)
                        } else {
                            friendTimeStrip(row)
                        }
                    }
                }
            }
        }
        .padding(.top, 12)
        .padding(.bottom, 16)
    }

    private func friendDotRows(_ row: FriendTimelineRow) -> some View {
        let dotSize: CGFloat = 28
        let gap: CGFloat = 10
        let perRow = max(1, Int((dotsWidth + gap) / (dotSize + gap)))
        let rowCount = (row.dots.count + perRow - 1) / perRow

        return VStack(alignment: .leading, spacing: gap) {
            ForEach(0..<rowCount, id: \.self) { rowIndex in
                let start = rowIndex * perRow
                let end = min(start + perRow, row.dots.count)
                HStack(spacing: gap) {
                    ForEach(start..<end, id: \.self) { idx in
                        let item = row.dots[idx]
                        Button {
                            onTapFriendDot(item.dot, row.displayName)
                        } label: {
                            DotView(stops: item.dot.colors, seedID: item.id, size: dotSize)
                        }
                        .buttonStyle(VoidPressStyle.dot)
                        .accessibilityLabel("\(row.displayName)'s dot")
                        .accessibilityIdentifier("dot.\(item.id)")
                    }
                }
            }
        }
    }

    private func friendTimeStrip(_ row: FriendTimelineRow) -> some View {
        ZStack(alignment: .leading) {
            TimeStripTrack(palette: palette)

            ForEach(Array(row.dots.enumerated()), id: \.element.id) { idx, item in
                let x = item.hourFraction * dotsWidth
                let yOffset: CGFloat = idx.isMultiple(of: 2) ? -3 : 3
                Button {
                    onTapFriendDot(item.dot, row.displayName)
                } label: {
                    DotView(stops: item.dot.colors, seedID: item.id, size: 22)
                }
                .buttonStyle(VoidPressStyle.dot)
                .accessibilityLabel("\(row.displayName)'s dot")
                .accessibilityIdentifier("dot.\(item.id)")
                .position(x: x, y: 15 + yOffset)
            }
        }
        .frame(width: dotsWidth, height: 30)
    }
}

// MARK: - Helpers

private struct TimeStripTrack: View {
    let palette: VoidPalette

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 15, style: .continuous)
                .fill(palette.soft)

            // Faint ticks at 9, 12, 15, 18, 21 (fractions 1/6 .. 5/6)
            Canvas { context, size in
                var path = Path()
                for step in 1...5 {
                    let x = size.width * CGFloat(step) / 6.0
                    path.move(to: CGPoint(x: x, y: 6))
                    path.addLine(to: CGPoint(x: x, y: size.height - 6))
                }
                context.stroke(path, with: .color(palette.line), lineWidth: 1)
            }
            .allowsHitTesting(false)
        }
    }
}

/// Custom vector icon showing the OTHER view (PROTOTYPE.md Screen 3).
private struct TimelineModeToggleIcon: View {
    let showsTimeOfDayGlyph: Bool

    var body: some View {
        Canvas { context, size in
            let cx = size.width / 2
            let cy = size.height / 2

            if showsTimeOfDayGlyph {
                // Strip with two dots (Time of day)
                let rect = CGRect(x: cx - 10, y: cy - 4.5, width: 20, height: 9)
                context.stroke(
                    Path(roundedRect: rect, cornerRadius: 4.5),
                    with: .foreground,
                    lineWidth: 1.5
                )
                let r: CGFloat = 2.0
                for dx in [-4.0, 3.5] as [CGFloat] {
                    let dot = CGRect(x: cx + dx - r, y: cy - r, width: r * 2, height: r * 2)
                    context.fill(Path(ellipseIn: dot), with: .foreground)
                }
            } else {
                // 3 + 2 dot grid (Rows)
                let r: CGFloat = 2.1
                let topRow: [CGFloat] = [-6.5, 0, 6.5]
                let bottomRow: [CGFloat] = [-6.5, 0]
                for dx in topRow {
                    let dot = CGRect(x: cx + dx - r, y: cy - 3.6 - r, width: r * 2, height: r * 2)
                    context.fill(Path(ellipseIn: dot), with: .foreground)
                }
                for dx in bottomRow {
                    let dot = CGRect(x: cx + dx - r, y: cy + 3.6 - r, width: r * 2, height: r * 2)
                    context.fill(Path(ellipseIn: dot), with: .foreground)
                }
            }
        }
        .frame(width: 24, height: 24)
    }
}

private struct PopInDot<Content: View>: View {
    let content: Content
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var appeared = false

    var body: some View {
        content
            .scaleEffect(appeared || reduceMotion ? 1 : 0.01)
            .onAppear {
                guard !appeared else { return }
                withAnimation(VoidMotion.spring(reduceMotion: reduceMotion)) {
                    appeared = true
                }
            }
    }
}

private struct ScrollOffsetSnapshot: Equatable {
    let progress: CGFloat
    let bottomOverscroll: CGFloat
    let maxOffsetY: CGFloat
    let contentHeight: CGFloat
    let containerHeight: CGFloat
}

private struct InviteShareItem: Identifiable {
    let id = UUID()
    let url: URL
}

private struct ActivityShareSheet: UIViewControllerRepresentable {
    let url: URL

    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: [url], applicationActivities: nil)
    }

    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
