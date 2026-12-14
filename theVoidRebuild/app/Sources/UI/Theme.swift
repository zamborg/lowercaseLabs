import SwiftUI
import UserNotifications

// MARK: - Palette (PROTOTYPE.md)

struct VoidPalette: Sendable {
    let bg: Color
    let ink: Color
    let mute: Color
    let faint: Color
    let soft: Color
    let soft2: Color
    let line: Color
    let danger: Color
    let chipDarkInk: Color
    let isDark: Bool

    static let dark = VoidPalette(
        bg: Color(hex: 0x0d0d10),
        ink: Color(hex: 0xecebf0),
        mute: Color(hex: 0xecebf0).opacity(0.55),
        faint: Color(hex: 0xecebf0).opacity(0.28),
        soft: Color.white.opacity(0.06),
        soft2: Color.white.opacity(0.11),
        line: Color.white.opacity(0.08),
        danger: Color(hex: 0xff6b62),
        chipDarkInk: Color(hex: 0x16141a),
        isDark: true
    )

    static let light = VoidPalette(
        bg: Color(hex: 0xf4f0e9),
        ink: Color(hex: 0x1d1c20),
        mute: Color(hex: 0x1d1c20).opacity(0.58),
        faint: Color(hex: 0x1d1c20).opacity(0.30),
        soft: Color.black.opacity(0.045),
        soft2: Color.black.opacity(0.085),
        line: Color.black.opacity(0.08),
        danger: Color(hex: 0xff6b62),
        chipDarkInk: Color(hex: 0x16141a),
        isDark: false
    )

    static func forScheme(_ scheme: ColorScheme) -> VoidPalette {
        scheme == .dark ? .dark : .light
    }
}

extension Color {
    init(hex: UInt32, opacity: Double = 1) {
        let r = Double((hex >> 16) & 0xFF) / 255
        let g = Double((hex >> 8) & 0xFF) / 255
        let b = Double(hex & 0xFF) / 255
        self.init(.sRGB, red: r, green: g, blue: b, opacity: opacity)
    }
}

extension UIColor {
    convenience init(hex: UInt32, alpha: CGFloat = 1) {
        let r = CGFloat((hex >> 16) & 0xFF) / 255
        let g = CGFloat((hex >> 8) & 0xFF) / 255
        let b = CGFloat(hex & 0xFF) / 255
        self.init(red: r, green: g, blue: b, alpha: alpha)
    }
}

// MARK: - Motion (PROTOTYPE.md: Springy <= 300ms, press 140ms)

enum VoidMotion {
    static let pressDuration: Double = 0.14

    static func spring(reduceMotion: Bool) -> Animation? {
        reduceMotion ? nil : .spring(duration: 0.26, bounce: 0.3)
    }

    static func quick(reduceMotion: Bool) -> Animation? {
        reduceMotion ? nil : .easeOut(duration: pressDuration)
    }
}

struct VoidPressStyle: ButtonStyle {
    let scale: CGFloat
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    static let round = VoidPressStyle(scale: 0.92)
    static let pill = VoidPressStyle(scale: 0.96)
    static let savePill = VoidPressStyle(scale: 0.95)
    static let dot = VoidPressStyle(scale: 0.86)

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? scale : 1)
            .animation(VoidMotion.quick(reduceMotion: reduceMotion), value: configuration.isPressed)
    }
}

// MARK: - Wrapping Flow Layout (for word chips)

struct FlowLayout: Layout {
    var spacing: CGFloat = 8
    var alignment: HorizontalAlignment = .center

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        let rows = computeRows(maxWidth: maxWidth, subviews: subviews)
        let height = rows.reduce(CGFloat(0)) { $0 + $1.height } + CGFloat(max(0, rows.count - 1)) * spacing
        let width = proposal.width ?? rows.map(\.width).max() ?? 0
        return CGSize(width: width, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let rows = computeRows(maxWidth: bounds.width, subviews: subviews)
        var y = bounds.minY
        for row in rows {
            let offsetX: CGFloat
            switch alignment {
            case .leading: offsetX = 0
            case .trailing: offsetX = max(0, bounds.width - row.width)
            default: offsetX = max(0, (bounds.width - row.width) / 2)
            }
            var x = bounds.minX + offsetX
            for item in row.items {
                let size = item.size
                item.subview.place(
                    at: CGPoint(x: x, y: y + (row.height - size.height) / 2),
                    proposal: ProposedViewSize(size)
                )
                x += size.width + spacing
            }
            y += row.height + spacing
        }
    }

    private struct RowItem {
        let subview: LayoutSubview
        let size: CGSize
    }

    private struct Row {
        var items: [RowItem] = []
        var width: CGFloat = 0
        var height: CGFloat = 0
    }

    private func computeRows(maxWidth: CGFloat, subviews: Subviews) -> [Row] {
        var rows: [Row] = []
        var current = Row()
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            let addedWidth = current.items.isEmpty ? size.width : current.width + spacing + size.width
            if !current.items.isEmpty && addedWidth > maxWidth {
                rows.append(current)
                current = Row()
            }
            current.width = current.items.isEmpty ? size.width : current.width + spacing + size.width
            current.height = max(current.height, size.height)
            current.items.append(RowItem(subview: subview, size: size))
        }
        if !current.items.isEmpty {
            rows.append(current)
        }
        return rows
    }
}

// MARK: - Settings & Reminder

enum VoidSettings {
    static let shareByDefaultKey = "void.shareByDefault"
    static let reminderEnabledKey = "void.reminderEnabled"
    static let reminderHourKey = "void.reminderHour"
    static let reminderMinuteKey = "void.reminderMinute"

    /// Default is strictly private (false) per privacy-by-construction.
    static var shareByDefault: Bool {
        get { UserDefaults.standard.bool(forKey: shareByDefaultKey) }
        set { UserDefaults.standard.set(newValue, forKey: shareByDefaultKey) }
    }

    static var reminderEnabled: Bool {
        get { UserDefaults.standard.bool(forKey: reminderEnabledKey) }
        set { UserDefaults.standard.set(newValue, forKey: reminderEnabledKey) }
    }

    static var reminderHour: Int {
        get {
            UserDefaults.standard.object(forKey: reminderHourKey) as? Int ?? 20
        }
        set { UserDefaults.standard.set(newValue, forKey: reminderHourKey) }
    }

    static var reminderMinute: Int {
        get {
            UserDefaults.standard.object(forKey: reminderMinuteKey) as? Int ?? 0
        }
        set { UserDefaults.standard.set(newValue, forKey: reminderMinuteKey) }
    }
}

enum ReminderScheduler {
    static let notificationID = "com.lowercaselabs.void.dailyReminder"

    static func schedule(hour: Int, minute: Int) async -> Bool {
        let center = UNUserNotificationCenter.current()
        let settings = await center.notificationSettings()
        let granted: Bool
        switch settings.authorizationStatus {
        case .authorized, .provisional, .ephemeral:
            granted = true
        case .notDetermined:
            granted = (try? await center.requestAuthorization(options: [.alert, .sound])) ?? false
        default:
            granted = false
        }
        guard granted else { return false }

        center.removePendingNotificationRequests(withIdentifiers: [notificationID])
        let content = UNMutableNotificationContent()
        content.title = "void"
        content.body = "How are you, right now?"
        content.sound = .default

        var components = DateComponents()
        components.hour = hour
        components.minute = minute
        let trigger = UNCalendarNotificationTrigger(dateMatching: components, repeats: true)
        let request = UNNotificationRequest(identifier: notificationID, content: content, trigger: trigger)
        do {
            try await center.add(request)
            return true
        } catch {
            return false
        }
    }

    static func cancel() {
        UNUserNotificationCenter.current().removePendingNotificationRequests(withIdentifiers: [notificationID])
    }
}

// MARK: - Clock & Cached Date Formatting

@MainActor
enum VoidClock {
    static var nowProvider: () -> Date = { Date() }
    static var now: Date { nowProvider() }
}

@MainActor
enum VoidDates {
    private static let inputHeaderFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "EEEE, h:mm a"
        return f
    }()

    private static let dayHeaderFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "EEE, MMM d"
        return f
    }()

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "h:mm a"
        return f
    }()

    private static let hourOnlyFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "h a"
        return f
    }()

    static func inputHeader(_ date: Date) -> String {
        inputHeaderFormatter.string(from: date)
    }

    static func dayLabel(_ dayStart: Date, relativeTo now: Date? = nil) -> String {
        let ref = now ?? VoidClock.now
        let cal = Calendar.current
        if cal.isDate(dayStart, inSameDayAs: ref) { return "Today" }
        if let yesterday = cal.date(byAdding: .day, value: -1, to: ref),
           cal.isDate(dayStart, inSameDayAs: yesterday) {
            return "Yesterday"
        }
        return dayHeaderFormatter.string(from: dayStart)
    }

    static func detailTimestamp(_ date: Date, relativeTo now: Date? = nil) -> String {
        "\(dayLabel(date, relativeTo: now)), \(timeFormatter.string(from: date))"
    }

    /// Approximate hour only for friends — never minutes.
    static func friendHourTimestamp(_ hourDate: Date, relativeTo now: Date? = nil) -> String {
        "\(dayLabel(hourDate, relativeTo: now)), around \(hourOnlyFormatter.string(from: hourDate))"
    }
}
