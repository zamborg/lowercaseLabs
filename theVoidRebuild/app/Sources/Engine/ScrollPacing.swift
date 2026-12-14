import Foundation
import QuartzCore

/// Test-only callback-pacing proxy. It does not measure GPU presentation or claim
/// physical-device FPS. Counters are plain state: observing them never redraws UI.
@MainActor enum ScrollPacing {
    private static let enabled = ProcessInfo.processInfo.arguments.contains("-measureScroll")
    private static let meter = ScrollFrameMeter()
    static func begin(mode: String) { guard enabled else { return }; meter.begin(mode: mode) }
    static func setMode(_ mode: String) { guard enabled else { return }; meter.begin(mode: mode) }
    static func setActive(_ active: Bool) { guard enabled else { return }; meter.setActive(active) }
    static func end() { guard enabled else { return }; meter.end() }
}

@MainActor private final class ScrollFrameMeter: NSObject {
    private var link: CADisplayLink?
    private var mode = "rows"
    private var active = false
    private var previous: CFTimeInterval?
    private var total = 0
    private var late = 0
    private var maxMS = 0.0
    private var targetMinMS = Double.greatestFiniteMagnitude
    private var targetMaxMS = 0.0

    func begin(mode: String) {
        end()
        self.mode = mode == "timeOfDay" ? "timeOfDay" : "rows"
        total = 0; late = 0; maxMS = 0
        targetMinMS = .greatestFiniteMagnitude; targetMaxMS = 0
        let link = CADisplayLink(target: self, selector: #selector(tick(_:)))
        self.link = link
        link.isPaused = true
        link.add(to: .main, forMode: .common)
    }

    func setActive(_ value: Bool) {
        guard active != value else { return }
        active = value
        previous = nil // never count idle time as a missed frame
        link?.isPaused = !value
        if !value { persist() }
    }

    func end() {
        if link != nil { persist() }
        active = false; previous = nil
        link?.invalidate(); link = nil
    }

    @objc private func tick(_ link: CADisplayLink) {
        guard active else { return }
        defer { previous = link.timestamp }
        guard let previous else { return }
        let delta = link.timestamp - previous
        let target = link.targetTimestamp - link.timestamp
        guard delta > 0, target > 0 else { return }
        total += 1
        if delta > target * 1.5 { late += 1 }
        maxMS = max(maxMS, delta * 1000)
        targetMinMS = min(targetMinMS, target * 1000)
        targetMaxMS = max(targetMaxMS, target * 1000)
    }

    private func persist() {
        guard total > 0 else { return }
        let url = URL.applicationSupportDirectory.appending(path: "ScrollMeasurement-\(mode).json")
        #if DEBUG
        let configuration = "Debug"
        #else
        let configuration = "Release"
        #endif
        let value: [String: Any] = ["pid": getpid(), "configuration": configuration, "mode": mode,
            "source": "CADisplayLink-active-scroll-phase-proxy", "totalIntervals": total, "lateIntervals": late,
            "thresholdMultiplier": 1.5, "maxIntervalMS": maxMS,
            "targetMinMS": targetMinMS, "targetMaxMS": targetMaxMS]
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted,.sortedKeys]).write(to: url, options: .atomic)
        } catch { /* A missing artifact fails the external measurement gate. */ }
    }
}
