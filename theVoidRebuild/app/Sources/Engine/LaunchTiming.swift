import Foundation
import Darwin
import OSLog
import QuartzCore

/// Enabled only by the measurement flag. Never queries processes or writes files on real launches.
@MainActor enum LaunchTiming {
    private static let log = OSLog(subsystem: "com.lowercaselabs.void", category: .pointsOfInterest)
    private static var finished = false
    private static var phases: [String: Double] = [:]
    private static var frameObserver: FirstFrameObserver?
    private static let measuring = ProcessInfo.processInfo.arguments.contains("-measureLaunch")

    static func mark(_ phase: StaticString) {
        guard measuring else { return }
        let name = String(describing: phase)
        guard phases[name] == nil else { return }
        phases[name] = Date().timeIntervalSince1970
        os_signpost(.event, log: log, name: "LaunchPhase", "%{public}@", name)
    }

    static func observeFirstFrame() {
        guard measuring, frameObserver == nil, phases["frame.firstTick"] == nil else { return }
        frameObserver = FirstFrameObserver {
            mark("frame.firstTick")
            frameObserver = nil
        }
    }

    static func begin() {
        mark("engine.init.start")
        os_signpost(.begin, log: log, name: "LaunchToInputReady", signpostID: .exclusive)
    }

    /// Called on the first UIKit keyboard-up callback with first responder confirmed.
    /// The returned value excludes measurement JSON serialization/file I/O.
    static func inputReadyMilliseconds() -> Double? {
        guard !finished else { return nil }
        finished = true
        os_signpost(.end, log: log, name: "LaunchToInputReady", signpostID: .exclusive)
        guard measuring else { return nil }
        mark("input.ready")
        var process = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.stride
        var query: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
        guard sysctl(&query, UInt32(query.count), &process, &size, nil, 0) == 0, size > 0 else { return nil }
        let start = process.kp_proc.p_un.__p_starttime
        let startSeconds = Double(start.tv_sec) + Double(start.tv_usec) / 1_000_000
        let relative = phases.mapValues { ($0 - startSeconds) * 1000 }
        guard let ms = relative["input.ready"], ms.isFinite, ms >= 0 else { return nil }
        #if DEBUG
        let configuration = "Debug"
        #else
        let configuration = "Release"
        #endif
        let evidence: [String: Any] = ["pid": getpid(), "configuration": configuration,
            "readyMS": ms, "processStartEpoch": startSeconds, "phasesMS": relative]
        // Test-only artifact. The recorded ready timestamp precedes all this work.
        let url = URL.applicationSupportDirectory.appending(path: "LaunchMeasurement.json")
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: evidence, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .atomic)
        } catch { os_log(.error, log: log, "Could not save launch measurement: %{public}@", error.localizedDescription) }
        return ms
    }
}

@MainActor private final class FirstFrameObserver: NSObject {
    private var link: CADisplayLink?
    private var callback: (() -> Void)?
    init(callback: @escaping () -> Void) {
        self.callback = callback
        super.init()
        let link = CADisplayLink(target: self, selector: #selector(tick))
        self.link = link
        link.add(to: .main, forMode: .common)
    }
    @objc private func tick() {
        link?.invalidate(); link = nil
        let callback = callback
        self.callback = nil
        callback?()
    }
}
