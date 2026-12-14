import Foundation
import Darwin
import OSLog

/// Performance instrumentation only; no process query, file I/O or visible UI on real launches.
@MainActor enum LaunchTiming {
    private static let log = OSLog(subsystem: "com.lowercaselabs.void", category: .pointsOfInterest)
    private static var finished = false

    static func begin() {
        os_signpost(.begin, log: log, name: "LaunchToInputReady", signpostID: .exclusive)
    }

    /// Called exactly when UIKit reports keyboard-up and first responder readiness.
    /// The UI exposes this value to XCUI only under -measureLaunch.
    static func inputReadyMilliseconds() -> Double? {
        guard !finished else { return nil }
        finished = true
        os_signpost(.end, log: log, name: "LaunchToInputReady", signpostID: .exclusive)
        guard ProcessInfo.processInfo.arguments.contains("-measureLaunch") else { return nil }
        var process = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.stride
        var query: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()]
        guard sysctl(&query, UInt32(query.count), &process, &size, nil, 0) == 0, size > 0 else { return nil }
        let start = process.kp_proc.p_un.__p_starttime
        let startSeconds = Double(start.tv_sec) + Double(start.tv_usec) / 1_000_000
        let ms = (Date().timeIntervalSince1970 - startSeconds) * 1000
        return ms.isFinite && ms >= 0 ? ms : nil
    }
}
