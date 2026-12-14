import Foundation

/// An unstructured race is intentional: structured task groups wait for the slow
/// child even after cancellation. A late preparation may still warm the next tap.
@MainActor enum DictationStartupDeadline {
    static func run<Value>(within limit: Duration,
                           operation: @escaping @MainActor () async -> Value?) async -> Value? {
        await operation()
    }
}
