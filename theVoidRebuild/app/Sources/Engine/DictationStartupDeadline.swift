import Foundation

/// Structured groups wait for uncooperative children, even after cancellation.
/// This race returns at the deadline and hands a late prepared model to the cache.
@MainActor enum DictationStartupDeadline {
    static func run<Value: Sendable>(within limit: Duration,
                           operation: @escaping @MainActor () async -> Value?,
                           onLateResult: @escaping @MainActor (Value) -> Void = { _ in }) async -> Value? {
        await withCheckedContinuation { continuation in
            let race = Completion<Value>(continuation)
            Task(priority: .utility) {
                let value = await operation()
                if !race.finish(value), let value { onLateResult(value) }
            }
            Task {
                try? await Task.sleep(for: limit)
                _ = race.finish(nil)
            }
        }
    }
    private final class Completion<Value: Sendable> {
        private var continuation: CheckedContinuation<Value?, Never>?
        init(_ continuation: CheckedContinuation<Value?, Never>) { self.continuation = continuation }
        func finish(_ value: Value?) -> Bool {
            guard let continuation else { return false }
            self.continuation = nil
            continuation.resume(returning: value)
            return true
        }
    }
}
