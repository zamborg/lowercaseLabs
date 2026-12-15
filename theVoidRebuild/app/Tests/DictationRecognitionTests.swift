#if DEBUG // uses DEBUG-only test hooks on DictationController/AudioThread; unit tests run in Debug
import XCTest
import Speech
@testable import TheVoid

/// These run the real controller and real Apple recognizer. Fixture audio is the
/// only replacement for the mic. Skips explicitly mean no successful ASR evidence.
final class DictationRecognitionTests: XCTestCase {
    @MainActor func testOnDeviceShort() async throws { try await run("short", server: false) }
    @MainActor func testOnDeviceShortImmediate() async throws { try await run("short", server: false, pace: .immediate) }
    @MainActor func testOnDevicePause() async throws { try await run("pause", server: false) }
    @MainActor func testOnDeviceLong() async throws { try await run("long", server: false) }
    @MainActor func testServerSubstitutionShort() async throws { try await run("short", server: true) }
    @MainActor func testServerSubstitutionPause() async throws { try await run("pause", server: true) }
    @MainActor func testServerSubstitutionLong() async throws { try await run("long", server: true) }


    @MainActor func testOnDeviceSilenceStopsAtEOF() async throws {
        #if targetEnvironment(simulator)
        try await proveSimulatorHasOnDeviceAssets()
        #endif
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "dictation-silence", withExtension: "wav"))
        let controller = DictationController(audioSource: FixtureDictationSource(url: url, pace: .realtime), locale: Locale(identifier: "en-US"))
        var text = ""
        controller.toggle(currentText: text, selection: NSRange(location: 0, length: 0)) { range, replacement in
            text = (text as NSString).replacingCharacters(in: range, with: replacement)
        }
        let start = ContinuousClock.now
        while controller.isListening || controller.isFinishing {
            if start.duration(to: .now) > .seconds(8) { controller.cancel(); XCTFail("Silence left dictation stuck"); break }
            try await Task.sleep(for: .milliseconds(20))
        }
        print("DICTATION_ASR fixture=silence recognizer=\(controller.recognizerUsed ?? "none") text=\(text) hint=\(controller.hintMessage ?? "none")")
        XCTAssertNotNil(controller.recognizerUsed, "The test must actually start a recognizer")
        XCTAssertTrue(text.isEmpty, "Silence must not invent words")
        XCTAssertFalse(controller.isListening)
        XCTAssertFalse(controller.isFinishing)
    }

    @MainActor private func run(_ fixture: String, server: Bool, pace: FixtureDictationSource.Pace = .realtime) async throws {
        #if !targetEnvironment(simulator)
        if server { throw XCTSkip("Server substitution is only authorized on simulator synthetic fixtures; not a pass") }
        #endif
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "dictation-\(fixture)", withExtension: "wav"))
        #if targetEnvironment(simulator)
        if !server { try await proveSimulatorHasOnDeviceAssets() }
        #endif
        var locale = Locale(identifier: "en-US")
        if server {
            let candidates = SFSpeechRecognizer.supportedLocales().filter { $0.language.languageCode?.identifier == "en" }.sorted { $0.identifier < $1.identifier }
            var selected: Locale?
            for candidate in candidates {
                guard let recognizer = SFSpeechRecognizer(locale: candidate), recognizer.isAvailable else { continue }
                recognizer.supportsOnDeviceRecognition = false
                // Same condition the controller checks after disabling local recognition. On the
                // simulator the server recognizer reports unavailable until something (e.g. the
                // keyboard) has woken dictation; the calm launch no longer opens the keyboard.
                print("DICTATION_SERVER_LOCALE \(candidate.identifier) local=\(recognizer.supportsOnDeviceRecognition) serverAvailable=\(recognizer.isAvailable)")
                if !recognizer.supportsOnDeviceRecognition, recognizer.isAvailable { selected = candidate; break }
            }
            guard let selected else { throw XCTSkip("Simulator offers no available server-only English recognizer (broken local assets, or server unavailable before dictation is woken); server route not verified") }
            locale = selected
        }
        // Apple's servers occasionally end a session early (seen: kAFAssistantErrorDomain 209
        // on en-IN). For the server substitution only, one retry of that external service is
        // allowed and logged; every assertion below still applies to the final attempt.
        AudioThread.debugLastRecognizerError.withLock { $0 = nil }
        var attempt = try await dictate(url: url, pace: pace, locale: locale, server: server)
        if server, attempt.controller.hintMessage != nil {
            print("DICTATION_ASR_RETRY fixture=\(fixture) firstAttemptUpdates=\(attempt.updates) hint=\(attempt.controller.hintMessage ?? "")")
            attempt = try await dictate(url: url, pace: pace, locale: locale, server: server)
        }
        let (controller, text, updates, streamedBeforeEnd) = (attempt.controller, attempt.text, attempt.updates, attempt.streamedBeforeEnd)
        #if targetEnvironment(simulator)
        // The simulator can swap its broken local asset (mini.json, kLSRErrorDomain 300) under a
        // server-mode locale mid-run; a recognizer restart then goes local and fails. That run
        // has no working recognizer, so it is not evidence either way. Any other failure fails.
        // Also seen on one simulator: the local speech service refusing to start at all
        // (kAFAssistantErrorDomain 1101) before a single update. Same verdict: no evidence.
        let simulatorServiceError = AudioThread.debugLastRecognizerError.withLock({ $0 })
        if server, controller.hintMessage != nil,
           simulatorServiceError == "kLSRErrorDomain#300" || (simulatorServiceError == "kAFAssistantErrorDomain#1101" && updates == 0) {
            print("DICTATION_ASR fixture=\(fixture) ENVIRONMENT-INVALID updates=\(updates) error=\(simulatorServiceError ?? "none")")
            throw XCTSkip("Simulator speech service failed (\(simulatorServiceError ?? "")); server route not verified this run; not a pass")
        }
        #endif
        print("DICTATION_ASR fixture=\(fixture) recognizer=\(controller.recognizerUsed ?? "none") updates=\(updates) hint=\(controller.hintMessage ?? "none") text=\(text)")
        XCTAssertNil(controller.hintMessage)
        XCTAssertTrue(text.lowercased().contains("grateful"), "Must recognize fixture words")
        if pace == .realtime { XCTAssertTrue(streamedBeforeEnd, "Words must appear while audio is still streaming") }
        if fixture != "short" { XCTAssertTrue(text.lowercased().contains("outside"), "Second sentence after pause must survive") }
        if fixture == "long" {
            XCTAssertGreaterThan(text.split(whereSeparator: \.isWhitespace).count, 100, "Must continue across the 60-second boundary")
            XCTAssertTrue(text.lowercased().contains("final sentence after one minute"), "The unique tail beyond 60 seconds must survive, not just the first cycle")
        }
        XCTAssertFalse(controller.isListening)
        XCTAssertFalse(controller.isFinishing)
    }

    private struct Attempt { let controller: DictationController; let text: String; let updates: Int; let streamedBeforeEnd: Bool }

    @MainActor private func dictate(url: URL, pace: FixtureDictationSource.Pace, locale: Locale, server: Bool) async throws -> Attempt {
        let controller = DictationController(audioSource: FixtureDictationSource(url: url, pace: pace), locale: locale)
        controller.allowServerRecognitionForTesting = server
        var text = ""
        var updates = 0
        var streamedBeforeEnd = false
        let started = ContinuousClock.now
        controller.toggle(currentText: text, selection: NSRange(location: 0, length: 0)) { range, replacement in
            text = (text as NSString).replacingCharacters(in: range, with: replacement)
            updates += 1
            if controller.isListening, !text.isEmpty { streamedBeforeEnd = true }
        }
        while controller.isListening || controller.isFinishing {
            if started.duration(to: .now) > .seconds(95) { controller.cancel(); XCTFail("Dictation stuck after fixture EOF"); break }
            try await Task.sleep(for: .milliseconds(20))
        }
        return Attempt(controller: controller, text: text, updates: updates, streamedBeforeEnd: streamedBeforeEnd)
    }

    /// Advertised capability was a false positive on iOS 26.5. Actually ask the
    /// framework to recognize a file before declaring its missing asset a skip.
    @MainActor private func proveSimulatorHasOnDeviceAssets() async throws {
        let auth = await AudioThread.requestSpeechAuthorization()
        guard auth == .authorized else { throw XCTSkip("Speech consent denied: real on-device ASR not verified") }
        let recognizer = try XCTUnwrap(SFSpeechRecognizer(locale: Locale(identifier: "en-US")))
        guard recognizer.isAvailable, recognizer.supportsOnDeviceRecognition else { throw XCTSkip("No on-device SFSpeech: not verified") }
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "dictation-short", withExtension: "wav"))
        let request = SFSpeechURLRecognitionRequest(url: url)
        request.requiresOnDeviceRecognition = true
        let result = expectation(description: "real framework control")
        let state = DictationControlResult()
        let task = recognizer.recognitionTask(with: request, resultHandler: makeControlHandler(state, result))
        await fulfillment(of: [result], timeout: 20)
        task.cancel()
        let outcome = state.read()
        if outcome.missingAsset {
            throw XCTSkip("Actual on-device control failed: kLSRErrorDomain 300, mini.json cannot initialize. No on-device ASR pass.")
        }
        XCTAssertFalse(outcome.text.isEmpty, "Unexpected real recognizer failure: \(outcome.error)")
    }
}

private final class DictationControlResult: @unchecked Sendable {
    private let lock = NSLock()
    private var text = ""
    private var error = ""
    private var missingAsset = false
    private var ended = false
    func read() -> (text: String, error: String, missingAsset: Bool) { lock.withLock { (text, error, missingAsset) } }
    func update(_ result: SFSpeechRecognitionResult?, error: Error?, done: XCTestExpectation) {
        lock.withLock {
            if let result { text = result.bestTranscription.formattedString }
            if let error {
                let ns = error as NSError
                self.error = ns.description
                missingAsset = ns.domain == "kLSRErrorDomain" && ns.code == 300 && ns.description.contains("mini.json")
                print("DICTATION_ASR_CONTROL_ERROR \(ns)")
            }
            if (result?.isFinal == true || error != nil), !ended { ended = true; done.fulfill() }
        }
    }
}
private func makeControlHandler(_ state: DictationControlResult, _ done: XCTestExpectation) -> (SFSpeechRecognitionResult?, Error?) -> Void {
    { result, error in state.update(result, error: error, done: done) }
}
#endif
