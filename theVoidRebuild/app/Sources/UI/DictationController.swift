import Synchronization
import AVFAudio
import Foundation
import Speech
import UIKit

/// One capture source, one recognizer at a time, one replaceable text hypothesis.
/// Audio exists only in memory, with replay bounded to the current 45-second cycle.
@MainActor @Observable final class DictationController {
    private(set) var isListening = false
    private(set) var isFinishing = false
    private(set) var hintMessage: String?
    private(set) var recognizerUsed: String?
    var desiredSelection: NSRange { merge.selection }

    private let suppliedSource: (any DictationAudioSource)?
    private let locale: Locale
    private let requestMicrophonePermission: @MainActor () async -> Bool
    private let requestSpeechPermission: @MainActor () async -> SFSpeechRecognizerAuthorizationStatus
    private var source: (any DictationAudioSource)?
    private var lifecycleObserver: DictationLifecycleObserver?
    private var activeTask: Task<Void, Never>?
    private var resultsTask: Task<Void, Never>?
    private var switchingTask: Task<Void, Never>?
    private var deadline: Task<Void, Never>?
    private var rotationDeadline: Task<Void, Never>?
    private var firstResultDeadline: Task<Void, Never>?
    private var generation = 0
    private var cycle = 0
    private var hasReceivedTranscript = false
    private var switching = false
    private var rotating = false
    private var packets: [DictationAudioPacket] = []
    private var pending: [DictationAudioPacket] = []
    private var cycleSeconds = 0.0
    private var inputConverter: AudioFormatConverterBox?
    private var analyzerConverter: AudioFormatConverterBox?
    private var speechAnalyzer: SpeechAnalyzer?
    private var inputContinuation: AsyncStream<AnalyzerInput>.Continuation?
    private var legacyRecognizer: SFSpeechRecognizer?
    private var recognitionTask: SFSpeechRecognitionTask?
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var merge = DictationTextMerge(text: "", selection: NSRange(location: 0, length: 0))
    private var applyEdit: ((NSRange, String) -> Void)?

    #if DEBUG
    // Test-only server substitution for synthetic fixtures. Release always requires on-device ASR.
    var allowServerRecognitionForTesting = false
    var useLegacyRecognizerForTesting = false
    #endif

    init(audioSource: (any DictationAudioSource)? = nil, locale: Locale = .current,
         requestMicrophonePermission: @escaping @MainActor () async -> Bool = { await AVAudioApplication.requestRecordPermission() },
         requestSpeechPermission: @escaping @MainActor () async -> SFSpeechRecognizerAuthorizationStatus = { await AudioThread.requestSpeechAuthorization() }) {
        suppliedSource = audioSource
        self.locale = locale
        self.requestMicrophonePermission = requestMicrophonePermission
        self.requestSpeechPermission = requestSpeechPermission
    }

    func toggle(currentText: String, selection: NSRange, applyEdit: @escaping (NSRange, String) -> Void) {
        guard !isFinishing else { return }
        if isListening { stop(); return }
        isListening = true // Includes permissions and setup: a second tap always stops.
        hintMessage = nil
        recognizerUsed = nil
        hasReceivedTranscript = false
        merge = DictationTextMerge(text: currentText, selection: selection)
        self.applyEdit = applyEdit
        let session = generation
        lifecycleObserver = DictationLifecycleObserver { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.generation == session, self.isListening || self.isFinishing else { return }
                self.hintMessage = "Dictation stopped. Your words are kept."
                self.cancel()
            }
        }
        activeTask = Task { [weak self] in
            guard let self, self.valid(session) else { return }
            let source = self.suppliedSource ?? MicrophoneDictationSource()
            self.source = source
            if source.requiresMicrophonePermission {
                let granted = await self.requestMicrophonePermission()
                guard self.valid(session) else { return }
                guard granted else { self.fail("Microphone access is off. Enable it in Settings to dictate."); return }
            }
            do {
                let stream = try source.start()
                for try await packet in stream {
                    guard self.valid(session) else { return }
                    if self.inputConverter == nil {
                        let normalized = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!
                        self.inputConverter = AudioFormatConverterBox(from: packet.buffer.format, to: normalized)
                        try await self.configureRecognizer(format: normalized, session: session)
                    }
                    guard self.valid(session) else { return }
                    guard let converted = self.inputConverter?.convert(packet.buffer) else {
                        self.fail("Couldn't read the microphone audio. Tap the mic to try again."); return
                    }
                    self.ingest(DictationAudioPacket(buffer: converted))
                }
                guard self.valid(session) else { return }
                self.stop() // Empty/silent files have a finite end, just like a mic stop.
            } catch is CancellationError { }
            catch {
                #if DEBUG
                print("DICTATION_START_ERROR \(error)")
                #endif
                if self.valid(session) { self.fail("Couldn't start dictation. Your words are kept. Try again.") } }
        }
    }

    static func warmUpIfAuthorized() { DictationAnalyzerWarmup.warmUpIfAuthorized() }

    private func valid(_ session: Int) -> Bool { generation == session && isListening && !Task.isCancelled }

    func noteUserEdit(range: NSRange, replacement: String) {
        guard isListening || isFinishing else { return }
        merge.noteUserEdit(range: range, replacement: replacement)
    }
    func noteUserEdit(range: NSRange, replacementLength: Int) {
        guard isListening || isFinishing else { return }
        merge.noteUserEdit(range: range, replacementLength: replacementLength)
    }

    func finish() async {
        stop()
        while isFinishing, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(10)) }
    }

    func stop() {
        guard isListening else { return }
        isListening = false
        source?.stop()
        guard hasReceivedTranscript || recognitionRequest != nil || speechAnalyzer != nil else { cancel(); return }
        isFinishing = true
        if !rotating && !switching { drainRecognizer() }
        let session = generation
        deadline = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2))
            guard !Task.isCancelled, let self, self.generation == session else { return }
            self.cancel() // Preserve the latest displayed hypothesis if no final ever arrives.
        }
    }

    private func drainRecognizer() {
        recognitionRequest?.endAudio()
        inputContinuation?.finish()
        inputContinuation = nil
        if let analyzer = speechAnalyzer {
            let session = generation
            switchingTask = Task { [weak self] in
                do { try await analyzer.finalizeAndFinishThroughEndOfInput() } catch { }
                guard let self, self.generation == session else { return }
                await self.resultsTask?.value
                guard self.generation == session, self.speechAnalyzer === analyzer else { return }
                if !self.hasReceivedTranscript { await self.fallbackToLegacy(session: session) }
                else { self.cancel() }
            }
        } else if recognitionRequest == nil { activeTask?.cancel() }
    }

    func cancel() {
        generation += 1
        lifecycleObserver = nil
        isListening = false
        isFinishing = false
        deadline?.cancel(); deadline = nil
        rotationDeadline?.cancel(); rotationDeadline = nil
        firstResultDeadline?.cancel(); firstResultDeadline = nil
        activeTask?.cancel(); activeTask = nil
        resultsTask?.cancel(); resultsTask = nil
        switchingTask?.cancel(); switchingTask = nil
        source?.stop(); source = nil
        inputContinuation?.finish(); inputContinuation = nil
        if let analyzer = speechAnalyzer { Task { await analyzer.cancelAndFinishNow() } }
        speechAnalyzer = nil
        recognitionRequest?.endAudio(); recognitionRequest = nil
        recognitionTask?.cancel(); recognitionTask = nil
        legacyRecognizer = nil
        inputConverter = nil; analyzerConverter = nil
        packets.removeAll(); pending.removeAll(); cycleSeconds = 0
        switching = false; rotating = false
        applyEdit = nil
    }

    private func fail(_ message: String) { hintMessage = message; cancel() }

    private func configureRecognizer(format: AVAudioFormat, session: Int) async throws {
        var tryAnalyzer = true
        #if DEBUG
        tryAnalyzer = !useLegacyRecognizerForTesting && !allowServerRecognitionForTesting
        #endif
        if tryAnalyzer, await startAnalyzer(format: format, session: session) { return }
        guard generation == session, isListening || isFinishing, !Task.isCancelled else { throw CancellationError() }
        try await startLegacy(session: session)
    }

    private func startAnalyzer(format: AVAudioFormat, session: Int) async -> Bool {
        guard let prepared = await DictationStartupDeadline.run(within: .milliseconds(1500), operation: {
            await DictationAnalyzerWarmup.prepare(locale: self.locale)
        }, onLateResult: { DictationAnalyzerWarmup.keep($0) }) else { return false }
        let analyzer = prepared.analyzer
        let transcriber = prepared.transcriber
        let target = prepared.format
        guard generation == session, isListening || isFinishing, !Task.isCancelled else { await analyzer.cancelAndFinishNow(); return false }
        do {
            let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
            speechAnalyzer = analyzer
            inputContinuation = continuation
            analyzerConverter = AudioFormatConverterBox(from: format, to: target)
            recognizerUsed = "SpeechTranscriber (on-device)"
            try await analyzer.start(inputSequence: stream)
            scheduleFirstResultDeadline(for: analyzer)
            resultsTask = Task { [weak self] in
                do {
                    for try await result in transcriber.results {
                        guard let self, self.generation == session, self.speechAnalyzer === analyzer else { return }
                        self.receiveAnalyzerTranscript(String(result.text.characters), isFinal: result.isFinal)
                    }
                    guard let self, self.generation == session, self.isListening, !self.rotating else { return }
                    await self.fallbackToLegacy(session: session)
                } catch {
                    guard let self, self.generation == session, !Task.isCancelled else { return }
                    await self.fallbackToLegacy(session: session)
                }
            }
            return true
        } catch {
            inputContinuation?.finish(); inputContinuation = nil
            speechAnalyzer = nil
            await analyzer.cancelAndFinishNow()
            return false
        }
    }

    /// nil is the no-module lifecycle seam: it exercises the same timer/fallback
    /// without pretending that a synthetic callback is real recognition.
    func scheduleFirstResultDeadline(for analyzer: SpeechAnalyzer?, within limit: Duration = .milliseconds(1500)) {
        let session = generation
        firstResultDeadline = Task { [weak self] in
            try? await Task.sleep(for: limit)
            guard !Task.isCancelled, let self, self.generation == session, self.speechAnalyzer === analyzer else { return }
            // Detach this completed timer before fallback cancels other deadlines.
            self.firstResultDeadline = nil
            await self.fallbackToLegacy(session: session)
        }
    }

    func receiveAnalyzerTranscript(_ piece: String, isFinal: Bool) {
        guard isListening || isFinishing,
              !piece.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        firstResultDeadline?.cancel(); firstResultDeadline = nil
        hasReceivedTranscript = true
        applyStreamedTranscript(merge.analyzerTranscript(piece, isFinal: isFinal))
    }

    /// Keep capture and its editable hypothesis while the recognizer changes.
    func prepareAnalyzerFallback() {
        switching = true
        firstResultDeadline?.cancel(); firstResultDeadline = nil
        inputContinuation?.finish(); inputContinuation = nil
        speechAnalyzer = nil
    }

    private func fallbackToLegacy(session: Int) async {
        guard generation == session, isListening || isFinishing, !switching else { return }
        let previous = speechAnalyzer
        prepareAnalyzerFallback()
        if let previous {
            await previous.cancelAndFinishNow()
            DictationAnalyzerWarmup.warmUpIfAuthorized()
        }
        do {
            try await startLegacy(session: session)
            guard generation == session else { return }
            // Replay only this cycle. Legacy's cumulative hypothesis replaces the same
            // span as the analyzer, including earlier finalized pieces and manual edits.
            for packet in packets { recognitionRequest?.append(packet.buffer) }
            switching = false
            if isFinishing { recognitionRequest?.endAudio() }
        } catch {
            guard generation == session else { return }
            fail("On-device dictation stopped. Your words are kept. Tap the mic to try again.")
        }
    }

    private func startLegacy(session: Int) async throws {
        print("DICTATION_STAGE speechAuthorizationRequest")
        let auth = await requestSpeechPermission()
        print("DICTATION_STAGE speechAuthorization=\(auth.rawValue)")
        guard generation == session, isListening || isFinishing, !Task.isCancelled else { throw CancellationError() }
        guard auth == .authorized else {
            fail("Speech recognition is off. Enable it in Settings to dictate.")
            throw CancellationError()
        }
        let recognizer = SFSpeechRecognizer(locale: locale)
        var requireOnDevice = true
        #if DEBUG
        requireOnDevice = !allowServerRecognitionForTesting
        #endif
        #if DEBUG
        if allowServerRecognitionForTesting {
            recognizer?.supportsOnDeviceRecognition = false
            print("DICTATION_SERVER capabilityAfterDisable=\(recognizer?.supportsOnDeviceRecognition ?? true)")
        }
        #endif
        guard let recognizer, recognizer.isAvailable, !requireOnDevice || recognizer.supportsOnDeviceRecognition else {
            throw CocoaError(.featureUnsupported)
        }
        legacyRecognizer = recognizer
        recognizerUsed = requireOnDevice ? "SFSpeechRecognizer (on-device)" : "SFSpeechRecognizer (SERVER TEST SUBSTITUTION)"
        startLegacyRequest(recognizer, requireOnDevice: requireOnDevice)
    }

    private func startLegacyRequest(_ recognizer: SFSpeechRecognizer, requireOnDevice: Bool) {
        cycle += 1
        let cycle = cycle
        let session = generation
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = requireOnDevice
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        recognitionRequest = request
        recognitionTask = recognizer.recognitionTask(with: request, resultHandler: AudioThread.recognitionHandler { [weak self] text, final, error in
            Task { @MainActor [weak self] in
                guard let self, self.generation == session, self.cycle == cycle else { return }
                self.receiveLegacyTranscript(text, isFinal: final, hadError: error)
            }
        })
    }

    private func ingest(_ packet: DictationAudioPacket) {
        if rotating { pending.append(packet); return }
        if cycleSeconds >= 45 {
            rotating = true
            pending.append(packet)
            recognitionRequest?.endAudio()
            if let analyzer = speechAnalyzer {
                let session = generation
                inputContinuation?.finish(); inputContinuation = nil
                switchingTask = Task { [weak self] in
                    do { try await analyzer.finalizeAndFinishThroughEndOfInput() }
                    catch { }
                    guard let self, self.generation == session else { return }
                    await self.resultsTask?.value
                    guard self.generation == session else { return }
                    self.speechAnalyzer = nil
                    self.merge.commit()
                    self.packets.removeAll(); self.cycleSeconds = 0
                    self.hasReceivedTranscript = false
                    do {
                        let format = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!
                        try await self.configureRecognizer(format: format, session: session)
                        guard self.generation == session else { return }
                        let queued = self.pending; self.pending.removeAll()
                        self.rotating = false
                        self.rotationDeadline?.cancel(); self.rotationDeadline = nil
                        for packet in queued { self.ingest(packet) }
                        if self.isFinishing { self.drainRecognizer() }
                    } catch { self.fail("Dictation stopped. Your words are kept. Tap the mic to continue.") }
                }
            }
            let session = generation
            rotationDeadline = Task { [weak self] in
                try? await Task.sleep(for: .seconds(3))
                guard !Task.isCancelled, let self, self.generation == session, self.rotating else { return }
                self.fail("Dictation stopped. Your words are kept. Tap the mic to continue.")
            }
            return
        }
        packets.append(packet)
        cycleSeconds += packet.duration
        guard !switching else { return }
        if let continuation = inputContinuation, let converted = analyzerConverter?.convert(packet.buffer) {
            continuation.yield(AnalyzerInput(buffer: converted))
        } else { recognitionRequest?.append(packet.buffer) }
    }

    /// Shared by real framework delivery and deterministic session/merge regression tests.
    func receiveLegacyTranscript(_ transcript: String?, isFinal: Bool, hadError: Bool) {
        guard isListening || isFinishing else { return }
        if let transcript { hasReceivedTranscript = true; applyStreamedTranscript(transcript) }
        if hadError { fail("Dictation stopped. Your words are kept. Tap the mic to try again."); return }
        guard isFinal else { return }
        if isFinishing, pending.isEmpty { cancel(); return }
        merge.commit()
        packets.removeAll(); cycleSeconds = 0
        rotating = false
        rotationDeadline?.cancel(); rotationDeadline = nil
        guard let recognizer = legacyRecognizer else { return } // Callback-only state tests.
        var requireOnDevice = true
        #if DEBUG
        requireOnDevice = !allowServerRecognitionForTesting
        #endif
        startLegacyRequest(recognizer, requireOnDevice: requireOnDevice)
        let queued = pending; pending.removeAll()
        for packet in queued { ingest(packet) }
        if isFinishing { recognitionRequest?.endAudio() }
    }

    private func applyStreamedTranscript(_ raw: String) {
        let edit = merge.receive(raw)
        applyEdit?(edit.range, edit.replacement)
    }
}

// MARK: - Audio Thread Helpers (nonisolated for Swift 6 strict concurrency)

/// Every callback the audio/speech frameworks invoke off the main thread is built here.
/// A closure literal written inside the @MainActor controller inherits main-actor
/// isolation, and Swift 6 traps (`_dispatch_assert_queue_fail`) when the realtime audio
/// thread calls it. That was the TestFlight 2612140941 dictation crash.
enum AudioThread {
    static func analyzerTap(_ converter: AudioFormatConverterBox,
                            _ continuation: AsyncStream<AnalyzerInput>.Continuation) -> AVAudioNodeTapBlock {
        { buffer, _ in
            if let converted = converter.convert(buffer) {
                continuation.yield(AnalyzerInput(buffer: converted))
            }
        }
    }

    static func requestTap(_ box: UncheckedSendableBox<SFSpeechAudioBufferRecognitionRequest>) -> AVAudioNodeTapBlock {
        { buffer, _ in box.value.append(buffer) }
    }

    #if DEBUG
    /// Test diagnostics only: the last recognizer error as "domain#code".
    static let debugLastRecognizerError = Mutex<String?>(nil)
    #endif

    static func recognitionHandler(
        _ deliver: @escaping @Sendable (_ transcript: String?, _ isFinal: Bool, _ hadError: Bool) -> Void
    ) -> (SFSpeechRecognitionResult?, (any Error)?) -> Void {
        { result, error in
            #if DEBUG
            if let error {
                print("DICTATION_RECOGNIZER_ERROR \(error as NSError)")
                AudioThread.debugLastRecognizerError.withLock { $0 = (error as NSError).domain + "#" + String((error as NSError).code) }
            }
            #endif
            deliver(result?.bestTranscription.formattedString, result?.isFinal ?? false, error != nil)
        }
    }

    static func requestSpeechAuthorization() async -> SFSpeechRecognizerAuthorizationStatus {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status)
            }
        }
    }
}

final class UncheckedSendableBox<T>: @unchecked Sendable {
    let value: T
    init(value: T) { self.value = value }
}

final class AudioFormatConverterBox: @unchecked Sendable {
    // Touched only from the single audio tap thread.
    private var converter: AVAudioConverter?
    private var sourceFormat: AVAudioFormat
    private let targetFormat: AVAudioFormat

    init(from source: AVAudioFormat, to target: AVAudioFormat) {
        self.targetFormat = target
        self.sourceFormat = source
        self.converter = source == target ? nil : AVAudioConverter(from: source, to: target)
    }

    func convert(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        // The hardware format can differ from what the input node reported before the
        // engine started (seen: 44.1 kHz reported, 48 kHz delivered). Follow the buffers.
        if buffer.format != sourceFormat {
            sourceFormat = buffer.format
            converter = buffer.format == targetFormat ? nil : AVAudioConverter(from: buffer.format, to: targetFormat)
        }
        guard let converter else { return buffer.format == targetFormat ? buffer : nil }
        let ratio = targetFormat.sampleRate / max(1, buffer.format.sampleRate)
        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 16
        guard let outBuffer = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: capacity) else {
            return nil
        }
        var consumed = false
        var error: NSError?
        converter.convert(to: outBuffer, error: &error) { _, outStatus in
            if consumed {
                outStatus.pointee = .noDataNow
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return buffer
        }
        return error == nil && outBuffer.frameLength > 0 ? outBuffer : nil
    }
}

/// Notification delivery is allowed on any thread. Like audio callbacks, this
/// closure is created outside the MainActor controller; state changes hop back.
private final class DictationLifecycleObserver: @unchecked Sendable {
    private let tokens: [NSObjectProtocol]
    init(_ stopped: @escaping @Sendable () -> Void) {
        tokens = [UIApplication.didEnterBackgroundNotification, AVAudioSession.interruptionNotification,
                  AVAudioSession.routeChangeNotification].map { name in
            NotificationCenter.default.addObserver(forName: name, object: nil, queue: nil) { notification in
                if name == AVAudioSession.routeChangeNotification {
                    guard let raw = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt,
                          let reason = AVAudioSession.RouteChangeReason(rawValue: raw),
                          [.oldDeviceUnavailable, .newDeviceAvailable, .noSuitableRouteForCategory, .routeConfigurationChange].contains(reason) else { return }
                }
                if name == AVAudioSession.interruptionNotification,
                   let raw = notification.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
                   raw != AVAudioSession.InterruptionType.began.rawValue { return }
                stopped()
            }
        }
    }
    deinit { for token in tokens { NotificationCenter.default.removeObserver(token) } }
}
