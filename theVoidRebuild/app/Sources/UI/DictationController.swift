import AVFAudio
import Foundation
import Speech

/// On-device streaming dictation controller.
/// Uses iOS 26 `SpeechAnalyzer`/`SpeechTranscriber` when available & installed,
/// falling back to on-device `SFSpeechRecognizer` (`requiresOnDeviceRecognition = true`).
/// Audio is never written to disk. Permissions are requested only when the user taps the mic.
@MainActor
@Observable
final class DictationController {
    private(set) var isListening = false
    private(set) var isFinishing = false
    var desiredSelection: NSRange { merge.selection }
    private(set) var hintMessage: String?

    private var audioEngine: AVAudioEngine?
    private var activeTask: Task<Void, Never>?
    private var finishDeadline: Task<Void, Never>?
    private var hasReceivedTranscript = false
    private var recognitionTask: SFSpeechRecognitionTask?
    private var legacyRecognizer: SFSpeechRecognizer?
    private let requestRouter = DictationRequestRouter()
    private var generation = 0
    private var legacyCycle = 0
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var speechAnalyzer: SpeechAnalyzer?
    private var inputContinuation: AsyncStream<AnalyzerInput>.Continuation?

    private var merge = DictationTextMerge(text: "", selection: NSRange(location: 0, length: 0))
    private var applyEdit: ((_ range: NSRange, _ replacement: String) -> Void)?

    func toggle(
        currentText: String,
        selection: NSRange,
        applyEdit: @escaping (_ range: NSRange, _ replacement: String) -> Void
    ) {
        guard !isFinishing else { return }
        if isListening {
            stop()
        } else {
            hintMessage = nil
            start(currentText: currentText, selection: selection, applyEdit: applyEdit)
        }
    }

    /// End capture, then retain the decoder until its final result (bounded to 2 s).
    func finish() async {
        if isListening { stop() }
        while isFinishing, !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(10))
        }
    }

    func stop() {
        guard isListening else { return }
        isListening = false
        guard hasReceivedTranscript || recognitionRequest != nil || speechAnalyzer != nil else {
            cancel()
            return
        }
        isFinishing = true
        stopAudioInput()
        recognitionRequest?.endAudio()
        inputContinuation?.finish()
        inputContinuation = nil
        if let analyzer = speechAnalyzer {
            Task { [weak self] in
                try? await analyzer.finalizeAndFinishThroughEndOfInput()
                guard let self, self.speechAnalyzer === analyzer else { return }
                self.cancel()
            }
        } else if recognitionRequest == nil {
            // Deterministic callback ingress has no framework task to keep alive.
            activeTask?.cancel()
        }
        finishDeadline = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2))
            guard !Task.isCancelled else { return }
            self?.cancel()
        }
    }

    private func stopAudioInput() {
        if let engine = audioEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            audioEngine = nil
        }
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    func noteUserEdit(range: NSRange, replacement: String) {
        guard isListening else { return }
        merge.noteUserEdit(range: range, replacement: replacement)
    }

    /// Immediate lifecycle cancellation keeps the displayed partial, releases all resources.
    func cancel() {
        isListening = false
        isFinishing = false
        finishDeadline?.cancel()
        finishDeadline = nil
        activeTask?.cancel()
        activeTask = nil

        inputContinuation?.finish()
        inputContinuation = nil

        if let engine = audioEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            audioEngine = nil
        }

        requestRouter.set(nil)
        recognitionRequest?.endAudio()
        recognitionRequest = nil
        legacyRecognizer = nil
        generation += 1
        recognitionTask?.cancel()
        recognitionTask = nil

        if let analyzer = speechAnalyzer {
            speechAnalyzer = nil
            Task { await analyzer.cancelAndFinishNow() }
        }

        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        applyEdit = nil
    }

    /// Called when the user types or deletes inside the field while dictation is live.
    func noteUserEdit(range: NSRange, replacementLength: Int) {
        guard isListening else { return }
        merge.noteUserEdit(range: range, replacementLength: replacementLength)
    }

    private func start(
        currentText: String,
        selection: NSRange,
        applyEdit: @escaping (_ range: NSRange, _ replacement: String) -> Void
    ) {
        // Startup is already an active, stoppable session, before any suspension.
        isListening = true
        merge = DictationTextMerge(text: currentText, selection: selection)
        self.applyEdit = applyEdit
        hasReceivedTranscript = false

        activeTask = Task { [weak self] in
            guard let self, !Task.isCancelled else { return }
            let micGranted = await AVAudioApplication.requestRecordPermission()
            guard !Task.isCancelled else { return }
            guard micGranted else {
                self.hintMessage = "Microphone access is off. Enable it in Settings to dictate."
                self.stop()
                return
            }

            if await self.tryStartSpeechAnalyzer() {
                return
            }
            guard !Task.isCancelled else { return }
            await self.startLegacyOnDeviceRecognizer()
        }
    }

    // MARK: - iOS 26 SpeechAnalyzer / SpeechTranscriber

    private func tryStartSpeechAnalyzer() async -> Bool {
        guard SpeechTranscriber.isAvailable else { return false }
        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: .current) else {
            return false
        }

        let transcriber = SpeechTranscriber(locale: locale, preset: .progressiveTranscription)
        let status = await AssetInventory.status(forModules: [transcriber])
        guard status == .installed else {
            // Don't block a live tap on a model download: fall back now, and fetch the
            // native model in the background so the next tap uses SpeechAnalyzer.
            if status != .unsupported,
               let request = try? await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                Task.detached(priority: .utility) { try? await request.downloadAndInstall() }
            }
            return false
        }

        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: .duckOthers)
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let engine = AVAudioEngine()
            let inputNode = engine.inputNode
            let naturalFormat = inputNode.outputFormat(forBus: 0)
            guard naturalFormat.sampleRate > 0, naturalFormat.channelCount > 0 else {
                return false
            }

            let targetFormat = await SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: [transcriber],
                considering: naturalFormat
            ) ?? naturalFormat

            let analyzer = SpeechAnalyzer(modules: [transcriber])
            try await analyzer.prepareToAnalyze(in: targetFormat)

            let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
            let converterBox = AudioFormatConverterBox(from: naturalFormat, to: targetFormat)

            inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil,
                                 block: AudioThread.analyzerTap(converterBox, continuation))

            engine.prepare()
            try engine.start()

            self.audioEngine = engine
            self.speechAnalyzer = analyzer
            self.inputContinuation = continuation
            self.isListening = true

            try await analyzer.start(inputSequence: stream)

            for try await result in transcriber.results {
                guard !Task.isCancelled, self.isListening || self.isFinishing else { break }
                let piece = String(result.text.characters)
                self.receiveAnalyzerTranscript(piece, isFinal: result.isFinal)
            }
            return true
        } catch {
            prepareAnalyzerFallback()
            return false
        }
    }

    func receiveAnalyzerTranscript(_ piece: String, isFinal: Bool) {
        guard isListening || isFinishing else { return }
        hasReceivedTranscript = true
        applyStreamedTranscript(merge.analyzerTranscript(piece, isFinal: isFinal))
    }

    func prepareAnalyzerFallback() {
        inputContinuation?.finish()
        inputContinuation = nil
        audioEngine?.inputNode.removeTap(onBus: 0)
        audioEngine?.stop()
        audioEngine = nil
        speechAnalyzer = nil
        isListening = false
    }

    // MARK: - Fallback: SFSpeechRecognizer (strictly on-device)

    private func startLegacyOnDeviceRecognizer() async {
        let authStatus = await Self.requestSpeechAuthorization()
        guard !Task.isCancelled else { return }
        guard authStatus == .authorized else {
            hintMessage = "Speech recognition is off. Enable it in Settings to dictate."
            stop()
            return
        }

        guard let recognizer = SFSpeechRecognizer(locale: .current),
              recognizer.isAvailable,
              recognizer.supportsOnDeviceRecognition else {
            hintMessage = "On-device dictation isn't available right now."
            stop()
            return
        }

        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement, options: .duckOthers)
            try session.setActive(true, options: .notifyOthersOnDeactivation)

            let request = SFSpeechAudioBufferRecognitionRequest()
            request.requiresOnDeviceRecognition = true
            request.shouldReportPartialResults = true
            request.addsPunctuation = true

            let engine = AVAudioEngine()
            let inputNode = engine.inputNode
            let format = inputNode.outputFormat(forBus: 0)
            guard format.sampleRate > 0, format.channelCount > 0 else {
                hintMessage = "Microphone isn't available right now."
                stop()
                return
            }

            requestRouter.set(request)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil,
                                 block: requestRouter.tap())

            engine.prepare()
            try engine.start()

            self.audioEngine = engine
            self.recognitionRequest = request
            self.isListening = true

            self.legacyRecognizer = recognizer
            installLegacyCallback(recognizer, request: request)

        } catch {
            hintMessage = "Couldn't start dictation. Try again."
            stop()
        }
    }

    private func installLegacyCallback(_ recognizer: SFSpeechRecognizer, request: SFSpeechAudioBufferRecognitionRequest) {
        legacyCycle += 1
        let cycle = legacyCycle
        let session = generation
        recognitionTask = recognizer.recognitionTask(with: request, resultHandler: AudioThread.recognitionHandler { [weak self] text, final, error in
            Task { @MainActor [weak self] in
                guard let self, self.generation == session, self.legacyCycle == cycle else { return }
                self.receiveLegacyTranscript(text, isFinal: final, hadError: error)
            }
        })
    }

    private func continueLegacyUtterance() {
        merge.commit()
        guard let recognizer = legacyRecognizer else { return } // deterministic callback ingress
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.addsPunctuation = true
        recognitionRequest = request
        requestRouter.set(request)
        installLegacyCallback(recognizer, request: request)
    }

    /// The same ingress used by the real framework callback and deterministic merge/lifecycle tests.
    func receiveLegacyTranscript(_ transcript: String?, isFinal: Bool, hadError: Bool) {
        guard isListening || isFinishing else { return }
        if let transcript {
            hasReceivedTranscript = true
            applyStreamedTranscript(transcript)
        }
        if hadError {
            hintMessage = "Dictation stopped. Your words are kept. Tap the mic to try again."
            cancel()
        } else if isFinal {
            if isFinishing { cancel() }
            else { continueLegacyUtterance() }
        }
    }

    private func applyStreamedTranscript(_ raw: String) {
        let edit = merge.receive(raw)
        applyEdit?(edit.range, edit.replacement)
    }

    private static func requestSpeechAuthorization() async -> SFSpeechRecognizerAuthorizationStatus {
        await AudioThread.requestSpeechAuthorization()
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

    static func recognitionHandler(
        _ deliver: @escaping @Sendable (_ transcript: String?, _ isFinal: Bool, _ hadError: Bool) -> Void
    ) -> (SFSpeechRecognitionResult?, (any Error)?) -> Void {
        { result, error in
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
