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
    var desiredSelection: NSRange { NSRange(location: anchorUTF16 + dictatedLengthUTF16, length: 0) }
    private(set) var hintMessage: String?

    private var audioEngine: AVAudioEngine?
    private var activeTask: Task<Void, Never>?
    private var recognitionTask: SFSpeechRecognitionTask?
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var speechAnalyzer: SpeechAnalyzer?
    private var inputContinuation: AsyncStream<AnalyzerInput>.Continuation?

    // Live merge state so typing and streaming dictation mix cleanly.
    private var anchorUTF16: Int = 0
    private var dictatedLengthUTF16: Int = 0
    private var needsLeadingSpace: Bool = false
    private var committedUtterancePrefix: String = ""
    private var ignoredPrefixCount: Int = 0
    private var lastRawTranscript: String = ""
    private var applyEdit: ((_ range: NSRange, _ replacement: String) -> Void)?

    func toggle(
        currentText: String,
        selection: NSRange,
        applyEdit: @escaping (_ range: NSRange, _ replacement: String) -> Void
    ) {
        if isListening {
            stop()
        } else {
            hintMessage = nil
            start(currentText: currentText, selection: selection, applyEdit: applyEdit)
        }
    }

    // API scaffold for synchronous text delivery and final-drain integration.
    // The next red→green change supplies bounded finalization semantics.
    func finish() async { stop() }
    func cancel() { stop() }
    func noteUserEdit(range: NSRange, replacement: String) {
        noteUserEdit(range: range, replacementLength: (replacement as NSString).length)
    }

    func stop() {
        isListening = false
        activeTask?.cancel()
        activeTask = nil

        inputContinuation?.finish()
        inputContinuation = nil

        if let engine = audioEngine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            audioEngine = nil
        }

        recognitionRequest?.endAudio()
        recognitionRequest = nil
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
        let delta = replacementLength - range.length
        let dictEnd = anchorUTF16 + dictatedLengthUTF16

        if range.location + range.length <= anchorUTF16 {
            anchorUTF16 = max(0, anchorUTF16 + delta)
        } else if range.location >= dictEnd {
            // Edit is strictly after the live dictation span.
        } else {
            // User edited inside the live dictation span: freeze already-spoken words
            // so future partials append at the user's cursor without overwriting their edit.
            anchorUTF16 = max(0, range.location + replacementLength)
            dictatedLengthUTF16 = 0
            ignoredPrefixCount = lastRawTranscript.count
            needsLeadingSpace = replacementLength > 0
        }
    }

    private func start(
        currentText: String,
        selection: NSRange,
        applyEdit: @escaping (_ range: NSRange, _ replacement: String) -> Void
    ) {
        // Startup is already an active, stoppable session, before any suspension.
        isListening = true
        let nsText = currentText as NSString
        let clampedLoc = max(0, min(selection.location, nsText.length))
        anchorUTF16 = clampedLoc
        dictatedLengthUTF16 = 0
        committedUtterancePrefix = ""
        ignoredPrefixCount = 0
        lastRawTranscript = ""
        if clampedLoc > 0 {
            let prevChar = nsText.substring(with: NSRange(location: clampedLoc - 1, length: 1))
            needsLeadingSpace = prevChar.rangeOfCharacter(from: .whitespacesAndNewlines) == nil
        } else {
            needsLeadingSpace = false
        }
        self.applyEdit = applyEdit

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
                guard !Task.isCancelled, self.isListening else { break }
                let piece = String(result.text.characters)
                if result.isFinal {
                    let combined = Self.joinSegments(self.committedUtterancePrefix, piece)
                    self.committedUtterancePrefix = combined
                    self.applyStreamedTranscript(combined)
                } else {
                    let combined = Self.joinSegments(self.committedUtterancePrefix, piece)
                    self.applyStreamedTranscript(combined)
                }
            }
            return true
        } catch {
            // Tear down partial state before allowing fallback
            inputContinuation?.finish()
            inputContinuation = nil
            audioEngine?.inputNode.removeTap(onBus: 0)
            audioEngine?.stop()
            audioEngine = nil
            speechAnalyzer = nil
            isListening = false
            return false
        }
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

            let requestBox = UncheckedSendableBox(value: request)
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil,
                                 block: AudioThread.requestTap(requestBox))

            engine.prepare()
            try engine.start()

            self.audioEngine = engine
            self.recognitionRequest = request
            self.isListening = true

            self.recognitionTask = recognizer.recognitionTask(with: request, resultHandler: AudioThread.recognitionHandler { [weak self] transcript, isFinal, hadError in
                Task { @MainActor [weak self] in
                    guard let self, self.isListening else { return }
                    if let transcript {
                        self.applyStreamedTranscript(transcript)
                    }
                    if isFinal || hadError {
                        self.stop()
                    }
                }
            })
        } catch {
            hintMessage = "Couldn't start dictation. Try again."
            stop()
        }
    }

    private func applyStreamedTranscript(_ raw: String) {
        lastRawTranscript = raw
        let effective: String
        if ignoredPrefixCount > 0 {
            if raw.count >= ignoredPrefixCount {
                let idx = raw.index(raw.startIndex, offsetBy: ignoredPrefixCount)
                effective = String(raw[idx...]).trimmingCharacters(in: .whitespaces)
            } else {
                effective = raw
            }
        } else {
            effective = raw
        }

        let replacement: String
        if effective.isEmpty {
            replacement = ""
        } else if needsLeadingSpace {
            replacement = " " + effective
        } else {
            replacement = effective
        }

        let range = NSRange(location: anchorUTF16, length: dictatedLengthUTF16)
        dictatedLengthUTF16 = (replacement as NSString).length
        applyEdit?(range, replacement)
    }

    private static func joinSegments(_ prefix: String, _ suffix: String) -> String {
        let a = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = suffix.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        return a + " " + b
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
