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
            guard let self else { return }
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
            // Don't block a live tap on a large model download; fall back cleanly.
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

            inputNode.installTap(onBus: 0, bufferSize: 1024, format: naturalFormat) { buffer, _ in
                if let converted = converterBox.convert(buffer) {
                    continuation.yield(AnalyzerInput(buffer: converted))
                }
            }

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
            inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
                requestBox.value.append(buffer)
            }

            engine.prepare()
            try engine.start()

            self.audioEngine = engine
            self.recognitionRequest = request
            self.isListening = true

            self.recognitionTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
                let transcript = result?.bestTranscription.formattedString
                let isFinal = result?.isFinal ?? false
                let hadError = error != nil
                Task { @MainActor [weak self] in
                    guard let self, self.isListening else { return }
                    if let transcript {
                        self.applyStreamedTranscript(transcript)
                    }
                    if isFinal || hadError {
                        self.stop()
                    }
                }
            }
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
        applyEdit?(range, replacement)
        dictatedLengthUTF16 = (replacement as NSString).length
    }

    private static func joinSegments(_ prefix: String, _ suffix: String) -> String {
        let a = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = suffix.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        return a + " " + b
    }

    private static func requestSpeechAuthorization() async -> SFSpeechRecognizerAuthorizationStatus {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: status)
            }
        }
    }
}

// MARK: - Audio Thread Helpers (nonisolated for Swift 6 strict concurrency)

private final class UncheckedSendableBox<T>: @unchecked Sendable {
    let value: T
    init(value: T) { self.value = value }
}

private final class AudioFormatConverterBox: @unchecked Sendable {
    private let converter: AVAudioConverter?
    private let targetFormat: AVAudioFormat

    init(from source: AVAudioFormat, to target: AVAudioFormat) {
        self.targetFormat = target
        if source == target {
            self.converter = nil
        } else {
            self.converter = AVAudioConverter(from: source, to: target)
        }
    }

    func convert(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        guard let converter else { return buffer }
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
