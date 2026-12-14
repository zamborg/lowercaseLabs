import AVFAudio
import Foundation
import Speech
import UIKit

@MainActor enum DictationAnalyzerWarmup {
    struct Prepared: @unchecked Sendable {
        let analyzer: SpeechAnalyzer
        let transcriber: SpeechTranscriber
        let format: AVAudioFormat
        let locale: String
    }
    private static var cached: Prepared?
    private static var warming: Task<Void, Never>?

    /// Called only after InputReady. Reading permission state never prompts.
    static func warmUpIfAuthorized() {
        guard warming == nil, cached == nil, UIApplication.shared.applicationState == .active,
              SFSpeechRecognizer.authorizationStatus() == .authorized,
              AVAudioApplication.shared.recordPermission == .granted else { return }
        warming = Task(priority: .utility) {
            if let prepared = await prepare(locale: .current) { keep(prepared) }
            warming = nil
        }
    }

    static func keep(_ prepared: Prepared) {
        guard UIApplication.shared.applicationState == .active else {
            Task { await prepared.analyzer.cancelAndFinishNow() }; return
        }
        if let old = cached { Task { await old.analyzer.cancelAndFinishNow() } }
        cached = prepared
    }

    static func prepare(locale: Locale) async -> Prepared? {
        if let ready = cached, ready.locale == locale.identifier {
            cached = nil
            print("DICTATION_PREPARE cache=warm ms=0")
            return ready
        }
        guard SpeechTranscriber.isAvailable,
              let supported = await SpeechTranscriber.supportedLocale(equivalentTo: locale) else { return nil }
        let transcriber = SpeechTranscriber(locale: supported, preset: .progressiveTranscription)
        let status = await AssetInventory.status(forModules: [transcriber])
        guard status == .installed else {
            if status != .unsupported, let request = try? await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                Task.detached(priority: .utility) { try? await request.downloadAndInstall() }
            }
            return nil
        }
        let natural = AVAudioFormat(standardFormatWithSampleRate: 16_000, channels: 1)!
        let target = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber], considering: natural) ?? natural
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let start = ContinuousClock.now
        do {
            try await analyzer.prepareToAnalyze(in: target)
            let seconds = start.duration(to: .now).components
            let ms = Double(seconds.seconds) * 1000 + Double(seconds.attoseconds) / 1e15
            print("DICTATION_PREPARE cache=new ms=\(ms)")
            return Prepared(analyzer: analyzer, transcriber: transcriber, format: target, locale: locale.identifier)
        } catch {
            await analyzer.cancelAndFinishNow()
            return nil
        }
    }
}
