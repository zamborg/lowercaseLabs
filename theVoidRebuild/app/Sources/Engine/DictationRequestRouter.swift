import AVFAudio
import Foundation
import Speech

/// The mic tap stays installed across recognizer utterances. Swap the request
/// atomically so a pause/cap never starts a second engine or loses the tap.
final class DictationRequestRouter: @unchecked Sendable {
    private let lock = NSLock()
    private var request: SFSpeechAudioBufferRecognitionRequest?
    func set(_ request: SFSpeechAudioBufferRecognitionRequest?) { lock.withLock { self.request = request } }
    func tap() -> AVAudioNodeTapBlock {
        { [self] buffer, _ in lock.withLock { request?.append(buffer) } }
    }
}
