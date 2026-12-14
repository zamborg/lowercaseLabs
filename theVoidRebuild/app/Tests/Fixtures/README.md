Synthetic English dictation fixtures (Samantha, macOS say), no personal audio.
PCM signed 16-bit, mono, 16 kHz WAV. No production code records audio to disk.

- dictation-short.wav: "Today I feel grateful for my family."
- dictation-pause.wav: that sentence, two seconds silence, then
  "Tomorrow I will take a quiet walk outside."
- dictation-long.wav: repeated pause fixture, cropped to 66 seconds, then “This is the final sentence after one minute.” (68.34 s). The unique tail detects lost audio after cycle rotation.
- dictation-silence.wav: two seconds silence.
- dictation-empty.wav: valid WAV header, zero samples.

Generate with `say -v Samantha -o /tmp/phrase.aiff '<text>'`, then
`ffmpeg -i /tmp/phrase.aiff -ar 16000 -ac 1 -c:a pcm_s16le <fixture.wav>`.
Pause uses `apad=pad_dur=2` then concat; long uses `-stream_loop 30 -t 66`.
The integration report must state which recognizer actually consumed these;
reading/converting a fixture or an unavailable/skipped recognizer is not ASR proof.

Verification, 2026-12-14 (VOID-FIX2)

Run the real on-device fixture tests inside the signed iOS app on this Mac:

    VOID_MAC_TESTS=TheVoidTests/DictationRecognitionTests app/rig-mac.sh

Run simulator flows, including the explicitly labelled synthetic-audio server substitution:

    VOID_SIM='Void Sol' app/verify.sh

The microphone is replaced by FixtureDictationSource; conversion, Apple recognition,
controller lifecycle and UTF-16 editor edits are production code. Release always
requires on-device recognition. DEBUG server tests disable the on-device capability
and request restriction, choose an available English server locale, and log the
actual capability getter. No journal text or real microphone audio is sent by these
tests. The source also supports immediate delivery; the short fixture was recognized
in that mode on the Mac (10 edits, 0.393 s including setup/drain).

| Real ASR run | Recognizer | Streaming edits | Observed result |
| --- | --- | ---: | --- |
| Mac, short, paced | SpeechTranscriber, on-device | 10 | Today, I feel grateful for my family. |
| Mac, pause, paced | SpeechTranscriber, on-device | 21 | Both sentences, including the quiet walk outside. |
| Mac, long, paced | SpeechTranscriber, on-device | 221 | All repeated sentences and “This is the final sentence after one minute.” |
| Mac, silence, paced | SpeechTranscriber, on-device | 0 | No invented words; left listening state at EOF in 2.20 s. |
| Void Sol, short, paced | SFSpeechRecognizer, server substitution | 8 | Today I feel grateful for my family |
| Void Sol, pause, paced | SFSpeechRecognizer, server substitution | 16 | Both sentences; recognizer punctuation differed. |
| Void Sol, long, paced | SFSpeechRecognizer, server substitution | 173 | Repeated sentences and the unique final sentence beyond 60 s. |

These counts are observations from the recorded successful runs, not expected constants.
The long fixture is 68.343625 s. Its unique ending is asserted, as well as the existing
word-count assertion: a word count alone previously passed after losing the last cycle.

Simulator on-device ASR is NOT a pass: SpeechTranscriber.isAvailable is false.
SFSpeech advertises support but an actual URL-recognition control fails with
kLSRErrorDomain 300, “Failed to initialize recognizer,” with an underlying mini.json
load failure. Those tests explicitly skip after that control; skips never count as
recognition evidence. The simulator sometimes installs another broken local asset
between tests; if every English locale insists on local recognition, the server test
also explicitly skips. The server substitution did successfully run all three fixtures
in the full 13:40 verify run (en-AU for long, en-CA for pause/short).

Preparation measurements on the signed Mac rig (macOS 26.5.2, Debug iOS app, system
speech assets already installed/warm): 79.75 ms for the first new analyzer in that
process, 62.93 ms for the second. A separate immediate run measured 79.69 ms.
These are prepareToAnalyze timings, not launch timings. The initial first fixture
attempt exceeded 95 s before producing words; it preceded phase instrumentation,
so its precise preparation duration was not recorded. Preparation now yields after
1.5 s without waiting for uncooperative work; late completion warms the next tap.
The first-result wait is separately bounded to 1.5 s. The deadline regression uses
an intentionally slow async operation and is a seam test, not real ASR evidence.

DictationController.warmUpIfAuthorized() starts a utility task only when the app is
active and both microphone and speech permission are already granted. It never
requests permission. Neon owns its invocation after InputReady, editor integration,
and launch A/B checks. No pre-InputReady work was added in this branch.

| Regression (focused tests actually failed before the fix) | Red | Green |
| --- | --- | --- |
| Second tap during asynchronous startup | 2ae36fc | 7f4d9f2 |
| Selection replacement, typed boundary, shorter revised hypothesis after correction | e180dba | 2575009 |
| Typed punctuation, revised checkpoint token, repeated checkpoint word | 3f6b1d4 | 2575009 |
| Recognition error silently turns off mic | fff234b | 1a43615 |
| Stop discards late final words | 717c0f7 | 55f57c4 |
| Final-on-pause turns off mic instead of committing and continuing | f17145a | 422f53a |
| Analyzer runtime fallback drops active state/previous text | b8fbbdf | 20905b6 |
| Background, interruption and route change leave source running | 4400afb | b454227 |
| Our own audio-category setup cancels startup | 304e4c1 | 204ea17 |
| Unbounded analyzer preparation | 94da819 | 818a8ab |
| Real long fixture loses unique ending after cycle rotation | 0b5c87a | ce69d3a |
| First-result timer cancels its own fallback task | 597b8ff | 6bb9bb9 |
| Empty analyzer callback incorrectly disables the first-word deadline | 7bd18ac | 49a3def |

DictationMergeTests (9), DictationLifecycleTests (13), DictationStartupTests (2),
DictationAudioSourceTests (4), and DictationThreadingTests (4) test merge/session,
permission/lifecycle edges, PCM pacing/conversion/ownership and real audio-framework
callback threads. They do NOT run a real recognizer. Permission tests substitute
only the OS permission result; lifecycle tests post real notification names and use
a holding audio source. The real-ASR cases are only DictationRecognitionTests.

What remains unverified here:
- A physical iPhone mic, on-device SFSpeech fidelity/automatic finalization at its cap,
  Siri/call interruptions, AirPods changes, heat and hardware latency.
- A real SpeechTranscriber failure mid-utterance followed by a real on-device SFSpeech
  handover. That transition is covered by session/merge seams and bounded replay code;
  successful Mac ASR used SpeechTranscriber, and simulator SFSpeech was the server substitute.
- A fresh system speech-asset installation/download, rather than installed assets.
- The first-ever >95 s stall reproduced under the new deadline; the deterministic
  deadline seam is green, and subsequent real preparations were below 1.5 s.
- The integrated permission-gated warm cache after Neon's InputReady hook and the
  physical-device launch budget. No launch-budget claim is made from these ASR timings.
