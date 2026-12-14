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
