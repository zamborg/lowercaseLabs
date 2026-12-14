Measured 2026-12-13 on Void Sol: iPhone 17 Pro simulator, iOS 26.5, arm64,
Apple M1 Max host. No physical-device latency claim. Core ML uses CPU only.

Bundled GoEmotion.mlpackage: 23,367,934 bytes (22.29 MiB), including its manifest.
Pinned source: minuva/MiniLMv2-goemotions-v2 @
3e59ad6fd4ae23daec0df463e2734d8ddf0039a8. int4 token embeddings, int8 other
large weights, float32 compute. Tokenizer resources are bundled separately.

Release build, ENABLE_TESTABILITY=YES, optimized Swift, 40 sequential check-ins
through the actual Swift BPE tokenizer + bundled Core ML model + fixed mapping:

| Measure | Observed |
| --- | ---: |
| Expected quadrant, abstentions counted wrong | 34/40 (85%) |
| Suggestions returned | 40/40 |
| First model/vocab load (new classifier instance) | 304.687 ms |
| Warm end-to-end suggestion p50 | 29.566 ms |
| Warm end-to-end suggestion p95 | 30.341 ms |
| Warm maximum | 35.392 ms |

The same eval before the lead's low-energy mapping correction scored 33/40
(82.5%). The 40 texts and their expected quadrants were not changed. The final
map places relief, gratitude, caring, approval and realization below zero energy.

Six misses remain:

- "I'm panicking about tomorrow's exam." → high pleasant (source predicts excitement).
- "I feel relieved that the surgery went well." → high pleasant.
- "I'm relaxed and at ease this evening." → high pleasant.
- "I feel peaceful curled up with a book." → high pleasant.
- "I'm feeling calm after a slow walk." → high pleasant.
- "I'm relieved that I don't have to worry anymore." → high pleasant.

The five low-energy positive misses largely reflect GoEmotions predicting joy;
there is no calm class. This is a real limitation, not a reason to change the eval.

The initially tried XtremeDistil checkpoint had poor source quality and its first
float16 conversion produced NaNs. Neither model was shipped. MiniLMv2 float32
conversion was checked for finite outputs and the bundled Swift tokenizer matches
pinned Hugging Face tokens for mixed case, apostrophes, accents, CJK, emoji and a
split word. Neutral-dominant/invalid probability vectors and unloaded/empty input
return nil; inference has a 300 ms deadline and drops overlapping requests.

Reproduce Release evidence with `VOID_SIM='Void Sol' ml/evaluate.sh`.
Raw run: app/build/classifier-release.log; tests attach their full evidence to
xcresult. `app/verify.sh` additionally runs persistence and simulator launch checks.

Not covered: A16/iPhone 14 Pro model load, latency, energy/heat, background OS
suspension behavior, statistical population accuracy, non-English quality, or
training/held-out GoEmotions benchmarks. The 40 cases are a small hand-written
regression set, not a representative clinical or scientific benchmark. These
results substitute simulator CPU hardware for the physical phone only.
