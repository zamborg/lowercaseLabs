## FIX3 (2026-12-14, Release, Void Sol, `perf/run.sh`, artifacts app/build/perf-Release-20261214-205434)

Calm launch measures process start → ready screen (input interactive, mic and camera
hittable, no keyboard) instead of → keyboard. Budgets unchanged.

| Measure | Result | Gate |
| --- | ---: | --- |
| Direct launch, warm5 median | 378.3 ms (cold-after-reboot 395.0) | < 400: met |
| XCUI launch, warm5 median | 1305.4 ms (was 1891.6 to keyboard on main) | < 400: still RED, XCUI harness overhead |
| Scroll Rows, 2,000 dots incl. 500 photo | 0/2746 late, max 17.802 ms | zero late: met |
| Scroll Time of day, same seed | 0/2745 late, max 17.618 ms | zero late: met |

Rows showed 2–4 late callbacks per run on main 5718f3e (Neon, Void Neon, 3 warm runs,
max ~69 ms); FIX3's recycled timeline removed them. Physical A16 is still unmeasured.

Measured 2026-12-13/14 on Void Sol, iPhone 17 Pro simulator iOS 26.5, Apple M1 Max.
The final Debug functional verification passed 32/32 tests on the same branch
(app/build/verify-report.md, 2026-12-14 00:18:13); latest light/dark timeline
screenshots were also inspected. The performance gate is RED. No assertion or
budget was relaxed.

Fresh Release: true process-start→keyboard warm median is 1021.488 ms directly,
versus 937.123 ms for the bare UIKit control (84.365 ms app overhead). Under XCUI
it is 1891.562 ms: an additional 870.074 ms beyond direct app launch. Store opening
is 24.970 ms. The largest added XCUI interval is before App.body (Engine-end→body
485.960 ms under XCUI versus 37.887 ms directly), plus pre-main startup. The
simulator control's keyboard animation alone takes 400.397 ms. These observations
establish a rig floor; they do not waive the 400 ms physical-device target.

All values below are milliseconds. Cold = first launch after simulator reboot,
not physical power-on cold. Warm = five later process launches; XCTest discards
one extra native warm-up iteration. Phase rows are warm medians; interval medians
are computed per run, not by subtracting unrelated medians. A first CADisplayLink
tick is a callback marker, not a GPU presentation measurement; focus occurs before
that callback in this app. Debug samples include the same startup fixes and
classifier race fix; the final Release batch additionally includes dormant pacing
hooks and fixture isolation. All raw samples are saved in
baselines/2026-12-13-to-14.json.

| Phase since process start (ms) | DbgControl | DbgDirect | DbgXCUI | RelControl | RelDirect | RelXCUI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold: keyboard ready | 952.867 | 1060.445 | 1952.127 | 968.614 | 1033.286 | 1923.104 |
| Warm5 median: keyboard ready | 930.318 | 1004.638 | 1878.230 | 937.123 | 1021.488 | 1891.562 |
| Warm: main | 202.150 | 212.400 | 538.931 | 201.150 | 213.941 | 536.078 |
| Warm: app.delegate.start | 231.576 | — | — | 232.434 | — | — |
| Warm: engine.init.start | — | 212.988 | 539.485 | — | 216.059 | 538.403 |
| Warm: store.open.start | — | 213.013 | 539.516 | — | 216.084 | 538.427 |
| Warm: store.open.end | — | 237.217 | 564.232 | — | 241.408 | 560.980 |
| Warm: seed.start | — | 237.377 | 564.313 | — | 241.478 | 561.049 |
| Warm: seed.end | — | 237.385 | 564.324 | — | 241.485 | 561.057 |
| Warm: engine.init.end | — | 237.386 | 564.327 | — | 241.486 | 561.061 |
| Warm: app.body | — | 274.627 | 1051.965 | — | 279.133 | 1037.926 |
| Warm: view.didLoad | 250.013 | — | — | 249.883 | — | — |
| Warm: view.didAppear | 281.770 | — | — | 283.182 | — | — |
| Warm: focus.request | 281.773 | 365.941 | 1211.138 | 283.184 | 368.802 | 1200.645 |
| Warm: frame.firstTick | — | 650.059 | 1497.878 | — | 647.082 | 1525.855 |
| Warm: keyboard.willShow | 530.028 | 610.583 | 1478.194 | 537.934 | 625.035 | 1485.350 |
| Warm: keyboard.didShow | 930.313 | 1004.624 | 1878.201 | 937.121 | 1021.449 | 1891.541 |
| Warm: input.ready | 930.318 | 1004.638 | 1878.230 | 937.123 | 1021.488 | 1891.562 |
| Warm interval: Store open | — | 23.503 | 23.601 | — | 24.970 | 24.122 |
| Warm interval: Engine end → App body | — | 37.280 | 482.104 | — | 37.887 | 485.960 |
| Warm interval: App body → focus | — | 92.640 | 155.657 | — | 89.519 | 158.966 |
| Warm interval: Focus → keyboardWillShow | 248.851 | 245.514 | 267.056 | 253.827 | 248.285 | 270.324 |
| Warm interval: Keyboard animation | 400.438 | 394.464 | 401.748 | 400.397 | 396.414 | 406.191 |

The app-over-control cost is mostly before focus (Release focus at 368.802 ms vs
control 283.184 ms). The remaining focus→keyboardWillShow and keyboard animation
costs are nearly the same in the app and control. Storage is not the dominant
phase. Further app-side startup work belongs to UI/focus (Neon); the larger bare
UIKit/simulator floor needs physical-device measurement, not an assertion change.

Release populated scroll flow: 2000 check-ins, 800 multi-stop gradients. Fixed
Today-dot existence and hit testing passed in both modes. Both screenshots were
actually inspected: Rows and Time-of-day show populated dots, Today and Yesterday;
the former blank-Rows run was rejected and led to the precondition and UI fix.

XCTest exported scroll durations but no hitch values with both the automatic and
[Apple's WWDC25 manual-stop pattern](https://developer.apple.com/videos/play/wwdc2025/247/)
using [XCTHitchMetric](https://developer.apple.com/documentation/xctest/xcthitchmetric).
Missing native measurements were never interpreted as zero. The approved fallback
uses CADisplayLink only under -measureScroll, during non-idle scroll phases, and
writes after idle. It includes all scripted active phases, including warm-up and
reset swipes. It does not redraw SwiftUI or write files per frame.

- Rows callback-pacing proxy: 5 late / 2733 intervals; maximum 72.702 ms.
- Time-of-day proxy: 9 late / 2734 intervals; maximum 93.969 ms.
- Both targets: 16.667 ms; late means >1.5× target (about 25 ms). Both zero-late
  assertions fail. These are callback gaps, not proven GPU-dropped frames.

Final Release classifier unit flow: 34/40 correct quadrants (85%), 40/40 suggestions,
reasons {suggested:40}, model-instance cold load 471.185 ms, warm p50 28.343 ms,
p95 30.402 ms, max 34.283 ms. The model/vocabulary load is utility-QoS and starts
after InputReady; cold load is not on the launch path. The actual Input→Tag→Back
native ClassifyCheckIn interval averages 32.983 ms. Neither the 70% accuracy floor
nor the 300 ms deadline changed. See ml/EVIDENCE.md for the unchanged 40 texts and
six known classification errors.

A real race was fixed at 3479f64: a worker resumed its caller before defer cleared
the busy flag. The next sequential request could drop immediately. The fix clears
ownership before resuming a completed result. A true timeout keeps ownership until
old work stops. Per-case reason/latency output and a no-sequential-busy-drop
assertion now make that distinction visible. No model uncertainty was hidden.

Privacy guard fce066d makes any -seed/-seedFriends launch memory-only and turns
off CloudKit/friend networking, including invalid/missing seed counts. This keeps
fixtures out of real accounts. The focused real EngineStore tests passed.

The throwaway control source is intentionally not committed:
/tmp/void-launch-control-20261213/Control.swift, SHA-256
484a430f1b7d9538d10cab515ebdcd4aa4bf5d2c700e8aca176f89e8f146b15f.
It is a UIKit-only app with one UITextView, becomeFirstResponder in viewDidAppear,
and the same sysctl/keyboardDidShow artifact. Raw final data is under
app/build/perf-Release-20261214-000643; the compact checked-in baseline retains
phase records, native metrics, pacing samples and classifier evidence.

What this did not verify: physical A16/iPhone 14 Pro launch, 400 ms compliance,
120 Hz/GPU presentation or native hitch counts, phone heat/memory, real mic,
signed-device SwiftData sync, two-account invite reciprocity/dot propagation,
APNs/offline reconnection/friends cap, CloudKit production deployment or TestFlight
shipping. Callback pacing was measured, and its zero-late target was not met.
