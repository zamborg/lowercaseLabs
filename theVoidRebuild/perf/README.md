Run from the project root on the agent's own named iPhone 17 Pro / iOS 26.5 simulator:

    VOID_SIM='Void Sol' perf/run.sh Debug
    VOID_SIM='Void Sol' perf/run.sh Release

Optionally set VOID_CONTROL_APP to the already-built scratch control .app for a
fresh, identical direct/control comparison. The runner now collects direct phase
JSON before its XCUI run and watches every fresh phase artifact during XCUI.

The runner builds the selected configuration, boots the dedicated simulator,
runs launch first after reboot, then the scroll/classifier tests. It exports
native metrics, screenshots and raw logs into app/build/perf-<configuration>-<time>.
The launch test runs the normal on-disk app with classifier warm-up enabled. It
requires a visible software keyboard and reads the app's kernel-process-start to
keyboardDidShow value. The 400 ms warm launch assertion is never skipped or
relaxed. XCTest's launch/Engine-init-to-ready intervals are secondary metrics.

Scroll tests seed 2,000 check-ins (800 multi-stop gradients), require the fixed
Today dot to render and be hittable, then measure both timeline views. The native
scroll/deceleration metrics and iOS 26 XCTHitchMetric run together. If native hitch
values are absent, the explicitly labelled -measureScroll CADisplayLink fallback
counts callback intervals over 1.5× target during active scroll phases (including
warm-up and reset swipes). It is not GPU presentation evidence. Fresh per-mode
artifacts are required; zero late callbacks is a separate hard proxy gate.
Missing artifacts are never a passing result. summarize.py enforces this.
Classifier inference is measured through the real Input → Tag → Back flow, with
its native ClassifyCheckIn interval. The separate ml/evaluate.sh runs the 40-case
quality + cold-load + p50/p95 pipeline eval in optimized Swift/Core ML.

To separate XCTest overhead, build first, then use the no-XCUI runner:

    python3 perf/direct-launch.py \
      --app app/build/perf-Release/Build/Products/Release-iphonesimulator/TheVoid.app \
      --out app/build/direct-release --sim 'Void Sol'

It installs that exact build, reboots only the named simulator, and launches via
simctl. A fresh pid-matched JSON artifact is required for each first-after-reboot
launch and five subsequent warm launches. Hardware-keyboard fallback is rejected:
a keyboard.didShow event must exist. Artifacts include phase offsets from kernel
process start. This script collects measurements; the native UITest keeps the
hard launch assertion separately.

The throwaway control is intentionally outside the repository, at
/tmp/void-launch-control-20261213: a UIKit app with one UITextView, focused in
viewDidAppear, the same sysctl timestamp and keyboardDidShow artifact. Its source
is not committed. --bundle com.lowercaselabs.void.launchcontrol lets the direct
runner measure it on the same simulator and with the same procedure.

These are simulator/display/CPU substitutions for phone hardware. No A16 latency,
ProMotion frame pacing, heat or real-mic claim follows from a simulator result.
First-after-simulator-reboot is labelled as such; it is not a physical-device
power-on cold launch. See EVIDENCE.md for observed numbers and unresolved budgets.
