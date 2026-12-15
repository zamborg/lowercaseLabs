#!/bin/bash
# Dedicated simulator only. First launch after reboot, then five warm launches.
set -uo pipefail
cd "$(dirname "$0")/../app"
CONFIG="${1:-Release}"
SIM="${VOID_SIM:-Void Sol}"
ID=$(xcrun simctl list devices available | awk -F'[()]' -v n="$SIM" '$0 ~ "^ +"n" \\(" {print $2; exit}')
[ -n "$ID" ] || exit 1
OUT="build/perf-${CONFIG}-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
xcodegen generate >/dev/null || exit 1
xcodebuild build-for-testing -project TheVoid.xcodeproj -scheme TheVoid -configuration "$CONFIG" -skip-testing:TheVoidTests \
  -destination "id=$ID" -derivedDataPath "build/perf-$CONFIG" CODE_SIGNING_ALLOWED=NO ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
  -skipMacroValidation -skipPackagePluginValidation > "$OUT/build.log" 2>&1 || { grep -E 'error:' "$OUT/build.log"; exit 1; }
python3 ../perf/direct-launch.py --app "build/perf-$CONFIG/Build/Products/$CONFIG-iphonesimulator/TheVoid.app" --out "$OUT/direct" --sim "$SIM" > "$OUT/direct.log" 2>&1
DIRECT=$?
CONTROL=0
if [ -n "${VOID_CONTROL_APP:-}" ]; then
  python3 ../perf/direct-launch.py --app "$VOID_CONTROL_APP" --bundle com.lowercaselabs.void.launchcontrol --out "$OUT/control" --sim "$SIM" > "$OUT/control.log" 2>&1
  CONTROL=$?
fi
xcrun simctl shutdown "$ID" 2>/dev/null || true
xcrun simctl boot "$ID" || exit 1
xcrun simctl bootstatus "$ID" -b > "$OUT/boot.log" 2>&1 || exit 1
python3 ../perf/watch-phases.py --sim-id "$ID" --out "$OUT/xcui-phases" > "$OUT/phase-watcher.log" 2>&1 &
WATCHER=$!
xcodebuild test-without-building -project TheVoid.xcodeproj -scheme TheVoid -configuration "$CONFIG" \
  -destination "id=$ID" -derivedDataPath "build/perf-$CONFIG" -parallel-testing-enabled NO \
  -only-testing:TheVoidUITests/PerfTests/testLaunchToReadyScreen -resultBundlePath "$OUT/launch.xcresult" > "$OUT/launch.log" 2>&1
LAUNCH=$?
kill "$WATCHER" 2>/dev/null; wait "$WATCHER" 2>/dev/null
SCROLL_STARTED=$(python3 -c 'import time; print(time.time())')
xcodebuild test-without-building -project TheVoid.xcodeproj -scheme TheVoid -configuration "$CONFIG" \
  -destination "id=$ID" -derivedDataPath "build/perf-$CONFIG" -parallel-testing-enabled NO \
  -only-testing:TheVoidUITests/PerfTests -skip-testing:TheVoidUITests/PerfTests/testLaunchToReadyScreen \
  -resultBundlePath "$OUT/scroll-classifier.xcresult" > "$OUT/scroll-classifier.log" 2>&1
SCROLL=$?
xcrun xcresulttool get test-results metrics --path "$OUT/launch.xcresult" > "$OUT/launch-metrics.json"
xcrun xcresulttool get test-results metrics --path "$OUT/scroll-classifier.xcresult" > "$OUT/scroll-metrics.json"
xcrun xcresulttool export attachments --path "$OUT/scroll-classifier.xcresult" --output-path "$OUT/attachments" >/dev/null
grep -E 'LAUNCH_EVIDENCE|SCROLL_EVIDENCE|measured|Test Case.*(passed|failed)|error: -' "$OUT/launch.log" "$OUT/scroll-classifier.log"
python3 ../perf/collect-pacing.py --sim-id "$ID" --out "$OUT/pacing" --since "$SCROLL_STARTED" > "$OUT/pacing.log" 2>&1
PACING=$?
cat "$OUT/pacing.log"
python3 ../perf/summarize.py "$OUT/scroll-metrics.json" --enforce-zero-hitches --pacing-dir "$OUT/pacing" > "$OUT/metrics-summary.md" 2>&1
HITCH=$?
cat "$OUT/metrics-summary.md"
cat "$OUT/direct.log"
if [ -f "$OUT/control.log" ]; then cat "$OUT/control.log"; fi
echo "Artifacts: $OUT; configuration=$CONFIG simulator=$SIM launch_exit=$LAUNCH direct_exit=$DIRECT control_exit=$CONTROL scroll_exit=$SCROLL hitch_exit=$HITCH pacing_artifact_exit=$PACING"
[ "$LAUNCH" -eq 0 ] && [ "$DIRECT" -eq 0 ] && [ "$CONTROL" -eq 0 ] && [ "$SCROLL" -eq 0 ] && [ "$HITCH" -eq 0 ]
