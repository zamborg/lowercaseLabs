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
xcodebuild build-for-testing -project TheVoid.xcodeproj -scheme TheVoid -configuration "$CONFIG" \
  -destination "id=$ID" -derivedDataPath "build/perf-$CONFIG" CODE_SIGNING_ALLOWED=NO ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
  -skipMacroValidation -skipPackagePluginValidation > "$OUT/build.log" 2>&1 || { rg 'error:' "$OUT/build.log"; exit 1; }
xcrun simctl shutdown "$ID" 2>/dev/null || true
xcrun simctl boot "$ID" || exit 1
xcrun simctl bootstatus "$ID" -b > "$OUT/boot.log" 2>&1 || exit 1
xcodebuild test-without-building -project TheVoid.xcodeproj -scheme TheVoid -configuration "$CONFIG" \
  -destination "id=$ID" -derivedDataPath "build/perf-$CONFIG" -parallel-testing-enabled NO \
  -only-testing:TheVoidUITests/PerfTests/testLaunchToType -resultBundlePath "$OUT/launch.xcresult" > "$OUT/launch.log" 2>&1
LAUNCH=$?
xcodebuild test-without-building -project TheVoid.xcodeproj -scheme TheVoid -configuration "$CONFIG" \
  -destination "id=$ID" -derivedDataPath "build/perf-$CONFIG" -parallel-testing-enabled NO \
  -only-testing:TheVoidUITests/PerfTests -skip-testing:TheVoidUITests/PerfTests/testLaunchToType \
  -resultBundlePath "$OUT/scroll-classifier.xcresult" > "$OUT/scroll-classifier.log" 2>&1
SCROLL=$?
xcrun xcresulttool get test-results metrics --path "$OUT/launch.xcresult" > "$OUT/launch-metrics.json"
xcrun xcresulttool get test-results metrics --path "$OUT/scroll-classifier.xcresult" > "$OUT/scroll-metrics.json"
xcrun xcresulttool export attachments --path "$OUT/scroll-classifier.xcresult" --output-path "$OUT/attachments" >/dev/null
rg 'LAUNCH_EVIDENCE|SCROLL_EVIDENCE|measured|Test Case.*(passed|failed)|error: -' "$OUT/launch.log" "$OUT/scroll-classifier.log"
python3 ../perf/summarize.py "$OUT/scroll-metrics.json" --enforce-zero-hitches > "$OUT/metrics-summary.md" 2>&1
HITCH=$?
cat "$OUT/metrics-summary.md"
echo "Artifacts: $OUT; configuration=$CONFIG simulator=$SIM launch_exit=$LAUNCH scroll_exit=$SCROLL hitch_exit=$HITCH"
[ "$LAUNCH" -eq 0 ] && [ "$SCROLL" -eq 0 ] && [ "$HITCH" -eq 0 ]
