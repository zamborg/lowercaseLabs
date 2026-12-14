#!/bin/bash
# Build, run unit + UI tests on the iOS 26 simulator, write build/verify-report.md.
# Perf budgets (launch, scroll hitches, classifier) are a separate gate: ../perf/run.sh. Both must be green to ship.
# Stops on a failed build (never reports a stale binary). Lead extends this at integration.
set -uo pipefail
cd "$(dirname "$0")"
DEST="platform=iOS Simulator,name=${VOID_SIM:-Void Lead},OS=26.5"   # each agent sets its own VOID_SIM
mkdir -p build; export TEST_RUNNER_VOID_SHOTS="$PWD/build/shots"; rm -rf build/shots
xcodegen generate >/dev/null || exit 1
xcodebuild build-for-testing -project TheVoid.xcodeproj -scheme TheVoid -destination "$DEST" -derivedDataPath build/sim CODE_SIGNING_ALLOWED=NO > build/build.log 2>&1 \
  || { grep -E "error:" build/build.log | sort -u | head -20; echo "BUILD FAILED"; exit 1; }
SIMID=$(xcrun simctl list devices available | awk -F'[()]' -v n="${VOID_SIM:-Void Lead}" '$0 ~ "^ +"n" \\(" {print $2; exit}')
[ -n "$SIMID" ] || { echo "No simulator named ${VOID_SIM:-Void Lead}"; exit 1; }
run_tests() {
  xcrun simctl boot "$SIMID" 2>/dev/null; xcrun simctl bootstatus "$SIMID" -b >/dev/null 2>&1
  xcrun simctl terminate "$SIMID" com.lowercaselabs.void 2>/dev/null
  xcodebuild test-without-building -project TheVoid.xcodeproj -scheme TheVoid -destination "id=$SIMID" -derivedDataPath build/sim \
    -parallel-testing-enabled NO -disable-concurrent-destination-testing -skip-testing:TheVoidUITests/PerfTests "$@" > build/test.log 2>&1
}
run_tests; T=$?
if [ $T -ne 0 ] && grep -q "failed preflight checks" build/test.log; then   # simulator wedged: reboot once and retry
  echo "Simulator busy; rebooting ${VOID_SIM:-Void Lead} and retrying"; xcrun simctl shutdown "$SIMID" 2>/dev/null; run_tests; T=$?
fi
{ echo "# Verify report  $(date '+%F %T')  $([ $T -eq 0 ] && echo PASS || echo FAIL)"; echo '```'
  for k in passed failed skipped; do printf '%s %s  ' "$k" "$(grep -cE "Test Case '.*' $k" build/test.log)"; done; echo '(a skip is never a pass)'
  grep -E "Test Case.*(passed|failed|skipped)|DICTATION_ASR |measured|TEST (SUCCEEDED|FAILED)|^[^ ]+:[0-9]+: error:" build/test.log | sed 's/^.*Test Case/Test Case/'; echo '```'
  echo "Simulator: ${VOID_SIM:-Void Lead} (iPhone 17 Pro, iOS 26.5), Debug. Screenshots: build/shots/"; echo
  cat <<'NOT'
## What this run did not cover
- Perf budgets (launch-to-type 400 ms, 2,000-dot scroll hitches, classifier 300 ms): separate gate, ../perf/run.sh.
- The simulator's launch floor (bare UIKit text field ~917 ms) exceeds 400 ms, so the launch budget is only provable on an iPhone 14 Pro.
- Real mic and on-device recognition: the simulator's on-device recognizer fails to load (skipped tests above). Real recognition ran here
  only via Apple's servers on synthetic clips (DICTATION_ASR lines); on-device SpeechTranscriber is proven on the Mac rig
  (VOID_MAC_TESTS=TheVoidTests/DictationRecognitionTests ./rig-mac.sh), not on an iPhone. Device haptics; A16 classifier latency, heat, background suspension.
- CloudKit: no signed entitlement or account in the simulator. Two-account invite/accept, dot delivery and withdrawal, APNs pushes,
  account switches, airplane-mode reconnection, the friends cap, and the production schema are unverified here.
- The hand-derived CD_CheckIn schema has not been confirmed by a signed device run.
- Non-English check-ins.
NOT
} > build/verify-report.md
cat build/verify-report.md; exit $T
