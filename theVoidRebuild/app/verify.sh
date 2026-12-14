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
  grep -E "Test Case.*(passed|failed)|measured|TEST (SUCCEEDED|FAILED)|^[^ ]+:[0-9]+: error:" build/test.log | sed 's/^.*Test Case/Test Case/'; echo '```'; } > build/verify-report.md
cat build/verify-report.md; exit $T
