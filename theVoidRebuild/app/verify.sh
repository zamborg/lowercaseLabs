#!/bin/bash
# Build, run unit + UI tests on the iOS 26 simulator, write build/verify-report.md.
# Stops on a failed build (never reports a stale binary). Lead extends this at integration.
set -uo pipefail
cd "$(dirname "$0")"
DEST="platform=iOS Simulator,name=${VOID_SIM:-Void Lead},OS=26.5"   # each agent sets its own VOID_SIM
mkdir -p build; export TEST_RUNNER_VOID_SHOTS="$PWD/build/shots"; rm -rf build/shots
xcodegen generate >/dev/null || exit 1
xcodebuild build-for-testing -project TheVoid.xcodeproj -scheme TheVoid -destination "$DEST" -derivedDataPath build/sim CODE_SIGNING_ALLOWED=NO > build/build.log 2>&1 \
  || { grep -E "error:" build/build.log | sort -u | head -20; echo "BUILD FAILED"; exit 1; }
xcodebuild test-without-building -project TheVoid.xcodeproj -scheme TheVoid -destination "$DEST" -derivedDataPath build/sim > build/test.log 2>&1; T=$?
{ echo "# Verify report  $(date '+%F %T')  $([ $T -eq 0 ] && echo PASS || echo FAIL)"; echo '```'
  grep -E "Test Case.*(passed|failed)|measured|TEST (SUCCEEDED|FAILED)|error:" build/test.log | sed 's/^.*Test Case/Test Case/'; echo '```'; } > build/verify-report.md
cat build/verify-report.md; exit $T
