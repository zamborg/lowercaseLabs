#!/bin/bash
# Release, optimized Swift + the actual bundled Core ML model on the dedicated simulator.
set -euo pipefail
cd "$(dirname "$0")/../app"
SIM="${VOID_SIM:-Void Sol}"
ID=$(xcrun simctl list devices available | awk -F'[()]' -v n="$SIM" '$0 ~ "^ +"n" \\(" {print $2; exit}')
[ -n "$ID" ]
mkdir -p build
xcodegen generate >/dev/null
xcodebuild build-for-testing -project TheVoid.xcodeproj -scheme TheVoid -configuration Release \
  -destination "id=$ID" -derivedDataPath build/release CODE_SIGNING_ALLOWED=NO ENABLE_TESTABILITY=YES ONLY_ACTIVE_ARCH=YES \
  -skipMacroValidation -skipPackagePluginValidation > build/release-build.log 2>&1
xcrun simctl boot "$ID" 2>/dev/null || true
xcrun simctl bootstatus "$ID" -b >/dev/null
xcodebuild test-without-building -project TheVoid.xcodeproj -scheme TheVoid -configuration Release \
  -destination "id=$ID" -derivedDataPath build/release -parallel-testing-enabled NO \
  -only-testing:TheVoidTests/EmotionClassifierTests > build/classifier-release.log 2>&1
rg 'CLASSIFIER_EVIDENCE|Test Case.*passed' build/classifier-release.log
