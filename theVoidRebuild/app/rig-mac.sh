#!/bin/zsh
# Real CloudKit, no phone: runs Tests/CloudKitRigTests inside the signed iOS app on this
# Apple-silicon Mac ("Designed for iPhone"), against this Mac's iCloud account and the
# Development environment. Needs the "Void Mac Dev" development profile (this Mac is a
# registered device) and the team's Apple Development identity in the keychain.
# After it runs, export the dev schema: any type that appears is one prod still needs.
set -euo pipefail
cd "$(dirname "$0")"
PROFILE=${VOID_MAC_PROFILE:-ebf95d9b-70e8-4730-9749-9577d15d89dc}
MAC=$(system_profiler SPHardwareDataType | awk '/Provisioning UDID/ {print $3}')
mkdir -p build
python3 - "$PROFILE" <<'PY'
import sys
s = open('project.yml').read()
s = s[:s.index("  TheVoidUITests:")].replace("        - TheVoidUITests\n", "").replace("name: TheVoid\n", "name: TheVoidRig\n", 1)
sign = "        CODE_SIGN_STYLE: Manual\n        DEVELOPMENT_TEAM: 9G57J2JMF7\n        CODE_SIGN_IDENTITY: Apple Development\n"
s = s.replace("        CODE_SIGN_STYLE: Automatic\n", sign + f"        PROVISIONING_PROFILE_SPECIFIER: {sys.argv[1]}\n")
s = s.replace("        PRODUCT_BUNDLE_IDENTIFIER: com.lowercaselabs.void.tests\n", "        PRODUCT_BUNDLE_IDENTIFIER: com.lowercaselabs.void.tests\n" + sign)
open('build/rig-project.yml', 'w').write(s)
PY

xcodegen -q --spec build/rig-project.yml --project-root . --project .
xcodebuild test -project TheVoidRig.xcodeproj -scheme TheVoid -destination "id=$MAC" \
  -skipMacroValidation -skipPackagePluginValidation -derivedDataPath build/macrig -only-testing:"${VOID_MAC_TESTS:-TheVoidTests/CloudKitRigTests}" 2>&1 | grep -E "RIG|DICTATION|Test Case|error:|TEST (SUCCEEDED|FAILED)"
