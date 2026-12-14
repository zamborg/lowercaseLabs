#!/bin/bash
# Archive Release with manual distribution signing and upload to App Store Connect (TestFlight).
#   ./ship.sh --archive-only   archive + export the .ipa, don't upload (safe dry run)
#   ./ship.sh --yes            archive + export + upload. Refuses without --yes.
# Needs: ~/.appstoreconnect/config (KEY_ID, ISSUER_ID) + key, the Apple Distribution cert in the keychain, and the
# "Void App Store Distribution" profile installed (UUID below; recreate via the ASC API if it expires).
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-}"
[ "$MODE" = "--yes" ] || [ "$MODE" = "--archive-only" ] || { echo "Refusing to upload without --yes (or use --archive-only)."; exit 2; }
source "$HOME/.appstoreconnect/config"   # KEY_ID, ISSUER_ID
PROFILE_UUID="${PROFILE_UUID:-36e04d33-bb3b-4bf7-a6da-a6365789531d}"
BUILD="${BUILD_NUMBER:-$(date +%y%m%d%H%M)}"   # must exceed 2611081842 and increase every upload
[ "$BUILD" -gt 2611081842 ] || { echo "Build $BUILD must exceed 2611081842"; exit 1; }
xcodegen generate >/dev/null
rm -rf build/ship; mkdir -p build/ship
cat > build/ship/ExportOptions.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>method</key><string>app-store-connect</string>
  <key>destination</key><string>export</string>
  <key>teamID</key><string>9G57J2JMF7</string>
  <key>signingStyle</key><string>manual</string>
  <key>signingCertificate</key><string>Apple Distribution</string>
  <key>provisioningProfiles</key><dict><key>com.lowercaselabs.void</key><string>$PROFILE_UUID</string></dict>
  <key>uploadSymbols</key><true/>
</dict></plist>
PLIST
echo "Archiving build $BUILD..."
xcodebuild archive -project TheVoid.xcodeproj -scheme TheVoid -configuration Release \
  -destination 'generic/platform=iOS' -archivePath build/ship/TheVoid.xcarchive \
  CURRENT_PROJECT_VERSION="$BUILD" CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY="Apple Distribution" \
  PROVISIONING_PROFILE_SPECIFIER="$PROFILE_UUID" -skipMacroValidation -skipPackagePluginValidation \
  > build/ship/archive.log 2>&1 || { grep -E "error:" build/ship/archive.log | sort -u | head; echo "ARCHIVE FAILED (build/ship/archive.log)"; exit 1; }
PL=build/ship/TheVoid.xcarchive/Products/Applications/TheVoid.app/Info.plist
[ "$(plutil -extract UIDeviceFamily.0 raw "$PL")" = 1 ] && ! plutil -extract UIDeviceFamily.1 raw "$PL" >/dev/null 2>&1 || { echo "UIDeviceFamily must be iPhone only"; exit 1; }
xcodebuild -exportArchive -archivePath build/ship/TheVoid.xcarchive -exportPath build/ship/export \
  -exportOptionsPlist build/ship/ExportOptions.plist > build/ship/export.log 2>&1 \
  || { grep -E "error:|rror" build/ship/export.log | sort -u | head; echo "EXPORT FAILED (build/ship/export.log)"; exit 1; }
[ "$MODE" = "--archive-only" ] && { echo "Exported build/ship/export/TheVoid.ipa (build $BUILD). Not uploaded."; exit 0; }
echo "Uploading..."
API_PRIVATE_KEYS_DIR="$HOME/.appstoreconnect/private_keys" xcrun altool --upload-app -f build/ship/export/TheVoid.ipa -t ios --apiKey "$KEY_ID" --apiIssuer "$ISSUER_ID" 2>&1 | tail -5
echo "Uploaded build $BUILD. Check state: python3 ~/.appstoreconnect/tools/asc.py 'builds?filter[app]=6832376412&sort=-uploadedDate&limit=1'"
