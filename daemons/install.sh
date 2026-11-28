#!/bin/bash
set -euo pipefail

project="$(cd -- "$(dirname -- "$0")" && pwd -P)"
applications="$HOME/Applications"
app="$applications/Daemons.app"
config="$HOME/.daemons"
agents="$HOME/Library/LaunchAgents"
label="dev.lowercaselabs.daemons"
plist="$agents/$label.plist"
domain="gui/$(id -u)"

/bin/launchctl print "$domain" >/dev/null 2>&1 || {
    echo "Log in to the macOS desktop before installing Daemons." >&2
    exit 1
}

if [[ -L "$config" || ( -e "$config" && ! -d "$config" ) ]]; then
    echo "Expected $config to be a local folder." >&2
    exit 1
fi
if [[ -L "$app" ]] || { [[ -e "$app" ]] &&
    [[ "$(/usr/bin/plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist" 2>/dev/null)" != "$label" ]]; }; then
    echo "There is already a different app at $app." >&2
    exit 1
fi

export MACOSX_DEPLOYMENT_TARGET=13.0
xcrun swift build --package-path "$project" --configuration release
binary="$(xcrun swift build --package-path "$project" --configuration release --show-bin-path)/Daemons"

mkdir -p "$applications" "$agents"
staging="$(mktemp -d "$applications/.daemons-install.XXXXXX")"
trap 'rm -rf -- "$staging"' EXIT
bundle="$staging/Daemons.app"
mkdir -p "$bundle/Contents/MacOS"
install -m 755 "$binary" "$bundle/Contents/MacOS/Daemons"
install -m 644 "$project/Resources/Info.plist" "$bundle/Contents/Info.plist"
/usr/bin/codesign --force --sign - "$bundle"
/usr/bin/codesign --verify "$bundle"

new_plist="$staging/$label.plist"
/usr/bin/plutil -create xml1 "$new_plist"
/usr/bin/plutil -insert Label -string "$label" "$new_plist"
/usr/bin/plutil -insert RunAtLoad -bool true "$new_plist"
/usr/bin/plutil -insert LimitLoadToSessionType -string Aqua "$new_plist"
/usr/bin/plutil -insert ProgramArguments -array "$new_plist"
index=0
for argument in /usr/bin/open -g -a "$app" --args --start-at-login; do
    /usr/bin/plutil -insert "ProgramArguments.$index" -string "$argument" "$new_plist"
    index=$((index + 1))
done
/usr/bin/plutil -lint "$new_plist"

if [[ ! -d "$config" ]]; then
    mkdir -m 700 "$config"
    install -m 600 "$project/Resources/example.json" "$config/example.json"
fi

if [[ -d "$app" ]]; then
    "$binary" --quit-menu "$app"
    mv "$app" "$staging/previous.app"
fi
if ! mv "$bundle" "$app"; then
    if [[ -d "$staging/previous.app" ]]; then mv "$staging/previous.app" "$app"; fi
    exit 1
fi
mv -f "$new_plist" "$plist"

if /bin/launchctl print "$domain/$label" >/dev/null 2>&1; then
    /usr/bin/open -g "$app"
else
    /bin/launchctl bootstrap "$domain" "$plist"
fi
echo "Installed $app. Look for the lightning icon in the menu bar."
