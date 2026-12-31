#!/bin/bash
# Export the team archive with Developer ID, then notarize the installer.
set -euo pipefail
cd "$(dirname "$0")/.."
archive=${1:?Specify the team-signed .xcarchive}
info="$archive/Info.plist"
team=$(plutil -extract ApplicationProperties.Team raw "$info")
version=$(plutil -extract ApplicationProperties.CFBundleShortVersionString raw "$info")
build=$(plutil -extract ApplicationProperties.CFBundleVersion raw "$info")
work=$(mktemp -d "$PWD/target/developer-id.XXXXXX")
options="$work/options.plist"
plutil -create xml1 "$options"
plutil -insert method -string developer-id "$options"
plutil -insert signingStyle -string automatic "$options"
plutil -insert teamID -string "$team" "$options"
xcodebuild -exportArchive -archivePath "$archive" -exportPath "$work/export" \
    -exportOptionsPlist "$options" -allowProvisioningUpdates
app="$work/export/RusTuberV.app"
codesign --verify --deep --strict "$app"

installer=$(security find-identity -v | awk -F'"' -v team="($team)" \
    '$2 ~ /^Developer ID Installer: / && index($2, team) {print $2; exit}')
pkg="RusTuberV-$version-$build-macos-arm64.pkg"
productbuild --sign "${installer:?Developer ID Installer certificate required}" --timestamp \
    --component "$app" /Applications "$work/$pkg"
pkgutil --check-signature "$work/$pkg"
read -r -p 'Apple Account (email): ' account
xcrun notarytool submit "$work/$pkg" --apple-id "$account" --team-id "$team" --wait
xcrun stapler staple "$work/$pkg"
xcrun stapler validate "$work/$pkg"
spctl --assess --type install -vv "$work/$pkg"
mv "$work/$pkg" release/
cd release
shasum -a 256 "$pkg" > "$pkg.sha256"
