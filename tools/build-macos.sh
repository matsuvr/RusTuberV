#!/bin/bash
# One sandboxed Xcode archive for development and Mac App Store distribution.
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(uname -m)" = arm64
export MACOSX_DEPLOYMENT_TARGET=14.0
export NDI_SDK_DIR="${NDI_SDK_DIR:-/Library/NDI SDK for Apple}"
package=$(cargo pkgid --quiet --locked -p vtuber-desktop)
version=${package##*@}
build=${BUILD_NUMBER:-1}
[[ "$build" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive BUILD_NUMBER" >&2; exit 1; }
if [[ -n "${DEVELOPMENT_TEAM:-}" ]]; then
    archive="$PWD/release/RusTuberV-$version-$build.xcarchive"
    signing=(-allowProvisioningUpdates "DEVELOPMENT_TEAM=$DEVELOPMENT_TEAM")
else
    archive="$PWD/target/release/RusTuberV.xcarchive"
    # Library validation needs a Team ID, which ad-hoc signatures lack.
    signing=(CODE_SIGN_STYLE=Manual CODE_SIGN_IDENTITY=- ENABLE_HARDENED_RUNTIME=NO)
fi

cargo build --quiet --locked --release -p vtuber-desktop --target-dir target \
    --config profile.release.debug=1 --config 'profile.release.package."*".debug=0'
mkdir -p release/inputs
work=$(mktemp -d "$PWD/target/store.XXXXXX")
trap 'rm -rf "$work"' EXIT
contents="$work/Contents"
resources="$contents/Resources"
frameworks="$contents/Frameworks"
mkdir -p "$contents/MacOS" "$resources/assets/models" "$resources/licenses" "$frameworks"
cp target/release/RusTuberV "$contents/MacOS/"
cp apps/desktop/macos/PrivacyInfo.xcprivacy "$resources/"
cp -R apps/desktop/macos/*.lproj "$resources/"
cp tracking_profile.toml LICENSE THIRD_PARTY_NOTICES.md PRIVACY.md "$resources/"
cp assets/models/manifest.toml assets/models/LICENSE.mediapipe.txt "$resources/assets/models/"
cp -R manual "$resources/"
cp licenses/Syphon-License.txt assets/fonts/LICENSE-*.txt "$resources/licenses/"
cp vendor/mediapipe-rs/NOTICE "$resources/licenses/MediaPipe-rs-NOTICE.txt"
cp vendor/bevy_vrm1/NOTICE "$resources/licenses/bevy_vrm1-NOTICE.txt"
cp vendor/bevy_vrm1/LICENSE-MIT "$resources/licenses/bevy_vrm1-MIT.txt"
cp vendor/bevy_vrm1/LICENSE-APACHE2 "$resources/licenses/bevy_vrm1-Apache-2.0.txt"
cp vendor/nokhwa/LICENSE "$resources/licenses/nokhwa-Apache-2.0.txt"
cp vendor/winit/LICENSE "$resources/licenses/winit-Apache-2.0.txt"
cp tools/macos-runtime-terms.txt "$resources/RUNTIME-TERMS.txt"
cp "$NDI_SDK_DIR/NDI SDK License Agreement.pdf" "$resources/licenses/NDI_SDK_LICENSE_AGREEMENT.pdf"
cp "$NDI_SDK_DIR/lib/macOS/libndi_licenses.txt" "$resources/licenses/"
cp "$NDI_SDK_DIR/lib/macOS/libndi.dylib" "$frameworks/"

wheel=release/inputs/mediapipe-0.10.35-py3-none-macosx_11_0_arm64.whl
sha256=3b31376f34ca3665e34b834565996464cd66c9c91316e914fa7f149c891ce7ac
if [[ ! -f "$wheel" ]]; then
    curl -fsSL "https://files.pythonhosted.org/packages/aa/c2/439e948d2a9a542498aee5d8fa3fb91ac6f4478be5d502f0c78ca3fb2333/${wheel##*/}" -o "$work/mediapipe.whl"
    mv "$work/mediapipe.whl" "$wheel"
fi
printf '%s  %s\n' "$sha256" "$wheel" | shasum -a 256 -c -
unzip -p "$wheel" mediapipe/tasks/c/libmediapipe.dylib > "$frameworks/libmediapipe.dylib"
unzip -p "$wheel" mediapipe-0.10.35.dist-info/licenses/LICENSE > "$resources/licenses/MediaPipe-LICENSE.txt"

# Reuse the supplied PNG sizes, resizing only the missing 512px image.
iconset="$work/RusTuberV.iconset"
mkdir -p "$iconset"
for size in 16 32 128 256; do
    cp "assets/icons/rustuberv-app-icon-$size.png" "$iconset/icon_${size}x${size}.png"
done
for size in 16 32 128 512; do
    cp "assets/icons/rustuberv-app-icon-$((size * 2)).png" "$iconset/icon_${size}x${size}@2x.png"
done
sips --resampleHeightWidth 512 512 assets/icons/rustuberv-app-icon-1024.png \
    --out "$iconset/icon_512x512.png" >/dev/null
cp "$iconset/icon_512x512.png" "$iconset/icon_256x256@2x.png"
iconutil --convert icns "$iconset" --output "$resources/rustuberv-app.icns"

bash tools/build-syphon-macos.sh "$frameworks" "$work"
xcodebuild -quiet archive -project apps/desktop/macos/RusTuberV.xcodeproj \
    -scheme RusTuberV -configuration Release -destination 'generic/platform=macOS' \
    -derivedDataPath "$PWD/target/store-xcode" -archivePath "$archive" \
    "RUSTUBERV_CONTENTS=$contents" "MARKETING_VERSION=$version" "CURRENT_PROJECT_VERSION=$build" \
    "${signing[@]}"
app="$archive/Products/Applications/RusTuberV.app"
mkdir -p "$archive/dSYMs"
dsymutil target/release/RusTuberV -o "$archive/dSYMs/RusTuberV.app.dSYM"
ditto "$work/Syphon.framework.dSYM" "$archive/dSYMs/Syphon.framework.dSYM"
codesign --verify --deep --strict "$app"
# Check the final executable and embedded frameworks, including symbol strings.
if LC_ALL=C grep -aElr 'CGSSetWindowBackgroundBlurRadius|CGSMainConnectionID' "$app/Contents/MacOS" "$app/Contents/Frameworks"; then
    echo "Private window blur API found in archive" >&2
    exit 1
else
    [[ $? == 1 ]] || exit 1
fi
codesign -d --entitlements - --xml "$app" | plutil -extract 'com\.apple\.security\.app-sandbox' raw - | grep -qx true
printf 'Built %s\n' "$archive"
