# Build and package the default-feature Windows x64 executable in one invocation.
param(
    [ValidatePattern('^\d+\.\d+\.\d+$')]
    [string]$Version = '0.2.8',
    [string]$NdiSdk = 'C:\Program Files\NDI\NDI 6 SDK',
    [string]$MsysRoot = 'C:\msys64',
    [switch]$Installer,
    [ValidatePattern('^[0-9a-fA-F]{40}$')]
    [string]$SigningCertificateThumbprint,
    [string]$WindowsSdkBin,
    [string]$TimestampUrl
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$root = (Get-Location).Path
$packageBase = Join-Path $root "release/win-RusTuberV-$Version-x64"
$package = if ($Installer) { "$packageBase-msix" } else { $packageBase }
$inputs = Join-Path $root 'release/inputs'
$artifact = if ($Installer) { "$packageBase.msix" } else { "$packageBase.zip" }
if (Test-Path -LiteralPath $package) { throw "Package already exists: $package" }
if ((Test-Path -LiteralPath $artifact) -or (Test-Path -LiteralPath "$artifact.sha256")) {
    throw "Release artifact already exists: $artifact"
}
if ($Installer) {
    if ($SigningCertificateThumbprint) {
        $certificate = Get-Item -LiteralPath "Cert:\CurrentUser\My\$SigningCertificateThumbprint"
        if (-not $certificate.HasPrivateKey) { throw 'The signing certificate has no private key' }
    } elseif ($TimestampUrl) {
        throw '-TimestampUrl requires -SigningCertificateThumbprint'
    }
    $packageVersion = [version]::Parse("$Version.0")
    if ($packageVersion -eq [version]'0.0.0.0' -or
        $packageVersion.Major -gt 65535 -or $packageVersion.Minor -gt 65535 -or $packageVersion.Build -gt 65535) {
        throw "Invalid MSIX version: $packageVersion"
    }
    if (-not $WindowsSdkBin) {
        $sdkVersions = "${env:ProgramFiles(x86)}\Windows Kits\10\bin"
        $sdk = Get-ChildItem -LiteralPath $sdkVersions -Directory -Filter '10.0.*' -ErrorAction SilentlyContinue |
            Where-Object {
                Test-Path -LiteralPath "$($_.FullName)/x64/makeappx.exe" -PathType Leaf
            } | Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
        if (-not $sdk) { throw 'Install the Windows SDK or specify -WindowsSdkBin' }
        $WindowsSdkBin = Join-Path $sdk.FullName 'x64'
    }
    $makeAppx = (Get-Item -LiteralPath (Join-Path $WindowsSdkBin 'makeappx.exe')).FullName
    if ($SigningCertificateThumbprint) {
        $signTool = (Get-Item -LiteralPath (Join-Path $WindowsSdkBin 'signtool.exe')).FullName
    }
}

# Capture provenance for the build we actually package, never a pre-existing exe.
$sourceCommit = git rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw 'Cannot read source commit' }
$sourceStatus = git status --porcelain --untracked-files=normal
if ($LASTEXITCODE -ne 0) { throw 'Cannot read source status' }
$sourceDirty = [bool]$sourceStatus
$compiler = & (Join-Path $MsysRoot 'clang64/bin/rustc.exe') -V
if ($LASTEXITCODE -ne 0) { throw 'Cannot read compiler version' }
$env:NDI_SDK_DIR = $NdiSdk
$env:NDI_RUNTIME_DLL = Join-Path $NdiSdk 'Bin/x64/Processing.NDI.Lib.x64.dll'
& "$PSScriptRoot/cargo-windows.ps1" -MsysRoot $MsysRoot -CargoArguments @('build', '--quiet', '--release', '--locked', '-p', 'vtuber-desktop', '-j', '1')
$builtAt = [DateTime]::UtcNow.ToString('o')
$executable = Join-Path $root 'target/llvm/x86_64-pc-windows-gnullvm/release/RusTuberV.exe'
New-Item -ItemType Directory -Path "$package/assets/models", "$package/licenses", $inputs -Force | Out-Null

Copy-Item -LiteralPath $executable, 'tracking_profile.toml', 'LICENSE', 'THIRD_PARTY_NOTICES.md' -Destination $package
Copy-Item -LiteralPath 'assets/models/manifest.toml', 'assets/models/LICENSE.mediapipe.txt' -Destination "$package/assets/models"
Copy-Item -LiteralPath 'assets/models/face_landmarker.task', 'assets/models/pose_landmarker_full.task', 'assets/models/hand_landmarker.task' -Destination "$package/assets/models"
Copy-Item -LiteralPath 'assets/fonts/LICENSE-LINESeed.txt', 'assets/fonts/LICENSE-NotoSansCJK.txt', 'vendor/mediapipe-rs/NOTICE' -Destination "$package/licenses"
Copy-Item -LiteralPath 'vendor/bevy_vrm1/LICENSE-MIT' -Destination "$package/licenses/bevy_vrm1-MIT.txt"
Copy-Item -LiteralPath 'vendor/bevy_vrm1/LICENSE-APACHE2' -Destination "$package/licenses/bevy_vrm1-Apache-2.0.txt"
Copy-Item -LiteralPath 'vendor/bevy_vrm1/NOTICE' -Destination "$package/licenses/bevy_vrm1-NOTICE.txt"
Copy-Item -LiteralPath 'vendor/nokhwa/LICENSE' -Destination "$package/licenses/nokhwa-Apache-2.0.txt"
Copy-Item -LiteralPath 'vendor/spout2-sys/LICENSE' -Destination "$package/licenses/spout2-sys-BSD-2-Clause.txt"
Copy-Item -LiteralPath 'vendor/spout2-sys/LICENSE.spout2-rs' -Destination "$package/licenses/spout2-rs-BSD-2-Clause.txt"
Copy-Item -LiteralPath 'vendor/spout2-sys/vendor/Spout2/LICENSE' -Destination "$package/licenses/Spout2-BSD-2-Clause.txt"
Copy-Item -LiteralPath 'vendor/spout2-sys/NOTICE' -Destination "$package/licenses/Spout2-NOTICE.txt"
Copy-Item -LiteralPath 'manual' -Destination $package -Recurse
Copy-Item -LiteralPath "$NdiSdk/Bin/x64/Processing.NDI.Lib.x64.dll", "$NdiSdk/Bin/x64/Processing.NDI.Lib.Licenses.txt" -Destination $package
Copy-Item -LiteralPath "$NdiSdk/NDI SDK License Agreement.pdf" -Destination "$package/NDI_SDK_LICENSE_AGREEMENT.pdf"
Copy-Item -LiteralPath "$MsysRoot/clang64/bin/libunwind.dll", "$MsysRoot/clang64/bin/libc++.dll" -Destination $package
Copy-Item -LiteralPath "$MsysRoot/clang64/share/licenses/libc++/LICENSE" -Destination "$package/licenses/LLVM-libcxx-LICENSE.txt"
Copy-Item -LiteralPath "$MsysRoot/clang64/share/licenses/libunwind/LICENSE" -Destination "$package/licenses/LLVM-libunwind-LICENSE.txt"
Copy-Item -LiteralPath "$MsysRoot/clang64/share/licenses/crt" -Destination "$package/licenses/MinGW-w64-CRT" -Recurse
Copy-Item -LiteralPath 'tools/windows-runtime-terms.txt' -Destination "$package/RUNTIME-TERMS.txt"

# Pin the official wheel rather than repackaging an unverified local cache.
$wheel = Join-Path $inputs 'mediapipe-0.10.35-py3-none-win_amd64.whl'
$wheelUrl = 'https://files.pythonhosted.org/packages/5b/f6/763477e9aeed98accc984ed6ee3f11a21a0c5fd1d1c6586b8d07067748ff/mediapipe-0.10.35-py3-none-win_amd64.whl'
$wheelHash = 'B08F001CF3C3CD0D88D9ED68F3368DC8A4913F568281A93117F083115AA672BA'
if (-not (Test-Path -LiteralPath $wheel)) { Invoke-WebRequest -Uri $wheelUrl -OutFile $wheel }
if ((Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash -ne $wheelHash) { throw 'MediaPipe wheel SHA-256 mismatch' }
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [System.IO.Compression.ZipFile]::OpenRead($wheel)
try {
    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('mediapipe/tasks/c/libmediapipe.dll'), "$package/libmediapipe.dll")
    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry('mediapipe-0.10.35.dist-info/licenses/LICENSE'), "$package/licenses/MediaPipe-LICENSE.txt")
} finally { $archive.Dispose() }

$readme = @'
RusTuberV for Windows (x64)

日本語: ZIPを「すべて展開」して、RusTuberV.exeをダブルクリックします。
「VRMを読み込む…」でご自身のVRMを選び、「入力カメラ」を選択してください。
モデル・推論ライブラリ・NDIランタイム・Spout2送信機能を同梱しています。
実行ファイルと同梱ファイルは同じフォルダーに置いたまま使用してください。
OBSへ送るときは「NDI・Spout2出力」を開き、使用する方式の送信を開始します。
同じPCのOBSへSpout2で送る手順: manual/SPOUT2.md
利用マニュアル: manual/ja/README.md
https://github.com/matsuvr/RusTuberV/tree/main/manual/ja

English: Extract the entire ZIP and double-click RusTuberV.exe.
Load your own VRM avatar and select your webcam. All inference models and
runtime libraries are included, together with Spout2 output.
Keep the executable and bundled files together. Manual: manual/en/README.md
Open NDI & Spout2 output to start your chosen transport.
For Spout2 to OBS on this PC, see manual/SPOUT2.md (English section).
Chinese manual: manual/zh-CN/README.md; Korean manual: manual/ko/README.md

Requires Windows 10/11 x64, a compatible GPU/driver, and a webcam for tracking.
Windows N editions require the Microsoft Media Feature Pack for webcam input.
Prepare your own VRM avatar. Looking Glass output requires Looking Glass Bridge.

Read RUNTIME-TERMS.txt before using the bundled proprietary runtimes.
Application source: MIT (LICENSE). Other components: THIRD_PARTY_NOTICES.md
and licenses/. NDI SDK terms: NDI_SDK_LICENSE_AGREEMENT.pdf.
NDI® is a registered trademark of Vizrt NDI AB. https://ndi.video
'@
if ($Installer) {
    $readme = $readme.Replace('ZIPを「すべて展開」して、RusTuberV.exeをダブルクリックします。', 'インストール後、スタートメニューから「RusTuberV」を開きます。')
    $readme = $readme.Replace('Extract the entire ZIP and double-click RusTuberV.exe.', 'After installation, open RusTuberV from the Start menu.')
}
$readme | Set-Content -LiteralPath "$package/README.txt" -Encoding UTF8

if ($Installer) {
    [xml]$manifest = Get-Content -LiteralPath "$PSScriptRoot/windows-installer.appxmanifest" -Raw -Encoding UTF8
    if ($SigningCertificateThumbprint) {
        $manifest.Package.Identity.SetAttribute('Publisher', $certificate.Subject)
    }
    $manifest.Package.Identity.SetAttribute('Version', $packageVersion.ToString())
    $manifest.Save("$package/AppxManifest.xml")

    $logoDirectory = New-Item -ItemType Directory -Path "$package/assets/msix"
    Add-Type -AssemblyName System.Drawing
    $icon = [System.Drawing.Bitmap]::new((Join-Path $root 'assets/icons/rustuberv-app-icon-256.png'))
    try {
        foreach ($size in 44, 50, 150) {
            $logo = [System.Drawing.Bitmap]::new($icon, $size, $size)
            try {
                $logo.Save((Join-Path $logoDirectory.FullName "Logo$size.png"), [System.Drawing.Imaging.ImageFormat]::Png)
            } finally { $logo.Dispose() }
        }
    } finally { $icon.Dispose() }
}

$executableHash = (Get-FileHash -LiteralPath "$package/RusTuberV.exe" -Algorithm SHA256).Hash.ToLowerInvariant()
$ndiVersion = (Get-Item -LiteralPath "$package/Processing.NDI.Lib.x64.dll").VersionInfo.FileVersion
@"
version=$Version
source_commit=$sourceCommit
source_dirty=$sourceDirty
built_at_utc=$builtAt
executable_sha256=$executableHash
target=x86_64-pc-windows-gnullvm
features=ndi-output
compiler=$compiler
ndi_version=$ndiVersion
mediapipe_version=0.10.35
mediapipe_wheel_url=$wheelUrl
mediapipe_wheel_sha256=$wheelHash
"@ | Set-Content -LiteralPath "$package/BUILD-INFO.txt" -Encoding UTF8

$files = Get-ChildItem -LiteralPath $package -File -Recurse | Sort-Object FullName
$files | ForEach-Object {
    $relative = $_.FullName.Substring($package.Length + 1).Replace('\', '/')
    "{0}  {1}" -f (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant(), $relative
} | Set-Content -LiteralPath "$package/SHA256SUMS.txt" -Encoding ASCII
if ($Installer) {
    $pending = "$package-$([guid]::NewGuid()).pending.msix"
    try {
        & $makeAppx pack /d $package /p $pending /h SHA256 /no
        if ($LASTEXITCODE -ne 0) { throw "MakeAppx failed with exit code $LASTEXITCODE" }
        if ($SigningCertificateThumbprint) {
            $signArguments = @('sign', '/fd', 'SHA256', '/s', 'My', '/sha1', $certificate.Thumbprint)
            if ($TimestampUrl) { $signArguments += @('/tr', $TimestampUrl, '/td', 'SHA256') }
            & $signTool @signArguments $pending
            if ($LASTEXITCODE -ne 0) { throw "SignTool failed with exit code $LASTEXITCODE" }
        }
        Move-Item -LiteralPath $pending -Destination $artifact
    } finally {
        if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
    }
} else {
    Compress-Archive -LiteralPath $package -DestinationPath $artifact
}
"{0}  {1}" -f (Get-FileHash -LiteralPath $artifact -Algorithm SHA256).Hash.ToLowerInvariant(), (Split-Path $artifact -Leaf) |
    Set-Content -LiteralPath "$artifact.sha256" -Encoding ASCII
Write-Output "Created $artifact"
