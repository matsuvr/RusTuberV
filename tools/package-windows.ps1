# Build the x64 Microsoft Store MSIX and optionally the BOOTH setup ZIP.
param(
    [ValidatePattern('^\d+\.\d+\.\d+$')]
    [string]$Version = '1.0.2',
    [string]$NdiSdk = 'C:\Program Files\NDI\NDI 6 SDK',
    [string]$MsysRoot = 'C:\msys64',
    [string]$WindowsSdkBin,
    [int]$Jobs = 1,
    [switch]$Booth
)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$root = (Get-Location).Path
$packageBase = Join-Path $root "release/win-RusTuberV-$Version-x64"
$package = "$packageBase-msix"
$inputs = Join-Path $root 'release/inputs'
$artifact = "$packageBase.msix"
if ($Booth) {
    $makeNsis = (Get-Item -LiteralPath "${env:ProgramFiles(x86)}\NSIS\makensis.exe").FullName
    $setup = "$packageBase-setup.exe"
    $zip = "$packageBase.zip"
    foreach ($file in $setup, $zip) {
        if ((Test-Path -LiteralPath $file) -or (Test-Path -LiteralPath "$file.sha256")) {
            throw "Release artifact already exists: $file"
        }
    }
}
if (Test-Path -LiteralPath $package) { throw "Package already exists: $package" }
if ((Test-Path -LiteralPath $artifact) -or (Test-Path -LiteralPath "$artifact.sha256")) {
    throw "Release artifact already exists: $artifact"
}
# Store reserves revision 0 and requires a nonzero major even for 0.x releases.
$appVersion = [version]::Parse($Version)
if ($appVersion.Major -ge 65535 -or $appVersion.Minor -gt 65535 -or $appVersion.Build -gt 65535) {
    throw "Version outside MSIX range: $Version"
}
$packageVersion = [version]::new(($appVersion.Major + 1), $appVersion.Minor, $appVersion.Build, 0)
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
& "$PSScriptRoot/cargo-windows.ps1" -MsysRoot $MsysRoot -CargoArguments @('build', '--quiet', '--release', '--locked', '-p', 'vtuber-desktop', '-j', "$Jobs")
$builtAt = [DateTime]::UtcNow.ToString('o')
$executable = Join-Path $root 'target/llvm/x86_64-pc-windows-gnullvm/release/RusTuberV.exe'
New-Item -ItemType Directory -Path "$package/assets/models", "$package/licenses", $inputs -Force | Out-Null

Copy-Item -LiteralPath $executable, 'tracking_profile.toml', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'PRIVACY.md' -Destination $package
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
$manualFiles = git ls-files -- 'manual/*.md' 'manual/*.png'
if ($LASTEXITCODE -ne 0) { throw 'Cannot list tracked manual files' }
foreach ($file in $manualFiles) {
    $directory = Join-Path $package (Split-Path -Parent $file)
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    Copy-Item -LiteralPath $file -Destination $directory
}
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

[xml]$manifest = Get-Content -LiteralPath "$PSScriptRoot/windows-installer.appxmanifest" -Raw -Encoding UTF8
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

$executableHash = (Get-FileHash -LiteralPath "$package/RusTuberV.exe" -Algorithm SHA256).Hash.ToLowerInvariant()
$ndiVersion = (Get-Item -LiteralPath "$package/Processing.NDI.Lib.x64.dll").VersionInfo.FileVersion
$buildInfo = New-Item -ItemType Directory -Path "$root/release/build-info" -Force
@"
version=$Version
msix_version=$packageVersion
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
"@ | Set-Content -LiteralPath "$buildInfo/$(Split-Path -Leaf $artifact).txt" -Encoding UTF8

$files = Get-ChildItem -LiteralPath $package -File -Recurse | Sort-Object FullName
$files | ForEach-Object {
    $relative = $_.FullName.Substring($package.Length + 1).Replace('\', '/')
    "{0}  {1}" -f (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant(), $relative
} | Set-Content -LiteralPath "$package/SHA256SUMS.txt" -Encoding ASCII
$pending = "$package-$([guid]::NewGuid()).pending.msix"
try {
    & $makeAppx pack /d $package /p $pending /h SHA256 /no
    if ($LASTEXITCODE -ne 0) { throw "MakeAppx failed with exit code $LASTEXITCODE" }
    Move-Item -LiteralPath $pending -Destination $artifact
} finally {
    if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
}
$artifacts = @($artifact)
if ($Booth) {
    # Use the same staged files. Uninstall only files shipped by the installer.
    $remove = Join-Path $root "target/uninstall-$Version.nsh"
    $commands = $files | ForEach-Object {
        'Delete "$INSTDIR\{0}"' -f $_.FullName.Substring($package.Length + 1).Replace('$', '$$')
    }
    $directories = Get-ChildItem -LiteralPath $package -Directory -Recurse | Sort-Object FullName -Descending
    $commands += $directories | ForEach-Object {
        'RMDir "$INSTDIR\{0}"' -f $_.FullName.Substring($package.Length + 1).Replace('$', '$$')
    }
    try {
        [IO.File]::WriteAllLines($remove, [string[]]$commands, [Text.Encoding]::UTF8)
        & $makeNsis /V2 /WX "/DVERSION=$Version" "/DPACKAGE=$package" "/DOUTPUT=$setup" "/DREMOVE_LIST=$remove" "$PSScriptRoot/windows-installer.nsi"
        if ($LASTEXITCODE -ne 0) { throw "NSIS failed with exit code $LASTEXITCODE" }
    } finally {
        Remove-Item -LiteralPath $remove -ErrorAction SilentlyContinue
    }
    Compress-Archive -LiteralPath $setup -DestinationPath $zip -CompressionLevel NoCompression
    $artifacts += $setup, $zip
}
foreach ($file in $artifacts) {
    "{0}  {1}" -f (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant(), (Split-Path $file -Leaf) |
        Set-Content -LiteralPath "$file.sha256" -Encoding ASCII
    Write-Output "Created $file"
}
