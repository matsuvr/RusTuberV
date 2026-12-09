# Model check the selected specifications, then replay their traces against Rust.
[CmdletBinding()]
param(
    [switch]$ModelsOnly,
    [string]$MsysRoot = 'C:\msys64',
    [ValidateNotNullOrEmpty()][string[]]$Model
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$specs = Join-Path $root 'verification'
$models = @(Get-ChildItem -LiteralPath $specs -Filter '*.qnt' -File | Sort-Object Name)
if (!$models) { throw "No Quint models in $specs" }
if ($Model) {
    foreach ($name in $Model) {
        if ($name -cnotin $models.BaseName) { throw "Unknown Quint model: $name" }
    }
    $models = @($models | Where-Object { $_.BaseName -cin $Model })
}
# A separate directory per run also isolates Apalache logs and old witnesses.
$output = Join-Path $root ('target/quint/' + [guid]::NewGuid())
$null = New-Item -ItemType Directory -Path $output -Force

$npx = (Get-Command npx -CommandType Application | Select-Object -First 1).Source
function Invoke-Quint {
    $log = Join-Path $dir.FullName "$($args[0]).log"
    & $npx --yes '--package=@informalsystems/quint@0.34.0' -- quint @args *> $log
    if ($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $log -Tail 24
        throw "Quint $($args[0]) failed for $($dir.Name). Full log: $log"
    }
}

$previousTraces = $env:RUSTUBERV_QUINT_TRACES
Push-Location $output
try {
    foreach ($spec in $models) {
        $dir = New-Item -ItemType Directory -Path $spec.BaseName
        Invoke-Quint verify $spec.FullName --backend tlc --tlc-config (Join-Path $specs 'tlc.json') --invariant safety --verbosity 3
        Invoke-Quint test $spec.FullName --backend typescript --seed 2026 --out-itf (Join-Path $dir.FullName '{test}.json')
        Invoke-Quint run $spec.FullName --backend typescript --invariant safety --seed 2026 --max-samples 12 --n-traces 12 --max-steps 25 --verbosity 1 --out-itf (Join-Path $dir.FullName 'walk-{seq}.json')
    }
    if (!$ModelsOnly) {
        $env:RUSTUBERV_QUINT_TRACES = $output
        Set-Location $root
        $packages = @('app', 'avatar', 'camera', 'inference', 'ndi', 'platform', 'spout', 'syphon', 'tracking')
        $filters = if ($Model) { $models | ForEach-Object { "quint_$($_.BaseName)" } } else { 'quint_' }
        $cargoArgs = @('test', '--quiet', '--locked') + @($packages | ForEach-Object { '-p'; "vtuber-$_" }) +
            @('--lib', '-j', '1', '--', '--ignored') + @($filters)
        $log = Join-Path $output 'replay.log'
        try {
            if ($env:OS -eq 'Windows_NT') {
                & (Join-Path $PSScriptRoot 'cargo-windows.ps1') -MsysRoot $MsysRoot -CargoArguments $cargoArgs *> $log
            } else {
                & cargo @cargoArgs *> $log
                if ($LASTEXITCODE -ne 0) { throw 'Rust conformance tests failed' }
            }
        } catch {
            Get-Content -LiteralPath $log -Tail 24
            throw "Rust replay failed: $_. Full log: $log"
        }
        foreach ($spec in $models) {
            if (!(Test-Path -LiteralPath (Join-Path $output "$($spec.BaseName)/replayed"))) {
                throw "No Rust conformance test completed for $($spec.Name). Full log: $log"
            }
        }
    }
    $stages = if ($ModelsOnly) { 'models' } else { 'models and Rust replay' }
    Write-Host "Passed $($models.Count) Quint $stages. Logs and traces: $output"
} finally {
    $env:RUSTUBERV_QUINT_TRACES = $previousTraces
    Pop-Location
}
