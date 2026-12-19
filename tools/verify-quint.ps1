<#
.SYNOPSIS
Check Quint safety invariants, then replay scenarios and sampled traces against Rust.
.DESCRIPTION
Use -List to find the test for a model. Run the affected models together after
changing event order, state transitions or admission rules. Omit -Model for
cross-cutting or shared replay changes. -ModelsOnly checks invariants and
scenarios without generating traces for Rust. No reports are saved.

For a new contract, add verification/<name>.qnt with init, step, safety and a
run ending in Test. Include a refusal case and check what must stay unchanged.
Add one ignored library test named quint_<name> under crates/<package>/src.
Replay the events through the real entry point and compare observable results.
.EXAMPLE
./tools/verify-quint.ps1 -List
.EXAMPLE
./tools/verify-quint.ps1 -Model preview_consent,review
.EXAMPLE
./tools/verify-quint.ps1 -Model arm_path -ModelsOnly
#>
[CmdletBinding()]
param(
    [switch]$List,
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

# The quint_<model> test is the registration. Keep a single source of truth for
# the owning package, including models replayed outside their production crate.
if ($List -or !$ModelsOnly) {
    $crates = Join-Path $root 'crates'
    $tests = Get-ChildItem -LiteralPath $crates -Recurse -File -Filter '*.rs' |
        Select-String -CaseSensitive -Pattern '^\s*fn quint_(\w+)\('
    $contracts = foreach ($spec in $models) {
        $test = @($tests | Where-Object { $_.Matches[0].Groups[1].Value -ceq $spec.BaseName })
        if ($test.Count -ne 1) {
            throw "Expected one Rust test named quint_$($spec.BaseName), found $($test.Count)"
        }
        $path = [IO.Path]::GetRelativePath($crates, $test[0].Path).Replace('\', '/')
        [pscustomobject]@{
            Model = $spec.BaseName
            Package = $path.Split('/')[0]
            Replay = "crates/${path}:$($test[0].LineNumber)"
        }
    }
    if ($List) { return $contracts }
}
# Resolve the pinned executable once, even when checking several contracts.
$npx = (Get-Command npx -CommandType Application | Select-Object -First 1).Source
$quint = & $npx --yes --prefer-offline '--package=@informalsystems/quint@0.34.0' -- pwsh -NoProfile -Command '(Get-Command quint -CommandType Application)[0].Source'
if ($LASTEXITCODE -ne 0 -or !$quint) { throw 'Could not resolve Quint 0.34.0' }

function Invoke-Quint {
    $messages = & $quint @args 2>&1
    if ($LASTEXITCODE -ne 0) {
        $messages | Select-Object -Last 24 | Out-Host
        throw "Quint $($args[0]) failed for $($spec.BaseName)"
    }
}

# Isolate tool scratch files and the ITF handoff under the ignored build tree.
$scratch = Join-Path $root 'target/quint'
$output = Join-Path $scratch ([guid]::NewGuid().ToString())
$null = New-Item -ItemType Directory -Path $output
$previousTraces = $env:RUSTUBERV_QUINT_TRACES
$oldTemp, $oldTmp, $oldTmpDir = $env:TEMP, $env:TMP, $env:TMPDIR
Push-Location $output
try {
    # Quint also creates a TLC workspace in the system temporary directory.
    $env:TEMP = $env:TMP = $env:TMPDIR = $output
    foreach ($spec in $models) {
        Write-Verbose "Checking $($spec.BaseName)"
        Invoke-Quint verify $spec.FullName --backend tlc --tlc-config (Join-Path $specs 'tlc.json') --invariant safety --verbosity 3
        if ($ModelsOnly) {
            Invoke-Quint test $spec.FullName --backend typescript --seed 2026
            continue
        }
        $dir = New-Item -ItemType Directory -Path $spec.BaseName
        Invoke-Quint test $spec.FullName --backend typescript --seed 2026 --out-itf (Join-Path $dir.FullName '{test}.json')
        Invoke-Quint run $spec.FullName --backend typescript --invariant safety --seed 2026 --max-samples 12 --n-traces 12 --max-steps 25 --verbosity 1 --out-itf (Join-Path $dir.FullName 'walk-{seq}.json')
    }
    if (!$ModelsOnly) {
        $env:RUSTUBERV_QUINT_TRACES = $output
        Set-Location $root
        $packages = $contracts.Package | Sort-Object -Unique
        Write-Verbose "Replaying in $($packages -join ', ')"
        $filters = if ($Model) { $models | ForEach-Object { "quint_$($_.BaseName)" } } else { 'quint_' }
        $cargoArgs = @('test', '--quiet', '--locked') + @($packages | ForEach-Object { '-p'; $_ }) +
            @('--lib', '-j', '1', '--', '--ignored', '--test-threads=1') + @($filters)
        $diagnostics = [Collections.Generic.List[string]]::new()
        try {
            if ($env:OS -eq 'Windows_NT') {
                & (Join-Path $PSScriptRoot 'cargo-windows.ps1') -MsysRoot $MsysRoot -CargoArguments $cargoArgs 2>&1 |
                    ForEach-Object { $diagnostics.Add($_) }
            } else {
                & cargo @cargoArgs 2>&1 | ForEach-Object { $diagnostics.Add($_) }
                if ($LASTEXITCODE -ne 0) { throw 'Rust conformance tests failed' }
            }
        } catch {
            $diagnostics | Select-Object -Last 24 | Out-Host
            throw "Rust replay failed: $_"
        }
        foreach ($spec in $models) {
            if (!(Test-Path -LiteralPath (Join-Path $output "$($spec.BaseName)/replayed"))) {
                throw "No Rust conformance test completed for $($spec.Name)"
            }
        }
    }
    $stages = if ($ModelsOnly) { 'models' } else { 'models and Rust replay' }
} finally {
    $env:TEMP, $env:TMP, $env:TMPDIR = $oldTemp, $oldTmp, $oldTmpDir
    $env:RUSTUBERV_QUINT_TRACES = $previousTraces
    Pop-Location
    if ((Split-Path -Parent (Resolve-Path -LiteralPath $output).Path) -ne $scratch) {
        throw "Unexpected Quint scratch directory: $output"
    }
    Remove-Item -LiteralPath $output -Recurse -Force
}
Write-Host "Passed $($models.Count) Quint $stages."
