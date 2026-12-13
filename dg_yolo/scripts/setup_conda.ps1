<#
.SYNOPSIS
Inspect an existing Conda environment, optionally install non-CUDA requirements.
.DESCRIPTION
Never creates a new Python environment or chooses/reinstalls CUDA or torch.
Pinned constraints protect installed torch/torchvision and their CUDA wheels.
#>
[CmdletBinding()]
param(
    [string]$EnvPrefix = (Join-Path $env:USERPROFILE '.conda\envs\yolov11'),
    [string]$CondaExe = '',
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$resolvedPrefix = (Resolve-Path -LiteralPath $EnvPrefix).Path
if (-not (Test-Path -LiteralPath (Join-Path $resolvedPrefix 'conda-meta'))) {
    throw "Not a Conda environment: $resolvedPrefix"
}
if (-not (Test-Path -LiteralPath (Join-Path $resolvedPrefix 'python.exe'))) {
    throw "Missing Python in Conda prefix: $resolvedPrefix"
}
if (-not $CondaExe) {
    if ($env:CONDA_EXE -and (Test-Path -LiteralPath $env:CONDA_EXE)) { $CondaExe = $env:CONDA_EXE }
    $condaCommand = Get-Command conda -ErrorAction SilentlyContinue
    if (-not $CondaExe -and $condaCommand) { $CondaExe = $condaCommand.Source }
    if (-not $CondaExe) {
        $candidates = @(
            (Join-Path $env:USERPROFILE 'miniconda3\Scripts\conda.exe'),
            (Join-Path $env:USERPROFILE 'anaconda3\Scripts\conda.exe'),
            'C:\ProgramData\miniconda3\Scripts\conda.exe',
            'C:\ProgramData\anaconda3\Scripts\conda.exe',
            'D:\Anaconda3\Scripts\conda.exe'
        )
        foreach ($candidate in $candidates) {
            if (Test-Path -LiteralPath $candidate) { $CondaExe = $candidate; break }
        }
    }
}
if (-not $CondaExe) { throw 'Conda executable not found. Pass -CondaExe with the existing conda.exe path.' }
Write-Host "Using existing Conda environment: $resolvedPrefix"
& $CondaExe run --no-capture-output -p $resolvedPrefix python (Join-Path $PSScriptRoot 'check_environment.py') --probe-gpu
if ($LASTEXITCODE -ne 0) { throw 'Environment probe failed. Resolve the existing installation before installing project dependencies.' }
if ($Install) {
    $constraintsPath = Join-Path $projectRoot 'reports\installed_torch_constraints.txt'
    & $CondaExe run --no-capture-output -p $resolvedPrefix python (Join-Path $PSScriptRoot 'check_environment.py') --constraints $constraintsPath
    if ($LASTEXITCODE -ne 0) { throw 'Could not lock existing torch/torchvision versions.' }
    # Install the pinned framework without resolving/replacing the CV/CUDA stack.
    & $CondaExe run --no-capture-output -p $resolvedPrefix python -m pip install --no-deps ultralytics==8.3.231
    if ($LASTEXITCODE -ne 0) { throw 'Pinned Ultralytics installation failed.' }
    # Supplementary packages do not depend on torch/torchvision/OpenCV.
    & $CondaExe run --no-capture-output -p $resolvedPrefix python -m pip install -r (Join-Path $projectRoot 'requirements-extra.txt') --constraint $constraintsPath
    if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed; no CUDA changes were requested.' }
    & $CondaExe run --no-capture-output -p $resolvedPrefix python (Join-Path $PSScriptRoot 'check_environment.py') --probe-gpu
    if ($LASTEXITCODE -ne 0) { throw 'Post-install environment probe failed.' }
}
Write-Host 'Existing Python / torch / torchvision / CUDA versions have been preserved.'
