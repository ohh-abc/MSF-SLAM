<# Train the six architecture variants sequentially using an existing Conda env. #>
[CmdletBinding()]
param(
    [string]$CondaExe = 'D:\Anaconda3\Scripts\conda.exe',
    [string]$Environment = 'yolov11',
    [string]$Config = 'configs/train-rtx3080ti.yaml',
    [string]$Data = 'configs/data.yaml',
    [int]$Epochs = 200,
    [int]$Batch = 4,
    [int]$Accumulate = 4,
    [int]$Seed = 0,
    [string]$Device = '0'
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
Push-Location -LiteralPath $projectRoot
try {
    foreach ($variant in @('baseline', 'repconv', 'dcnv3', 'dyhead', 'p2', 'full')) {
        & $CondaExe run --no-capture-output -n $Environment python train.py --config $Config --data $Data --epochs $Epochs --batch $Batch --accumulate $Accumulate --seed $Seed --device $Device --ablation $variant --name "yolo11n_$variant"
        if ($LASTEXITCODE -ne 0) { throw "Ablation failed: $variant" }
    }
} finally {
    Pop-Location
}
