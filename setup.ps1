param([string]$Python = 'python', [switch]$ReuseCuda)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($ReuseCuda) {
    & $Python -m venv --system-site-packages .venv-cuda
    $prPython = Join-Path $PSScriptRoot '.venv-cuda/Scripts/python.exe'
} else {
    & $Python -m venv .venv
    $prPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$env:TEMP = (New-Item -Force -ItemType Directory '.cache/tmp').FullName
$env:TMP = $env:TEMP
if (-not $ReuseCuda) {
    & $prPython -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $prPython -m pip install --no-cache-dir --index-url https://pypi.org/simple -r requirements.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $prPython -c 'import torch; print(torch.__version__, torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU")'
