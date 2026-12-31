$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\backend")

# The model cache directories are absent on a fresh checkout.
$modelDir = Join-Path $PSScriptRoot "..\ml_models\yolo"
$env:YOLO_CONFIG_DIR = [System.IO.Directory]::CreateDirectory((Join-Path $modelDir ".ultralytics")).FullName
$env:MPLCONFIGDIR = [System.IO.Directory]::CreateDirectory((Join-Path $modelDir ".matplotlib")).FullName

.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
