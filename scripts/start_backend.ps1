$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\backend")
$env:YOLO_CONFIG_DIR = (Resolve-Path "..\ml_models\yolo\.ultralytics").Path
$env:MPLCONFIGDIR = (Resolve-Path "..\ml_models\yolo\.matplotlib").Path
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
