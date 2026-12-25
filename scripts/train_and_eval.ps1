$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location (Join-Path $root "backend")
.\.venv\Scripts\python.exe -u ..\aimodel\preprocessing\prepare_dataset.py
.\.venv\Scripts\python.exe -u ..\aimodel\training\train_detector.py --arch yolov8m --epochs 35 --patience 10 --batch 4 --imgsz 640
.\.venv\Scripts\python.exe -u ..\aimodel\evaluation\evaluate_detector.py --weights ..\aimodel\weights\fridge2recipe_yolov8m_best.pt
