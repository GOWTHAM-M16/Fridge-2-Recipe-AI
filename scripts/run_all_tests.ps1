$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$env:PYTHONPATH = $root
Set-Location (Join-Path $root "backend")
.\.venv\Scripts\ruff.exe check app ..\aimodel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\pytest.exe ..\tests -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Set-Location (Join-Path $root "frontend")
node --test ..\tests\unit\test_bbox_coords.mjs ..\tests\unit\test_recipe_images.mjs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
npm run build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
