# Reviewing a scan

The amber dot and dashed outline mark a suggestion for review. Choose **Next review** to step through these items, **Selected only** to isolate a box, or **Locate** in the inventory to find an ingredient. Selecting a box shows its label and score when available. Crowded photos show fewer labels but keep the full list of ingredients.

At the default 65% threshold, two independent detectors can resolve a 60–64% suggestion when they agree on the name and location. A strong local crop check can also resolve a borderline match. Weak predictions, conflicting labels and local AI corrections stay available for review. A **Detected** item still needs your confirmation before it goes into a recipe.

## Optional offline crop review

Use the project's existing Windows checkout and Python environment. The trained YOLO weights are local to that checkout. Stop the running backend before setup to free GPU memory.

```powershell
Set-Location C:\Fridge-2-Recipe
git switch main
git pull --ff-only origin main
.\backend\.venv\Scripts\python.exe .\scripts\check_scanner.py --setup
```

If the project uses the root virtual environment, use `.\.venv\Scripts\python.exe` instead. When the check finishes, start the backend as usual. Look for **Enabled for the next backend start** in the terminal.

Setup downloads about 780 MiB from [Google's SigLIP model](https://huggingface.co/google/siglip-base-patch16-224) at a pinned revision. It tests the local detector on ten photos with and without crop review. A fresh installation activates only if it beats both the previous 43 matches and the current YOLO baseline without losing any previously matched region from the current run. A failed check leaves the activation state unchanged. Setup uses temporary image storage and leaves the app database alone.

## What changes

- SigLIP checks the food inside existing boxes against ingredient names from the project's mapping. Changed labels need human review. Scores reflect image and text similarity and are not calibrated probabilities.
- This model cannot find a product when YOLO supplied no box for it. It can also mislabel mixed crops. Check new photos before relying on its suggestions.
- The classifier runs locally in batches of eight and takes the place of SmolVLM while enabled. The first scan loads the model. CPU review can be slow. Setup reports the time spent on review for each photo. If the model fails at runtime the scanner keeps the original YOLO results.
- This feature needs no API key. It leaves the application's separate Gemini settings untouched. For local-only scanning, set `GEMINI_VISION_ENABLED=false` and `GEMINI_AUTO_ANALYZE_ON_SCAN=false` in the backend environment and restart the backend.

## Check the result or switch back

Run the script without arguments to repeat the test with local files. Use `--report "path\to\FridgeComparison.json"` to replay an earlier report instead of running YOLO. Neither mode changes activation. The comparison bypasses SmolVLM and Gemini.

The 82 selected regions in `tests/fixtures/fridge_regions.json` are partial annotations for the photos in `tests/fixtures/fridge/`. Each match requires the same ingredient family and a box intersection-over-union of at least 0.50. A prediction can match only one region. Some of these photos informed the review thresholds, so this is a regression check. It cannot measure overall accuracy, precision or performance on unseen photos.

To switch back, run the command below and restart the backend. The model files stay on disk.

```powershell
.\backend\.venv\Scripts\python.exe .\scripts\check_scanner.py --disable
```
