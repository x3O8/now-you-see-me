# Running CV-3 ("Seen before?") on Kaggle

Both `cv3_kaggle_notebook.ipynb` (recommended) and `cv3_kaggle_pipeline.py` are **100% self-contained** — they embed the exact tested `core/`, `training/`, `evaluation/`, and `configs/r18.yaml` files directly, so you do **not** need to upload or clone the repository on Kaggle.

## 1 · Dataset Options (No manual code edits needed)

| Priority | Option | What you do |
|---|---|---|
| **1 (Recommended)** | **Attach Kaggle dataset** | In your Kaggle notebook, click **+ Add Input** → search **`pengcw1/market-1501`** → click **Add**. The script automatically scans `/kaggle/input` and locates `bounding_box_train`, `query`, and `bounding_box_test` regardless of nesting depth. |
| **2 (Zero setup)** | **Direct official download via `gdown`** | If nothing is attached under `/kaggle/input`, the script downloads the official `Market-1501-v15.09.15.zip` (~150 MB) from Google Drive ID `0B8-rUzbwVRk0c054eEozWG9COHM` straight into `/kaggle/working/private/market` (detects HTML quota pages and checks ZIP integrity). Requires **Internet: ON**. |
| **3 (Fallback)** | **Your own Google Drive or uploaded ZIP** | Download `Market-1501-v15.09.15.zip` locally, upload it to Google Drive (share "Anyone with the link") and set `GDRIVE_FILE_ID` — OR upload it as a private Kaggle Dataset and set `LOCAL_ZIP_PATH` (or `MARKET_DATA_DIR`). |

> **Why Option 1 is best:** Kaggle's `pengcw1/market-1501` dataset loads instantly from local NVMe with zero Google Drive quota errors. And Option 2 works automatically if Google Drive isn't throttling the official link.

## 2 · Step-by-Step on Kaggle

1. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook**.
2. File → **Import Notebook** → upload `kaggle/cv3_kaggle_notebook.ipynb` (or paste `kaggle/cv3_kaggle_pipeline.py` into a Kaggle Python Script).
3. In the right **Settings** sidebar:
   - **Accelerator:** `GPU T4 x2` or `GPU P100`
   - **Internet:** `ON` (required for torchvision `IMAGENET1K_V1` pretrained weights and installing `onnx`/`onnxruntime`)
4. Click **+ Add Input** → search **`pengcw1/market-1501`** → **Add** (optional; falls back to `gdown` automatically if skipped).
5. Click **Run All**. On a T4/P100 GPU, 12 epochs of ResNet-18 on Market-1501 typically takes just a few minutes (plus ONNX export, calibration, final official test, 5 error panels, and CPU thread sweep).
6. Note on **data provenance check**: `evaluation/final.py` checks that `query` has `3,368` files, `bounding_box_test` has `750` positive PIDs, and zero PIDs overlap `bounding_box_train` (`751` positive PIDs). If a third-party Kaggle mirror has missing/extra files, switch to Option 2 (official Google Drive archive) or Option 3.

## 3 · Download Results & Plug Into Local Repo

From Kaggle's **Output** panel (`/kaggle/working/`), download:

1. **`cv3_output_bundle.zip`** (safe for Git — contains NO Market-1501 pixels):
   Extract straight into `c:\Users\abhij\Desktop\RSKD\` so it populates:
   - `release/` (`baseline.onnx`, `best.onnx`, `model_manifest.json`, `frozen.json`)
   - `splits/` (`fit.txt`, `selection.txt`, `calibration.txt`, `validation.txt`, `manifest.json`)
   - `reports/` (`data_provenance.json`, `training_log.json`, `training_curve.csv/.png`, `export_parity.json`, `calibration_report.json`, `calibration_curves.png`, `calibration_curve_*.csv`, `final_results.json`, `failure_records.json/.md`, `benchmark_kaggle_cpu.json`)
2. **`cv3_private_review_LOCAL_ONLY.zip`** (**DO NOT COMMIT!**):
   Extract into `private/review/` locally (already in `.gitignore`) so you can inspect the 5 mismatch panels for your 7-minute walkthrough video and fill in the text captions in `reports/failure_records.md`.

## 4 · Launch the App

Once `release/frozen.json`, `release/best.onnx`, and `release/baseline.onnx` are in place:

```bash
docker compose up
```

Then open `http://127.0.0.1:8080`.
