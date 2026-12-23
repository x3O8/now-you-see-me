# Seen before?

Enrol named targets (1–5 photos each) and search a new photo locally on CPU using a ResNet-18 metric encoder behind Nginx + FastAPI + ONNX Runtime + SQLite WAL. Unknown objects are declined as `new` using a validation-calibrated cosine distance limit, while still displaying up to five closest alternatives.

**Scope:** Solo CV-3 research submission (Market-1501 pedestrian cross-camera benchmark; kept strictly separate from team S8 crowd analysis). A pedestrian model resized to `256x128` (`HxW`) may fail or distort wide objects; vessel/other domains require separate in-domain data, aspect-preserving crops, and fresh calibration.

**Environment:** CPU/RAM/OS: `pending` · Training GPU: `Kaggle T4/P100 (pending run)` · Model version: `pending (copy Kaggle release bundle into release/)`

## Quickstart

1. Run training, export, calibration, and sealed evaluation on Kaggle using [`kaggle/cv3_kaggle_notebook.ipynb`](kaggle/cv3_kaggle_notebook.ipynb) (see [`kaggle/KAGGLE_GUIDE.md`](kaggle/KAGGLE_GUIDE.md)).
2. Extract `cv3_output_bundle.zip` into the repo root so `release/frozen.json`, `release/best.onnx`, and `release/baseline.onnx` are in place.
3. Launch locally on CPU:

```bash
docker compose up
```

Open `http://127.0.0.1:8080`, or call the API directly:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS -F 'name=Blue mug' -F images=@samples/mug-a.jpg -F images=@samples/mug-b.jpg http://127.0.0.1:8080/targets
curl -fsS -F image=@samples/mug-c.jpg http://127.0.0.1:8080/identify
```

## Results

| Model | Rank-1 | mAP | Strangers accepted | Known rejected |
|---|---:|---:|---:|---:|
| Baseline, no training | pending | pending | pending | pending |
| Fine-tuned ResNet-18 | pending | pending | pending | pending |

`Rank-1` and `mAP` use the full official Market-1501 gallery (ignoring `-1`, retaining `0000`, excluding same-PID same-camera). `Strangers accepted` and `Known rejected` use the separate reduced open-set gallery (`k=3` diverse views per retained target, `250/750` hidden strangers, seed `44`). Thresholds, wrong accepted IDs, raw counts, and validation curves will be populated from `reports/final_results.json` and `reports/calibration_report.json` after the Kaggle run.

> With `[N]` enrolled targets our chosen limit `[τ]` accepted `[a/U]` strangers and rejected `[b/K]` known probes. A stricter validation limit changed these to `[values on validation]`. The repeated failure pattern was `[observed cue]`. Our first vessel-specific change would be `[action]`.

## Links

- Protocol & leakage controls: [`docs/protocol.md`](docs/protocol.md)
- Kaggle notebook, script & dataset guide: [`kaggle/KAGGLE_GUIDE.md`](kaggle/KAGGLE_GUIDE.md)
- Scaling answers (≤200 words each): [`docs/scaling_answers.md`](docs/scaling_answers.md)
- Five failure records (text only): [`docs/failure_records.md`](docs/failure_records.md)
- Walkthrough outline: [`docs/walkthrough_script.md`](docs/walkthrough_script.md)
- Sample photos provenance: [`samples/README.md`](samples/README.md)
- Release artifacts note: [`release/README.md`](release/README.md)
- Tests: `python -m pytest -q`
