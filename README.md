# Seen before?

Enrol named targets (1–5 photos each) and search a new photo locally on CPU using a ResNet-18 metric encoder behind Nginx + FastAPI + ONNX Runtime + SQLite WAL. Unknown objects are declined as `new` using a validation-calibrated cosine distance limit, while still displaying up to five closest alternatives.

**Scope:** Solo CV-3 research submission (Market-1501 pedestrian cross-camera benchmark; kept strictly separate from team S8 crowd analysis). A pedestrian model resized to `256x128` (`HxW`) may fail or distort wide objects; vessel/other domains require separate in-domain data, aspect-preserving crops, and fresh calibration.

**Environment:** Development laptop: `i7-11800H / 16 GB RAM / Windows` (Docker target acceptance pending) · Training GPU: `Kaggle Tesla T4 (torch 2.11.0+cu130)` · Active local bundle: Run 1 `cv3-r18-best-33bb0b307ddf` (`release/best.onnx`, 44.7 MB FP32, gitignored)

## Run on CPU

Place the verified `release/*.onnx` graphs in `release/` (currently extracted locally from Run 1; for a fresh clone, follow [release instructions](release/README.md)), then launch:

```bash
docker compose up
```

Open [the local page](http://127.0.0.1:8080) or try the API from the repository root.

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS -F 'name=Coffee' -F images=@samples/coffee.png http://127.0.0.1:8080/targets
curl -fsS -F image=@samples/horse.png http://127.0.0.1:8080/identify
```

Exact search keeps every view and ranks each target by its closest view. This preserves unusual angles but increases the chance of an accidental match as the gallery grows. Cosine similarity is not a probability. A withheld sample may still match.

## Results (Run 1 — `configs/r18.yaml`, 12 epochs, 73s on Tesla T4)

| Model | Rank-1 | mAP | Strangers accepted | Known rejected |
|---|---:|---:|---:|---:|
| Baseline, no training (`cv3-r18-baseline-b0c2a5bb87cb`) | 11.05% | 3.35% | 12.29% (`139/1131`) | 88.91% (`1989/2237`) |
| Fine-tuned ResNet-18 (`cv3-r18-best-33bb0b307ddf`) | **51.19%** | **27.97%** | **9.28%** (`105/1131`) | **76.58%** (`1713/2237`) |

`Rank-1` and `mAP` use the full official Market-1501 gallery (`3,368` queries, `15,913` gallery images after removing `-1`, retaining `0000`, excluding same-PID same-camera). `Strangers accepted` and `Known rejected` use the separate reduced open-set gallery (`k=3` views per retained target, `250/750` hidden strangers, seed `44`; wrong accepted IDs: `206/2237` baseline, `170/2237` best; correct IDs: `42/2237` baseline, `354/2237` best).

> With `500` enrolled targets per camera our frozen limit `τ = 0.15146` (calibrated at `≤5%` stranger budget on `78–80` targets/cam) accepted `105/1131` (9.28%) strangers and rejected `1713/2237` (76.58%) known probes; on the matched-size test (`78–80` targets/cam) it accepted `27/1131` (2.39%). On calibration, tightening to the `1%` budget (`τ = 0.13820`) changed validation rates from `7/148` (4.73%) strangers / `249/309` (80.58%) known rejected to `1/148` (0.68%) / `274/309` (88.67%). Manual inspection of the five local mismatch panels in `private/review/` is pending. Our first vessel-specific change would be separate vessel/voyage-split data, aspect-preserving hull crops, and fresh calibration.

Full Run 1 diagnosis and the upgraded Run 2 recipe (`configs/r18_bot.yaml` — `last_stride=1`, BNNeck, full unfreeze, `P=16×K=4 × 4` passes, Random Erasing, ColorJitter, 60 epochs with warmup) are in [`docs/run1_baseline_vs_r18.md`](docs/run1_baseline_vs_r18.md).

Codex assisted with training and evaluation checks, service fixes, packaging, documentation and tests. The walkthrough should explain the changes and how they were verified.

## Links

- Protocol & leakage controls: [`docs/protocol.md`](docs/protocol.md)
- Run 1 results & Run 2 BoT diagnosis: [`docs/run1_baseline_vs_r18.md`](docs/run1_baseline_vs_r18.md)
- Kaggle notebook, script & dataset guide: [`kaggle/KAGGLE_GUIDE.md`](kaggle/KAGGLE_GUIDE.md)
- Scaling answers (≤200 words each): [`docs/scaling_answers.md`](docs/scaling_answers.md)
- Five failure records (text only): [`docs/failure_records.md`](docs/failure_records.md)
- Walkthrough outline: [`docs/walkthrough_script.md`](docs/walkthrough_script.md)
- Sample photos provenance: [`samples/README.md`](samples/README.md)
- Release artifacts note: [`release/README.md`](release/README.md)
- Tests with Python 3.11 or 3.12 in an isolated environment: `python -m pip install -r requirements-dev.in -r requirements-train.in`, then `python -m pytest -q`
