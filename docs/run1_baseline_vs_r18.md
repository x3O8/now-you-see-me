# Run 1 Results & Diagnosis (`configs/r18.yaml`)

- **Model bundle:** `cv3-r18-baseline-b0c2a5bb87cb` vs `cv3-r18-best-33bb0b307ddf` (currently extracted in `release/`, SHA-256 verified)
- **Hardware:** Kaggle `Tesla T4` (`torch 2.11.0+cu130`, `AMP=true`) · Peak VRAM `508 MB` · Total training time **`~73 s`** (`~6.0 s/epoch × 12`)
- **Splits digest:** `52540dbb12d57d2826733d4ea94c2d1c8fd9609cfb6edde41e895f89a2398a3e` (`551` fit / `9,464` imgs, `80` selection / `1,408` imgs, `120` calibration / `2,064` imgs, `0` duplicate leakage, `0` train/test PID overlap)
- **Export parity (32 selection images):** max feature error `3.05e-7` (baseline) / `2.98e-7` (best), `1.0` top-5 agreement.

## Standard Full-Gallery Retrieval (`3,368` queries, `15,913` non-junk gallery images)

| Model | Rank-1 | Rank-5 | Rank-10 | mAP |
|---|---:|---:|---:|---:|
| `baseline` (IMAGENET1K_V1, frozen) | 11.05% (`372/3368`) | 22.54% | 28.33% | 3.35% |
| `best` (Run 1, epoch 12) | **51.19%** (`1724/3368`) | **72.89%** | **80.14%** | **27.97%** |

## Open-Set Identification (frozen calibration `τ`, `≤5%` stranger budget on 120 IDs)

| Setting | Model | `τ` | Strangers accepted | Known rejected | Known misid | Correct ID | False links |
|---|---|---:|---:|---:|---:|---:|---:|
| Calibration (`k=3`, 78–80 targets/cam) | `baseline` | `0.11852` | 4/148 (2.70%) | 285/309 (92.23%) | 20/309 (6.47%) | 4/309 (1.29%) | 24 |
| Calibration (`k=3`, 78–80 targets/cam) | `best` | `0.15146` | 7/148 (4.73%) | 249/309 (80.58%) | 4/309 (1.29%) | 56/309 (18.12%) | 11 |
| Official test, **matched size** (78–80 targets/cam) | `baseline` | `0.11852` | 43/1131 (**3.80%**) | 339/358 (94.69%) | 11/358 (3.07%) | 8/358 (2.23%) | 54 |
| Official test, **matched size** (78–80 targets/cam) | `best` | `0.15146` | 27/1131 (**2.39%**) | 300/358 (83.80%) | 3/358 (0.84%) | 55/358 (15.36%) | 30 |
| Official test, **full 500 targets/cam** (`k=3`) | `baseline` | `0.11852` | 139/1131 (**12.29%**) | 1989/2237 (88.91%) | 206/2237 (9.21%) | 42/2237 (1.88%) | 345 |
| Official test, **full 500 targets/cam** (`k=3`) | `best` | `0.15146` | 105/1131 (**9.28%**) | 1713/2237 (76.58%) | 170/2237 (7.60%) | 354/2237 (15.82%) | 275 |

**Key finding:** Matched-size official test (`2.39%`, 95% CI `1.32%–3.63%`) stayed **inside** the 5% calibration budget; expanding the gallery ~6.25× from ~80 to 500 targets pushed stranger acceptance to `9.28%` (95% CI `6.69%–12.21%`). Increasing enrolled views `k=1 → 3 → 5` (at fixed `τ=0.15146`) shifted `best` strangers accepted `5.48% → 9.28% → 11.32%` and known rejected `86.23% → 76.58% → 72.46%`.

## Calibration Trade-off (`best`, `k=3`, 120 calibration IDs)

- `1%` budget (`τ=0.13820`): strangers `1/148 (0.68%)`, known rejected `274/309 (88.67%)`, misid `1/309 (0.32%)`, correct `34/309 (11.00%)`
- `5%` budget (`τ=0.15146`, **frozen**): strangers `7/148 (4.73%)`, known rejected `249/309 (80.58%)`, misid `4/309 (1.29%)`, correct `56/309 (18.12%)`
- `10%` budget (`τ=0.17013`): strangers `14/148 (9.46%)`, known rejected `200/309 (64.72%)`, misid `14/309 (4.53%)`, correct `95/309 (30.74%)`

## Why Run 1 Underperformed & What Run 2 (`configs/r18_bot.yaml`) Fixes

1. **Severely undertrained:** Only `67` updates/ep × `12` epochs = `804` gradient steps (`22.6%` of `9,464` fit images sampled per epoch). At epoch 12, `selection_mAP` (`0.57523`) was **still climbing monotonically**, `ce_loss = 1.726`, `active_hinge = 0.885`, and `d+ = 0.319` vs `d- = 0.399`.
2. **Momentum reset at epoch 3:** Unfreezing `layer3` rebuilt `AdamW`, causing CE loss to spike `6.68 → 8.00`. `conv1`–`layer2` remained frozen throughout.
3. **Classic ResNet-18 BoT upgrades in `configs/r18_bot.yaml`:** Full backbone unfrozen from epoch 1, `last_stride=1` (`8×4 → 16×8`), BNNeck + label smoothing `0.1`, `P=16 × K=4` with `passes_per_epoch=4` (~`136` batches/ep ≈ full coverage), `ColorJitter=0.2`, `RandomErasing=0.5`, 5-epoch warmup → cosine decay over 60 epochs (patience `10`), `triplet_margin=0.3`, `triplet_weight=1.5`.

## Kaggle 4-vCPU ONNX Thread Sweep (`best.onnx`, 44.7 MB, 1,500 gallery images)

| Threads | Decode p50 | Embed p50 | Search p50 | Total p50 / p95 | Throughput |
|---:|---:|---:|---:|---:|---:|
| **1** | 2.64 ms | 33.71 ms | 8.94 ms | **45.37 / 50.58 ms** | **21.74 img/s** |
| 2 | 2.71 ms | 32.52 ms | 11.04 ms | 46.79 / 70.40 ms | 21.33 img/s |
| 4 | 5.47 ms | 47.03 ms | 18.62 ms | 70.09 / 89.29 ms | 14.33 img/s |
