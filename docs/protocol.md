# CV-3 Protocol & Leakage Controls

## Scope separation from Beyond Surveillance (S8)

CV-3 (**"Seen before?"**) and the team **Beyond Surveillance (S8)** project are strictly separate deliverables:

- **CV-3 (this repository):** Solo submission answering whether two images depict the same target using a 512-D unit embedding, exact NumPy search, and a validation-calibrated open-set distance threshold (`new` vs `match`).
- **S8 (separate repository):** Aggregate crowd density, zone allocation, spatiotemporal forecasting, and conservation-checked scenario simulation — no named targets, no person embeddings, no identity gallery, and no code crossover.

## Data & leakage protocol (Market-1501)

1. Source: Official Market-1501 archive (`Market-1501-v15.09.15.zip`, Google Drive ID `0B8-rUzbwVRk0c054eEozWG9COHM`) or attached Kaggle dataset `pengcw1/market-1501`. Research-only; no Market-1501 pixels, screenshots, or contact sheets are committed to Git. No DukeMTMC.
2. Parsing: Only JPEG basenames matching `^(-?[0-9]+)_c([1-6])s([0-9]+)_([0-9]+)_([0-9]+)\.jpe?g$` are read. `gt_bbox` and multi-query extras are ignored.
3. Disjoint training partitions (`np.random.default_rng(42)` over sorted positive PIDs): `551` fit, `80` selection, `120` calibration (`200` validation union).
4. Selection checkpointing: One query per available `(pid, cam)` using the first sorted filename; sparse PIDs drop later cameras if needed to retain a cross-camera positive. Selection mAP selects the best epoch (earlier epoch wins ties).
5. Official test sealed until `release/frozen.json` exists with verified SHA-256 digests (`3,368` queries, `750` positive test PIDs, zero overlap with training PIDs).

## Preprocessing & metric contract

- Single canonical spec (`core/preprocess.py`): EXIF transpose → RGB → Pillow bilinear resize `256x128` (`HxW`) → float32 CHW `/255` → ImageNet mean `(0.485, 0.456, 0.406)` & std `(0.229, 0.224, 0.225)`.
- Embeddings: 512-D L2-normalized (`eps=1e-12`), zero/nonfinite rejected.
- Cosine distance: `d = clamp(1 - z · g, 0, 2)`. Similarity score: `1 - d` (never a probability).
- Decision: `match` iff `d <= τ` at full float precision; otherwise `new`.

## Two distinct evaluations

1. **Standard image-level retrieval (`evaluation/market.py`):** Full `bounding_box_test` gallery, ignore PID `-1`, keep `0000` distractors, exclude same-PID & same-camera only, 64-query blocks, tie-break by filename, non-interpolated `AP = mean(j / r_j)`.
2. **Open-set identification (`evaluation/openset.py`, `evaluation/calibrate.py`):**
   - Calibration (120 IDs, seed `43`): hide `1/3` (40 IDs) as strangers; enrol up to `k=3` views (sensitivity `k=1,5` with `τ` fixed) from non-probe pool excluding probe camera.
   - Policy: among unique nearest distances + reject-all sentinel, pick `τ` with empirical stranger acceptance `≤ 5%` maximizing correct known identification (tie → smaller `τ`). Also log `1%` and `10%` budgets.
   - Official open test (seed `44`): hide `250/750` IDs; primary `k=3`, sensitivity `k=1,5`, and matched-size gallery matching calibration counts per camera.
   - Uncertainty: 1,000-rep identity-level bootstrap (separate by known/unknown status) for 95% percentile CIs.

## First vessel-domain experiment

Do not transfer Market-1501 accuracy claims to vessels. Collect permitted, independently verified vessel views covering distinct cameras, headings, illumination, and paint states; split by vessel and voyage; crop hulls preserving aspect ratio; compare a fresh in-domain baseline vs fine-tuning; recalibrate at real gallery sizes; evaluate day/night and repaint failures separately.
