# CV-3 Automated Kaggle Experiment Plan

**Branch:** `automl/kaggle-iterations` · **Kernel:** `eatradium/cv3-automl-r18` (`NvidiaTeslaT4`, private)  
**Budget:** `25.0` cumulative GPU hours (no max-iteration cap; reserve ~21 min at end for ONE final sealed evaluation run)  
**Selection criterion:** Strictly `selection_map` (tie-break: `selection_rank1`, then calibration metrics at `<=5%` stranger budget). Official Market-1501 test stays **100% sealed** (`CV3_RUN_FINAL=0`) until the final winning model is chosen.  
**Contract:** Preserve `core/preprocess.py` unchanged and single-file FP32 ONNX `[B, 3, 256, 128] -> [B, 512]` L2-normalized embedding (plus `<95 MB` so `release/best.onnx` fits cleanly on GitHub without LFS).

## Reference Points
- **Run 1 (`configs/r18.yaml`, manual baseline):** selection `mAP = 57.52%`, `R1 = 72.83%` (12 ep, 73s on T4).
- **Run 2 (`configs/r18_bot.yaml`, currently running as v1):** BoT ResNet-18 (`last_stride=1`, BNNeck, full unfreeze, `P=16xK=4x4`, RE=0.5, CJ=0.2, 60 ep warmup+cosine, cosine triplet `m=0.3 w=1.5`).

## Staged Experiment Roadmap (adapt based on each run's diagnostics)

### Stage 1 — ResNet-18 BoT Recipe Optimization
1. **Triplet geometry ablation (`exp03`):** Pre-BN **unnormalized Euclidean** soft-margin / margin-0.3 batch-hard triplet vs cosine triplet (`1 - z@z.T`), plus margin/weight tuning guided by `active_hinge_fraction`, `d+`, `d-`.
2. **Schedule & optimizer (`exp04`):** Longer cosine schedule (`100–120 ep`, warmup `10`), comparing `AdamW` vs `SGD(momentum=0.9, nesterov=True)` and head/backbone LR ratios + weight decay.
3. **Pooling (`exp05`):** Learnable **GeM pooling** (`p=3.0` init, clamped positive) replacing GAP (zero extra parameters beyond 1 scalar, ONNX-friendly).
4. **Metric / classification loss (`exp06`):** **Center loss** (`w=0.0005`), **CosFace / ArcFace**, **Circle loss**, or **Multi-Similarity loss** combined with label-smoothed CE on BNNeck features to tighten intra-class clusters for lower open-set false reject rate.
5. **Sampling & augmentation (`exp07–exp08`):** Larger PK batches (`P=24/32 x K=4`), `RandomErasing` fill mode/prob, mild `RandomGrayscale`, `ColorJitter`, `RandomAffine`/pad, and `passes_per_epoch` tuning.

### Stage 2 — Architecture & Regularization (ONNX CPU-friendly)
6. **IBN-a & EMA (`exp09`):** **ResNet-18-IBN-a** (Instance+BatchNorm in early blocks for cross-camera illumination invariance) + **EMA weights** (zero inference overhead).
7. **Multi-stripe / local-global fusion (`exp10`):** Global GeM + horizontal stripe descriptors fused cleanly back to 512-D (keeps exact ONNX I/O contract).
8. **Lighter/stronger teacher & knowledge distillation (`exp11–exp12`):** If time & budget allow, train a stronger teacher (e.g. `ResNet-50-IBN-a` / `OSNet_x1_0`) on T4 and **distill** its embedding geometry/logits into the **44.7 MB ResNet-18** student — achieving near-teacher open-set accuracy at ResNet-18 CPU speed and size. (Optionally also evaluate `OSNet_x1_0` / `ResNet-34` separately if permitted, always reporting the best pure ResNet-18 distinctly.)
9. **In-graph horizontal flip TTA ablation (`exp13`):** Optional `0.5 * (f(x) + f(flip(x)))` fused inside the ONNX graph (same preprocess hash & I/O contract; verify latency trade-off in `evaluation.bench`).
10. **Multi-seed confirmation (`exp14`):** Verify top recipe across seeds (42, 43, 44) and lock winner strictly by selection metrics.

## Final Delivery (on budget completion)
1. Run ONE final sealed evaluation (`CV3_RUN_FINAL=1`, `CV3_RUN_ERRORS=1`, `CV3_RUN_BENCH=1`, `CV3_PACKAGE_BUNDLES=1`) on the winning config.
2. Verify SHA-256 checksums against `release/frozen.json`.
3. Stage `release/best.onnx` (`git add -f release/best.onnx` per `release/README.md`, `<95 MB`), `release/frozen.json`, `release/model_manifest.json`, winning config/code, `reports/`, and `splits/` (no Market-1501 pixels, `baseline.onnx`, checkpoints, or zip bundles).
4. Push `automl/kaggle-iterations` and open a PR to `main` on `https://github.com/x3O8/now-you-see-me` with the complete Run 1 vs best comparison table.
