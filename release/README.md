# Release Bundle Directory

This directory holds the **trained, exported, calibrated, and frozen** CPU inference bundle.

> **Important (No untrained stand-ins):** No pretrained-only or randomly initialized weights are
> bundled in Git. Until the trained bundle from Kaggle (or local training) is placed here,
> `GET /health` returns HTTP `503` with an actionable error message rather than serving fake matches.

Expected files after copying from Kaggle's `cv3_output_bundle.zip`:

- `baseline.onnx` — frozen ImageNet ResNet-18 (FP32, self-contained single graph)
- `best.onnx` — fine-tuned ResNet-18 (FP32, self-contained single graph, classifier head removed)
- `model_manifest.json` — SHA-256 digests, preprocessing hash, and parity gate status
- `frozen.json` — frozen calibration thresholds (`distance_limit`), active model pointer, split digest, and SHA-256 hashes verified at startup by `service/encoder.py`

Market-1501 is research-only: verify distribution rights before hosting `best.onnx` publicly.
If weights are hosted in a versioned public release, fetch them anonymously and check SHA-256
with:

```bash
python release/fetch_weights.py --url <PUBLIC_URL> --sha256 <EXPECTED_SHA256> --out release/best.onnx
```
