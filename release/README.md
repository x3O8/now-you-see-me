# Publishing the CPU model

A release needs the real calibrated `frozen.json` and the matching fine-tuned `best.onnx`. The Docker build checks the graph digest and stops if it cannot prepare the trained model. No fallback encoder is used.

After export and calibration, review distribution rights. If permitted, either explicitly stage `release/best.onnx` with `git add -f release/best.onnx` alongside the manifest or publish the unchanged graph at a stable anonymous HTTPS address and add that URL as `models.best.download_url` in `release/frozen.json`. Keep the exported digest unchanged. Never put credentials into a URL. Test the build from a clean clone without private files.

Retain `baseline.onnx` locally for the paired evaluation. The CPU service only needs the active graph. Rebuild with `docker compose up --build` after a release change. The stored embeddings are model-specific. Preserve any existing database before migration.
