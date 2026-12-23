# Seven-Minute Walkthrough Outline

| Clock | Show | Explain |
|---|---|---|
| 0:00–0:50 | Fresh clone, `docker compose up`, `/health`, UI | Included vs downloaded artifacts, named volume persistence, disclose any build cut. |
| 0:50–2:00 | Enrol, identify held-out view, show 5 cards, stranger (`new`), corrupt upload, restart | Meaning of `new`, score direction (`1 - d`), error recovery & persistence. |
| 2:00–3:10 | Network panel → `gateway/default.conf` → `service/main.py` → `core/preprocess.py` → ONNX → `service/index.py` → `service/store.py` | Trace one `X-Request-ID`, exact `d <= tau` check, atomic SQLite transaction. |
| 3:10–4:40 | `splits/`, `PKBatchSampler`, triplet loss, two result rows | Why self-pairs are invalid, why same-PID same-camera junk is removed, how official test stayed sealed. |
| 4:40–5:30 | Calibration curve & frozen operating point | Cost of tightening `tau`, AI assistance disclosure (what was accepted/rejected/verified). |
| 5:30–6:40 | Five local captioned mismatch panels (~14s each) | Recurring cue, uncertainty, one actionable next validation experiment. |
| 6:40–7:00 | Limitations & vessel transfer | Why pedestrian 256×128 needs fresh domain data, hull crops, and recalibration. |

## Live-edit review rehearsal

- Add a field to `GET /health` in `service/schemas.py` and `service/main.py`.
- Change an input cap consistently in `service/config.py`, `gateway/default.conf`, and `web/app.js`.
- Add a focused unit test in `tests/`.
- Change `CV3_TOP_K` while keeping default `5`.
- Explain why changing encoder or distance invalidates earlier calibration.
