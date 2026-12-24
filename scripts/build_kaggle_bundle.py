"""Generate self-contained Kaggle script and notebook from the repo's exact source modules.

This guarantees zero drift between locally tested core/training/evaluation modules
and what runs on Kaggle GPU notebooks.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EMBED_FILES = [
    "configs/r18.yaml",
    "configs/r18_bot.yaml",
    "core/__init__.py",
    "core/preprocess.py",
    "core/similarity.py",
    "core/decision.py",
    "training/__init__.py",
    "training/dataset.py",
    "training/fetch.py",
    "training/split.py",
    "training/model.py",
    "training/train.py",
    "training/export.py",
    "evaluation/__init__.py",
    "evaluation/market.py",
    "evaluation/openset.py",
    "evaluation/calibrate.py",
    "evaluation/final.py",
    "evaluation/errors.py",
    "evaluation/bench.py",
]


def _collect_sources() -> dict[str, str]:
    bundle: dict[str, str] = {}
    rels = list(EMBED_FILES)
    for cfg_path in sorted((ROOT / "configs").glob("*.yaml")):
        rel = cfg_path.relative_to(ROOT).as_posix()
        if rel not in rels:
            rels.append(rel)
    for rel in rels:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing source file to embed: {path}")
        bundle[rel] = path.read_text(encoding="utf-8")
    return bundle


def _build_script_source(sources: dict[str, str]) -> str:
    payload_json = json.dumps(sources, ensure_ascii=False)
    # Use raw triple-quoted string carefully by escaping any triple quotes via json encoding.
    return f'''"""CV-3 ('Seen before?') — Self-contained end-to-end Kaggle GPU pipeline.

Generated automatically from core/, training/, evaluation/, and configs/r18.yaml.
Run directly in a Kaggle Notebook (GPU T4/P100, Internet ON) or Kaggle Script.

Dataset resolution order (zero manual code editing required):
  1. MARKET_DATA_DIR env var (explicit directory path)
  2. LOCAL_ZIP_PATH for the official archive
  3. Direct Google Drive download via gdown
     (defaults to official Market-1501-v15.09.15.zip: 0B8-rUzbwVRk0c054eEozWG9COHM)

Outputs written to /kaggle/working/:
  - cv3_output_bundle.zip           (SAFE FOR GIT: release/, splits/, reports/ — NO Market pixels)
  - cv3_private_review_LOCAL_ONLY.zip (DO NOT COMMIT: 5 local error panels for walkthrough video)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK_DIR = Path(os.getenv("CV3_WORK_DIR", "/kaggle/working"))
REPO_DIR = WORK_DIR / "cv3_repo"
PRIVATE_DIR = Path(os.getenv("CV3_PRIVATE_DIR", "/tmp/cv3_private"))
CHECKPOINTS_DIR = Path(os.getenv("CV3_CHECKPOINTS_DIR", "/tmp/cv3_checkpoints/run"))
RELEASE_DIR = REPO_DIR / "release"
SPLITS_DIR = REPO_DIR / "splits"
REPORTS_DIR = REPO_DIR / "reports"
CACHE_DIR = PRIVATE_DIR / "cache"
REVIEW_DIR = PRIVATE_DIR / "review"

TRAIN_CONFIG = os.getenv("CV3_CONFIG", "configs/r18_bot.yaml")
EPOCHS_OVERRIDE = os.getenv("CV3_EPOCHS")
SAMPLER_P_OVERRIDE = os.getenv("CV3_P")
SAMPLER_K_OVERRIDE = os.getenv("CV3_K")
SEED = int(os.getenv("CV3_SEED", "42"))
OPEN_SEED = int(os.getenv("CV3_OPEN_SEED", "44"))
CALIBRATION_SEED = int(os.getenv("CV3_CAL_SEED", "43"))
RUN_OVERFIT_CHECK = os.getenv("CV3_OVERFIT_CHECK", "1") == "1"
RUN_EXPORT = os.getenv("CV3_RUN_EXPORT", "1") == "1"
RUN_CALIBRATE = os.getenv("CV3_RUN_CALIBRATE", "1") == "1"
RUN_FINAL = os.getenv("CV3_RUN_FINAL", "1") == "1"
RUN_ERRORS = os.getenv("CV3_RUN_ERRORS", "1") == "1"
RUN_BENCH = os.getenv("CV3_RUN_BENCH", "1") == "1"
PACKAGE_BUNDLES = os.getenv("CV3_PACKAGE_BUNDLES", "1") == "1"
BENCH_ITERS = int(os.getenv("CV3_BENCH_ITERS", "200"))

OFFICIAL_GDRIVE_ID = "0B8-rUzbwVRk0c054eEozWG9COHM"
REPO_SOURCES = json.loads({payload_json!r})


def sh(cmd: list[str], *, cwd: Path | None = None) -> None:
    print("\\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd or REPO_DIR), check=True)


def install_missing_deps() -> None:
    """Install only lightweight missing packages without touching Kaggle's GPU PyTorch."""
    import importlib.util

    needed = []
    for mod, pkg in [("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("gdown", "gdown"), ("yaml", "pyyaml")]:
        if importlib.util.find_spec(mod) is None:
            needed.append(pkg)
    if needed:
        print(f"Installing missing packages: {{needed}}", flush=True)
        sh([sys.executable, "-m", "pip", "install", "-q", *needed], cwd=WORK_DIR)
    else:
        print("All required packages already installed.", flush=True)


def materialize_repo() -> None:
    for rel, content in REPO_SOURCES.items():
        dest = REPO_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Materialized {{len(REPO_SOURCES)}} exact repo files into {{REPO_DIR}}")


def resolve_or_fetch_market() -> Path:
    env_dir = os.getenv("MARKET_DATA_DIR")
    if env_dir:
        print(f"Using MARKET_DATA_DIR={{env_dir}}")
        sh([
            sys.executable, "-m", "training.fetch",
            "--kaggle-dir", env_dir,
            "--provenance-out", str(REPORTS_DIR / "data_provenance.json"),
        ])
        return Path(env_dir)

    target = PRIVATE_DIR / "market"
    local_zip = os.getenv("LOCAL_ZIP_PATH")
    if local_zip:
        print(f"Extracting LOCAL_ZIP_PATH={{local_zip}} -> {{target}}")
        sh([
            sys.executable, "-m", "training.fetch",
            "--root", str(target),
            "--local-zip", local_zip,
            "--provenance-out", str(REPORTS_DIR / "data_provenance.json"),
        ])
        return target

    gdrive_id = os.getenv("GDRIVE_FILE_ID", OFFICIAL_GDRIVE_ID)
    print(
        f"Downloading via gdown "
        f"(Google Drive ID: {{gdrive_id}})..."
    )
    sh([
        sys.executable, "-m", "training.fetch",
        "--root", str(target),
        "--gdrive-id", gdrive_id,
        "--provenance-out", str(REPORTS_DIR / "data_provenance.json"),
    ])
    return target


def package_outputs() -> tuple[Path, Path]:
    safe_zip = WORK_DIR / "cv3_output_bundle.zip"
    if safe_zip.exists():
        safe_zip.unlink()
    with zipfile.ZipFile(safe_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for folder_name, folder in [("release", RELEASE_DIR), ("splits", SPLITS_DIR), ("reports", REPORTS_DIR)]:
            if not folder.exists():
                continue
            for path in sorted(folder.rglob("*")):
                if path.is_file() and not path.is_symlink() and (path.suffix in (".json", ".txt", ".md", ".csv", ".onnx") or path.name in ("training_curve.png", "calibration_curves.png")):
                    zf.write(path, arcname=f"{{folder_name}}/{{path.relative_to(folder).as_posix()}}")

    priv_zip = WORK_DIR / "cv3_private_review_LOCAL_ONLY.zip"
    if priv_zip.exists():
        priv_zip.unlink()
    if REVIEW_DIR.exists():
        with zipfile.ZipFile(priv_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(REVIEW_DIR.rglob("*")):
                if path.is_file() and not path.is_symlink():
                    zf.write(path, arcname=path.relative_to(REVIEW_DIR).as_posix())
    return safe_zip, priv_zip


def copy_lightweight_reports() -> Path:
    out_dir = WORK_DIR / "automl_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "training_log.json",
        "training_curve.csv",
        "training_curve.png",
        "calibration_report.json",
        "calibration_curve_baseline.csv",
        "calibration_curve_best.csv",
        "calibration_curves.png",
        "export_parity.json",
        "baseline_selection_retrieval.json",
        "benchmark_kaggle_cpu.json",
        "data_provenance.json",
        "final_results.json",
    ):
        src = REPORTS_DIR / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)

    summary: dict[str, object] = {{
        "config": TRAIN_CONFIG,
        "seed": SEED,
        "run_final": RUN_FINAL,
    }}
    tlog_path = REPORTS_DIR / "training_log.json"
    if tlog_path.is_file():
        tlog = json.loads(tlog_path.read_text(encoding="utf-8"))
        hist = tlog.get("history") or []
        best_ep = tlog.get("best_epoch")
        best_row = next((r for r in hist if r.get("epoch") == best_ep), None)
        summary["training"] = {{
            "best_epoch": best_ep,
            "best_selection_map": tlog.get("best_selection_map"),
            "best_selection_rank1": best_row.get("selection_rank1") if best_row else None,
            "epochs_completed": len(hist),
            "total_epoch_seconds": round(sum(float(r.get("epoch_seconds", 0.0)) for r in hist), 2),
            "gpu_name": tlog.get("gpu_name"),
            "torch_version": tlog.get("torch_version"),
            "peak_vram_mb": max((float(r.get("peak_vram_mb", 0.0)) for r in hist), default=0.0),
        }}
    cal_path = REPORTS_DIR / "calibration_report.json"
    if cal_path.is_file():
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        best_cal = (cal.get("models") or {{}}).get("best") or {{}}
        summary["calibration_best"] = {{
            "chosen_threshold": best_cal.get("chosen_threshold"),
            "budget_fallback_reject_all": best_cal.get("budget_fallback_reject_all"),
            "budget_1pct": best_cal.get("budget_1pct"),
            "budget_5pct": best_cal.get("budget_5pct"),
            "budget_10pct": best_cal.get("budget_10pct"),
            "sensitivity_k1": ((best_cal.get("sensitivity_fixed_tau") or {{}}).get("k1") or {{}}).get("outcomes"),
            "sensitivity_k5": ((best_cal.get("sensitivity_fixed_tau") or {{}}).get("k5") or {{}}).get("outcomes"),
        }}
    parity_path = REPORTS_DIR / "export_parity.json"
    if parity_path.is_file():
        summary["export_parity"] = json.loads(parity_path.read_text(encoding="utf-8"))

    summary_path = WORK_DIR / "automl_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
    return summary_path


def print_summary() -> None:
    tlog_path = REPORTS_DIR / "training_log.json"
    if tlog_path.is_file():
        tlog = json.loads(tlog_path.read_text(encoding="utf-8"))
        hist = tlog.get("history") or []
        best_ep = tlog.get("best_epoch")
        best_row = next((r for r in hist if r.get("epoch") == best_ep), None)
        best_r1 = f"{{best_row['selection_rank1']*100:.2f}}%" if best_row else "n/a"
        print(
            f"\\n=== CV-3 SELECTION SUMMARY ({{TRAIN_CONFIG}}) ===\\n"
            f"best_epoch={{best_ep}}/{{len(hist)}} | sel_mAP={{tlog.get('best_selection_map', 0)*100:.2f}}% | "
            f"sel_R1={{best_r1}} | train_sec={{sum(float(r.get('epoch_seconds', 0.0)) for r in hist):.1f}}s"
        )
    summary_path = WORK_DIR / "automl_summary.json"
    if summary_path.is_file():
        print("=== AUTOML_SUMMARY_JSON_START ===")
        print(summary_path.read_text(encoding="utf-8").strip())
        print("=== AUTOML_SUMMARY_JSON_END ===")
    final_path = REPORTS_DIR / "final_results.json"
    if RUN_FINAL and final_path.is_file():
        print("=== FINAL_RESULTS_JSON_START ===")
        print(final_path.read_text(encoding="utf-8").strip())
        print("=== FINAL_RESULTS_JSON_END ===")
        data = json.loads(final_path.read_text(encoding="utf-8"))
        print("\\n=== CV-3 FINAL RESULTS SUMMARY ===")
        for name, m in data["models"].items():
            std = m["standard_full_gallery_retrieval"]
            op = m["open_set_primary_k3"]
            print(
                f"{{name:10s}} | Rank-1={{std['rank1']*100:6.2f}}% | mAP={{std['mAP']*100:6.2f}}% | "
                f"tau={{m['distance_limit']:.5f}} | "
                f"strangers={{op['strangers_accepted_count']}}/{{op['strangers_total']}} "
                f"({{op['strangers_accepted_rate']*100:.2f}}%) | "
                f"known_rej={{op['known_rejected_count']}}/{{op['known_total']}} "
                f"({{op['known_rejected_rate']*100:.2f}}%) | "
                f"misid={{op['known_misidentified_count']}}/{{op['known_total']}}"
            )
    if RUN_FINAL:
        for label, fpath in (
            ("BENCHMARK_JSON", REPORTS_DIR / "benchmark_kaggle_cpu.json"),
            ("FROZEN_MANIFEST_JSON", RELEASE_DIR / "frozen.json"),
            ("MODEL_MANIFEST_JSON", RELEASE_DIR / "model_manifest.json"),
        ):
            if fpath.is_file():
                print(f"=== {{label}}_START ===")
                print(fpath.read_text(encoding="utf-8").strip())
                print(f"=== {{label}}_END ===")


def main() -> int:
    install_missing_deps()
    materialize_repo()
    market_dir = resolve_or_fetch_market()

    # Check CUDA availability
    import torch
    print(f"PyTorch {{torch.__version__}} | CUDA available: {{torch.cuda.is_available()}}")
    if torch.cuda.is_available():
        print(f"GPU: {{torch.cuda.get_device_name(0)}}")

    # 1. Deterministic split (551 fit / 80 selection / 120 calibration)
    sh([sys.executable, "-m", "training.split", "--root", str(market_dir), "--seed", str(SEED), "--out", str(SPLITS_DIR)])

    # 2. Frozen baseline selection eval
    sh([
        sys.executable, "-m", "evaluation.market",
        "--partition", "selection",
        "--model", "baseline",
        "--root", str(market_dir),
        "--splits", str(SPLITS_DIR),
        "--reports-dir", str(REPORTS_DIR),
        "--cache-dir", str(CACHE_DIR),
    ])

    # 3. Tiny-subset overfit sanity check (weights discarded afterward)
    if RUN_OVERFIT_CHECK:
        sh([
            sys.executable, "-m", "training.train",
            "--config", TRAIN_CONFIG,
            "--root", str(market_dir),
            "--splits", str(SPLITS_DIR),
            "--out-dir", str(CHECKPOINTS_DIR),
            "--reports-dir", str(REPORTS_DIR),
            "--seed", str(SEED),
            "--overfit-subset",
        ])

    # 4. Full training (resumes automatically if last.pt exists)
    train_cmd = [
        sys.executable, "-m", "training.train",
        "--config", TRAIN_CONFIG,
        "--root", str(market_dir),
        "--splits", str(SPLITS_DIR),
        "--out-dir", str(CHECKPOINTS_DIR),
        "--reports-dir", str(REPORTS_DIR),
        "--seed", str(SEED),
    ]
    if EPOCHS_OVERRIDE:
        train_cmd.extend(["--epochs", str(int(EPOCHS_OVERRIDE))])
    if SAMPLER_P_OVERRIDE:
        train_cmd.extend(["--p", str(int(SAMPLER_P_OVERRIDE))])
    if SAMPLER_K_OVERRIDE:
        train_cmd.extend(["--k", str(int(SAMPLER_K_OVERRIDE))])
    last_ckpt = CHECKPOINTS_DIR / "last.pt"
    if last_ckpt.is_file():
        train_cmd.extend(["--resume", str(last_ckpt)])
    sh(train_cmd)

    # 5. Export both encoders to self-contained FP32 ONNX + 32-image parity gate
    if RUN_EXPORT:
        sh([
            sys.executable, "-m", "training.export",
            "--models", "baseline", "best",
            "--best-ckpt", str(CHECKPOINTS_DIR / "best.pt"),
            "--root", str(market_dir),
            "--splits", str(SPLITS_DIR),
            "--out", str(RELEASE_DIR),
            "--reports-dir", str(REPORTS_DIR),
        ])

    # 6. Independent calibration on 120 reserved IDs -> release/frozen.json
    if RUN_CALIBRATE and RUN_EXPORT:
        sh([
            sys.executable, "-m", "evaluation.calibrate",
            "--partition", "calibration",
            "--models", "baseline", "best",
            "--release-dir", str(RELEASE_DIR),
            "--root", str(market_dir),
            "--splits", str(SPLITS_DIR),
            "--reports-dir", str(REPORTS_DIR),
            "--cache-dir", str(CACHE_DIR),
            "--seed", str(CALIBRATION_SEED),
        ])

    # 7. Sealed official final evaluation (requires explicit CV3_RUN_FINAL=1 and frozen.json)
    if RUN_FINAL and RUN_CALIBRATE and RUN_EXPORT:
        sh([
            sys.executable, "-m", "evaluation.final",
            "--manifest", str(RELEASE_DIR / "frozen.json"),
            "--root", str(market_dir),
            "--splits", str(SPLITS_DIR),
            "--reports-dir", str(REPORTS_DIR),
            "--cache-dir", str(CACHE_DIR),
            "--open-seed", str(OPEN_SEED),
        ])

    # 8. 5 genuine mismatches (local panels in private/review, text records in reports/)
    if RUN_ERRORS and RUN_FINAL and RUN_CALIBRATE and RUN_EXPORT:
        sh([
            sys.executable, "-m", "evaluation.errors",
            "--manifest", str(RELEASE_DIR / "frozen.json"),
            "--root", str(market_dir),
            "--splits", str(SPLITS_DIR),
            "--out", str(REVIEW_DIR),
            "--reports-dir", str(REPORTS_DIR),
            "--cache-dir", str(CACHE_DIR),
        ])

    # 9. CPU ONNX thread sweep (1, 2, 4 threads)
    if RUN_BENCH and RUN_EXPORT:
        sh([
            sys.executable, "-m", "evaluation.bench",
            "--onnx", str(RELEASE_DIR / "best.onnx"),
            "--warmup", "20",
            "--iters", str(BENCH_ITERS),
            "--out", str(REPORTS_DIR / "benchmark_kaggle_cpu.json"),
        ])

    summary_path = copy_lightweight_reports()
    print_summary()
    print(f"AutoML summary: {{summary_path}}")
    if PACKAGE_BUNDLES:
        safe_zip, priv_zip = package_outputs()
        print(f"\\nDownloadable SAFE bundle (copy into repo): {{safe_zip}} ({{safe_zip.stat().st_size / 1e6:.1f}} MB)")
        if priv_zip.exists():
            print(f"Downloadable PRIVATE panels (DO NOT COMMIT): {{priv_zip}} ({{priv_zip.stat().st_size / 1e6:.1f}} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in textwrap.dedent(text).strip().splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in textwrap.dedent(code).strip().splitlines()],
    }


def _build_notebook(sources: dict[str, str]) -> dict:
    payload_json = json.dumps(sources, ensure_ascii=False)
    cells = [
        _md_cell("""
            # Seen before? (CV-3) — Kaggle End-to-End Training, Export & Evaluation

            This notebook runs the **exact** repository code (`core/`, `training/`, `evaluation/`, `configs/r18.yaml`) on Kaggle GPU.

            ### Before you click **Run All**:
            1. **Accelerator:** Settings → Accelerator → **GPU T4 x2** (or **GPU P100**).
            2. **Internet:** Settings → Internet → **ON** (needed for ImageNet ResNet-18 weights and `onnx`/`onnxruntime` install).
            3. Leave dataset settings unchanged for the official Google Drive download. For quota issues, mount a private copy of the official archive and set LOCAL_ZIP_PATH.
        """),
        _code_cell("""
            import importlib.util, subprocess, sys, torch
            print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
            if torch.cuda.is_available():
                print("GPU:", torch.cuda.get_device_name(0))
            missing = [pkg for mod, pkg in [("onnx","onnx"),("onnxruntime","onnxruntime"),("gdown","gdown"),("yaml","pyyaml")] if importlib.util.find_spec(mod) is None]
            if missing:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
            print("Dependencies ready.")
        """),
        _md_cell("## 1 · Materialize Exact Repository Code"),
        _code_cell(f"""
            import json
            from pathlib import Path

            WORK_DIR = Path("/kaggle/working")
            REPO_DIR = WORK_DIR / "cv3_repo"
            PRIVATE_DIR = WORK_DIR / "private"
            CHECKPOINTS_DIR = WORK_DIR / "checkpoints" / "r18_bot"
            RELEASE_DIR = REPO_DIR / "release"
            SPLITS_DIR = REPO_DIR / "splits"
            REPORTS_DIR = REPO_DIR / "reports"
            CACHE_DIR = PRIVATE_DIR / "cache"
            REVIEW_DIR = PRIVATE_DIR / "review"
            TRAIN_CONFIG = "configs/r18_bot.yaml"  # or "configs/r18.yaml" for Run 1 reproduction

            SOURCES = json.loads({payload_json!r})
            for rel, content in SOURCES.items():
                dest = REPO_DIR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            for d in (SPLITS_DIR, REPORTS_DIR, RELEASE_DIR, PRIVATE_DIR, CHECKPOINTS_DIR):
                d.mkdir(parents=True, exist_ok=True)
            print(f"Wrote {{len(SOURCES)}} repository files to {{REPO_DIR}}")
        """),
        _md_cell("## 2 · Resolve / Download Market-1501 Dataset"),
        _code_cell("""
            import os, subprocess, sys
            from pathlib import Path

            # Optional overrides (leave None for official Google Drive gdown):
            MARKET_DATA_DIR = None     # e.g. "/kaggle/input/market-1501/Market-1501-v15.09.15"
            LOCAL_ZIP_PATH = None      # e.g. "/kaggle/input/my-market-zip/Market-1501-v15.09.15.zip"
            GDRIVE_FILE_ID = "0B8-rUzbwVRk0c054eEozWG9COHM"  # official Market-1501 Drive ID

            def run(cmd):
                print("\\n$ " + " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(REPO_DIR), check=True)

            if MARKET_DATA_DIR:
                MARKET_DIR = Path(MARKET_DATA_DIR)
                run([sys.executable, "-m", "training.fetch", "--kaggle-dir", str(MARKET_DIR), "--provenance-out", str(REPORTS_DIR / "data_provenance.json")])
            else:
                if LOCAL_ZIP_PATH:
                    MARKET_DIR = PRIVATE_DIR / "market"
                    run([sys.executable, "-m", "training.fetch", "--root", str(MARKET_DIR), "--local-zip", LOCAL_ZIP_PATH, "--provenance-out", str(REPORTS_DIR / "data_provenance.json")])
                else:
                    MARKET_DIR = PRIVATE_DIR / "market"
                    run([sys.executable, "-m", "training.fetch", "--root", str(MARKET_DIR), "--gdrive-id", GDRIVE_FILE_ID, "--provenance-out", str(REPORTS_DIR / "data_provenance.json")])
        """),
        _md_cell("## 3 · Deterministic Splits (551 / 80 / 120) & Baseline Selection Eval"),
        _code_cell("""
            run([sys.executable, "-m", "training.split", "--root", str(MARKET_DIR), "--seed", "42", "--out", str(SPLITS_DIR)])
            run([sys.executable, "-m", "evaluation.market", "--partition", "selection", "--model", "baseline", "--root", str(MARKET_DIR), "--splits", str(SPLITS_DIR), "--reports-dir", str(REPORTS_DIR), "--cache-dir", str(CACHE_DIR)])
        """),
        _md_cell("## 4 · Tiny-Subset Overfit Sanity Check (weights discarded afterward)"),
        _code_cell("""
            run([sys.executable, "-m", "training.train", "--config", TRAIN_CONFIG, "--root", str(MARKET_DIR), "--splits", str(SPLITS_DIR), "--out-dir", str(CHECKPOINTS_DIR), "--reports-dir", str(REPORTS_DIR), "--seed", "42", "--overfit-subset"])
        """),
        _md_cell("## 5 · Full ResNet-18 BoT Training (60 epochs, P=16xK=4, BNNeck, last_stride=1, Resumable)"),
        _code_cell("""
            train_cmd = [
                sys.executable, "-m", "training.train",
                "--config", TRAIN_CONFIG,
                "--root", str(MARKET_DIR),
                "--splits", str(SPLITS_DIR),
                "--out-dir", str(CHECKPOINTS_DIR),
                "--reports-dir", str(REPORTS_DIR),
                "--seed", "42",
                "--epochs", "60",
                "--p", "16",
                "--k", "4",
            ]
            last_ckpt = CHECKPOINTS_DIR / "last.pt"
            if last_ckpt.is_file():
                train_cmd.extend(["--resume", str(last_ckpt)])
            run(train_cmd)
        """),
        _md_cell("## 6 · Export Both Encoders to Self-Contained FP32 ONNX + 32-Image Parity Gate"),
        _code_cell("""
            run([sys.executable, "-m", "training.export", "--models", "baseline", "best", "--best-ckpt", str(CHECKPOINTS_DIR / "best.pt"), "--root", str(MARKET_DIR), "--splits", str(SPLITS_DIR), "--out", str(RELEASE_DIR), "--reports-dir", str(REPORTS_DIR)])
        """),
        _md_cell("## 7 · Calibrate Thresholds Independently (120 IDs, seed 43) & Freeze Manifest"),
        _code_cell("""
            run([sys.executable, "-m", "evaluation.calibrate", "--partition", "calibration", "--models", "baseline", "best", "--release-dir", str(RELEASE_DIR), "--root", str(MARKET_DIR), "--splits", str(SPLITS_DIR), "--reports-dir", str(REPORTS_DIR), "--cache-dir", str(CACHE_DIR), "--seed", "43"])
        """),
        _md_cell("## 8 · Sealed Official Final Evaluation (requires `release/frozen.json` checksums)"),
        _code_cell("""
            run([sys.executable, "-m", "evaluation.final", "--manifest", str(RELEASE_DIR / "frozen.json"), "--root", str(MARKET_DIR), "--splits", str(SPLITS_DIR), "--reports-dir", str(REPORTS_DIR), "--cache-dir", str(CACHE_DIR), "--open-seed", "44"])
        """),
        _md_cell("## 9 · Generate 5 Local Failure Panels & CPU Thread Benchmark"),
        _code_cell("""
            run([sys.executable, "-m", "evaluation.errors", "--manifest", str(RELEASE_DIR / "frozen.json"), "--root", str(MARKET_DIR), "--splits", str(SPLITS_DIR), "--out", str(REVIEW_DIR), "--reports-dir", str(REPORTS_DIR), "--cache-dir", str(CACHE_DIR)])
            run([sys.executable, "-m", "evaluation.bench", "--onnx", str(RELEASE_DIR / "best.onnx"), "--warmup", "20", "--iters", "200", "--out", str(REPORTS_DIR / "benchmark_kaggle_cpu.json")])
        """),
        _md_cell("## 10 · Package Outputs (Safe Repo Bundle vs Private Error Panels) & Print Summary"),
        _code_cell("""
            import json, zipfile

            safe_zip = WORK_DIR / "cv3_output_bundle.zip"
            if safe_zip.exists():
                safe_zip.unlink()
            with zipfile.ZipFile(safe_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for name, folder in [("release", RELEASE_DIR), ("splits", SPLITS_DIR), ("reports", REPORTS_DIR)]:
                    for p in sorted(folder.rglob("*")):
                        if p.is_file() and not p.is_symlink() and (p.suffix in (".json", ".txt", ".md", ".csv", ".onnx") or p.name in ("training_curve.png", "calibration_curves.png")):
                            zf.write(p, arcname=f"{name}/{p.relative_to(folder).as_posix()}")

            priv_zip = WORK_DIR / "cv3_private_review_LOCAL_ONLY.zip"
            if priv_zip.exists():
                priv_zip.unlink()
            with zipfile.ZipFile(priv_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(REVIEW_DIR.rglob("*")):
                    if p.is_file() and not p.is_symlink():
                        zf.write(p, arcname=p.relative_to(REVIEW_DIR).as_posix())

            data = json.loads((REPORTS_DIR / "final_results.json").read_text(encoding="utf-8"))
            print("=== CV-3 FINAL RESULTS ===")
            for name, m in data["models"].items():
                std = m["standard_full_gallery_retrieval"]
                op = m["open_set_primary_k3"]
                print(
                    f"{name:10s} | R1={std['rank1']*100:6.2f}% | mAP={std['mAP']*100:6.2f}% | "
                    f"tau={m['distance_limit']:.5f} | "
                    f"strangers={op['strangers_accepted_count']}/{op['strangers_total']} ({op['strangers_accepted_rate']*100:.2f}%) | "
                    f"known_rej={op['known_rejected_count']}/{op['known_total']} ({op['known_rejected_rate']*100:.2f}%) | "
                    f"misid={op['known_misidentified_count']}/{op['known_total']}"
                )
            print(f"\\nSAFE repo bundle:     {safe_zip} ({safe_zip.stat().st_size/1e6:.1f} MB)")
            print(f"PRIVATE review ONLY:  {priv_zip} ({priv_zip.stat().st_size/1e6:.1f} MB)")
        """),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }


def main() -> int:
    sources = _collect_sources()
    kaggle_dir = ROOT / "kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    script_path = kaggle_dir / "cv3_kaggle_pipeline.py"
    script_path.write_text(_build_script_source(sources), encoding="utf-8")

    nb_path = kaggle_dir / "cv3_kaggle_notebook.ipynb"
    nb_path.write_text(
        json.dumps(_build_notebook(sources), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Generated:\n  - {script_path}\n  - {nb_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
