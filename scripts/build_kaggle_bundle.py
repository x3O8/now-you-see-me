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
    for rel in EMBED_FILES:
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
  2. Auto-detected Market-1501 folder under /kaggle/input/ (e.g. attach pengcw1/market-1501)
  3. LOCAL_ZIP_PATH env var (local or mounted ZIP archive)
  4. Direct Google Drive download via gdown using GDRIVE_FILE_ID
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
PRIVATE_DIR = WORK_DIR / "private"
CHECKPOINTS_DIR = WORK_DIR / "checkpoints" / "r18"
RELEASE_DIR = REPO_DIR / "release"
SPLITS_DIR = REPO_DIR / "splits"
REPORTS_DIR = REPO_DIR / "reports"
CACHE_DIR = PRIVATE_DIR / "cache"
REVIEW_DIR = PRIVATE_DIR / "review"

EPOCHS = int(os.getenv("CV3_EPOCHS", "12"))
SAMPLER_P = int(os.getenv("CV3_P", "8"))
SAMPLER_K = int(os.getenv("CV3_K", "4"))
SEED = int(os.getenv("CV3_SEED", "42"))
OPEN_SEED = int(os.getenv("CV3_OPEN_SEED", "44"))
CALIBRATION_SEED = int(os.getenv("CV3_CAL_SEED", "43"))
RUN_OVERFIT_CHECK = os.getenv("CV3_OVERFIT_CHECK", "1") == "1"
RUN_BENCH = os.getenv("CV3_RUN_BENCH", "1") == "1"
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


def find_kaggle_market_dir(search_root: Path = Path("/kaggle/input")) -> Path | None:
    required = {{"bounding_box_train", "query", "bounding_box_test"}}
    if not search_root.is_dir():
        return None
    for candidate in sorted(search_root.rglob("bounding_box_train")):
        parent = candidate.parent
        if parent.is_dir() and required.issubset({{p.name for p in parent.iterdir() if p.is_dir()}}):
            return parent
    return None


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

    detected = find_kaggle_market_dir()
    if detected is not None:
        print(f"Auto-detected Kaggle Market-1501 dataset at: {{detected}}")
        sh([
            sys.executable, "-m", "training.fetch",
            "--kaggle-dir", str(detected),
            "--provenance-out", str(REPORTS_DIR / "data_provenance.json"),
        ])
        return detected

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
        f"No attached dataset found in /kaggle/input; downloading via gdown "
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
                if path.is_file():
                    zf.write(path, arcname=f"{{folder_name}}/{{path.relative_to(folder).as_posix()}}")

    priv_zip = WORK_DIR / "cv3_private_review_LOCAL_ONLY.zip"
    if priv_zip.exists():
        priv_zip.unlink()
    if REVIEW_DIR.exists():
        with zipfile.ZipFile(priv_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(REVIEW_DIR.rglob("*")):
                if path.is_file():
                    zf.write(path, arcname=path.relative_to(REVIEW_DIR).as_posix())
    return safe_zip, priv_zip


def print_summary() -> None:
    final_path = REPORTS_DIR / "final_results.json"
    if final_path.is_file():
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
            "--config", "configs/r18.yaml",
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
        "--config", "configs/r18.yaml",
        "--root", str(market_dir),
        "--splits", str(SPLITS_DIR),
        "--out-dir", str(CHECKPOINTS_DIR),
        "--reports-dir", str(REPORTS_DIR),
        "--seed", str(SEED),
        "--epochs", str(EPOCHS),
        "--p", str(SAMPLER_P),
        "--k", str(SAMPLER_K),
    ]
    last_ckpt = CHECKPOINTS_DIR / "last.pt"
    if last_ckpt.is_file():
        train_cmd.extend(["--resume", str(last_ckpt)])
    sh(train_cmd)

    # 5. Export both encoders to self-contained FP32 ONNX + 32-image parity gate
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

    # 7. Sealed official final evaluation (requires release/frozen.json checksums)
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
    if RUN_BENCH:
        sh([
            sys.executable, "-m", "evaluation.bench",
            "--onnx", str(RELEASE_DIR / "best.onnx"),
            "--warmup", "20",
            "--iters", str(BENCH_ITERS),
            "--out", str(REPORTS_DIR / "benchmark_kaggle_cpu.json"),
        ])

    safe_zip, priv_zip = package_outputs()
    print_summary()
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
            3. **Dataset (pick ONE option):**
               - **Recommended:** Click **+ Add Input** → search **`pengcw1/market-1501`** and attach it (auto-detected under `/kaggle/input`).
               - **Automatic online download:** Do nothing — Cell 3 automatically downloads the official `Market-1501-v15.09.15.zip` via `gdown` (`0B8-rUzbwVRk0c054eEozWG9COHM`).
               - **Your own Google Drive / uploaded ZIP:** Set `GDRIVE_FILE_ID` or `LOCAL_ZIP_PATH` in Cell 3.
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
            CHECKPOINTS_DIR = WORK_DIR / "checkpoints" / "r18"
            RELEASE_DIR = REPO_DIR / "release"
            SPLITS_DIR = REPO_DIR / "splits"
            REPORTS_DIR = REPO_DIR / "reports"
            CACHE_DIR = PRIVATE_DIR / "cache"
            REVIEW_DIR = PRIVATE_DIR / "review"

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

            # Optional overrides (leave None for auto-detect -> official Google Drive gdown):
            MARKET_DATA_DIR = None     # e.g. "/kaggle/input/market-1501/Market-1501-v15.09.15"
            LOCAL_ZIP_PATH = None      # e.g. "/kaggle/input/my-market-zip/Market-1501-v15.09.15.zip"
            GDRIVE_FILE_ID = "0B8-rUzbwVRk0c054eEozWG9COHM"  # official Market-1501 Drive ID

            def find_market(root=Path("/kaggle/input")):
                req = {"bounding_box_train", "query", "bounding_box_test"}
                if not root.is_dir():
                    return None
                for c in sorted(root.rglob("bounding_box_train")):
                    p = c.parent
                    if p.is_dir() and req.issubset({x.name for x in p.iterdir() if x.is_dir()}):
                        return p
                return None

            def run(cmd):
                print("\\n$ " + " ".join(cmd), flush=True)
                subprocess.run(cmd, cwd=str(REPO_DIR), check=True)

            if MARKET_DATA_DIR:
                MARKET_DIR = Path(MARKET_DATA_DIR)
                run([sys.executable, "-m", "training.fetch", "--kaggle-dir", str(MARKET_DIR), "--provenance-out", str(REPORTS_DIR / "data_provenance.json")])
            else:
                detected = find_market()
                if detected is not None:
                    MARKET_DIR = detected
                    print("Auto-detected Kaggle dataset:", MARKET_DIR)
                    run([sys.executable, "-m", "training.fetch", "--kaggle-dir", str(MARKET_DIR), "--provenance-out", str(REPORTS_DIR / "data_provenance.json")])
                elif LOCAL_ZIP_PATH:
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
            run([sys.executable, "-m", "training.train", "--config", "configs/r18.yaml", "--root", str(MARKET_DIR), "--splits", str(SPLITS_DIR), "--out-dir", str(CHECKPOINTS_DIR), "--reports-dir", str(REPORTS_DIR), "--seed", "42", "--overfit-subset"])
        """),
        _md_cell("## 5 · Full ResNet-18 Training (CE + Batch-Hard Triplet, Resumable)"),
        _code_cell("""
            train_cmd = [
                sys.executable, "-m", "training.train",
                "--config", "configs/r18.yaml",
                "--root", str(MARKET_DIR),
                "--splits", str(SPLITS_DIR),
                "--out-dir", str(CHECKPOINTS_DIR),
                "--reports-dir", str(REPORTS_DIR),
                "--seed", "42",
                "--epochs", "12",
                "--p", "8",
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
                        if p.is_file():
                            zf.write(p, arcname=f"{name}/{p.relative_to(folder).as_posix()}")

            priv_zip = WORK_DIR / "cv3_private_review_LOCAL_ONLY.zip"
            if priv_zip.exists():
                priv_zip.unlink()
            with zipfile.ZipFile(priv_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(REVIEW_DIR.rglob("*")):
                    if p.is_file():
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
