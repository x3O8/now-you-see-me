"""Optional anonymous release-weight fetcher with strict SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download release weights and verify SHA-256.")
    parser.add_argument("--url", required=True, help="Anonymous HTTPS URL to ONNX artifact.")
    parser.add_argument("--sha256", required=True, help="Expected SHA-256 hex digest.")
    parser.add_argument("--out", default="release/best.onnx", help="Destination path.")
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")

    print(f"Fetching {args.url} -> {out_path} ...")
    try:
        urllib.request.urlretrieve(args.url, str(tmp_path))
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        print(
            f"ERROR: Failed to download weights anonymously: {exc}\n"
            "Verify the URL is publicly accessible without sign-in or copy the Kaggle release bundle locally.",
            file=sys.stderr,
        )
        return 1

    actual = sha256_file(tmp_path)
    expected = args.sha256.strip().lower()
    if actual != expected:
        tmp_path.unlink()
        print(
            f"ERROR: SHA-256 mismatch!\n  expected: {expected}\n  actual:   {actual}",
            file=sys.stderr,
        )
        return 1

    tmp_path.replace(out_path)
    print(f"Verified OK: {out_path} ({out_path.stat().st_size} bytes, sha256={actual[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
