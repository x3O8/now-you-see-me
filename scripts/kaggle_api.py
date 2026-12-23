"""Minimal Kaggle REST API helper using KAGGLE_API_TOKEN (Bearer auth).

Reads KAGGLE_API_TOKEN strictly from the environment and never logs or persists it.
Always pins machineShape="NvidiaTeslaT4" on GPU pushes so Kaggle does not default
to P100 (sm_60) with incompatible modern PyTorch CUDA builds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

API_BASE = "https://www.kaggle.com/api/v1"


def _token() -> str:
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("KAGGLE_API_TOKEN environment variable is not set.")
    return tok


def _request_json(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    url = f"{API_BASE}{path}"
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {_token()}",
        "Accept": "application/json",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Kaggle API {method} {path} failed: HTTP {exc.code}: {body[:1500]}") from exc


def _split_slug(slug: str) -> tuple[str, str]:
    if "/" not in slug:
        raise ValueError(f"Expected slug format 'owner/kernel-slug', got {slug!r}")
    owner, name = slug.split("/", 1)
    return owner, name


def cmd_whoami(_args: argparse.Namespace) -> int:
    print(json.dumps(_request_json("GET", "/hello"), indent=2))
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    code_path = Path(args.code_file)
    if not code_path.is_file():
        raise FileNotFoundError(f"Code file not found: {code_path}")
    text = code_path.read_text(encoding="utf-8")
    if args.prepend_env:
        env_lines = [
            "import os",
            *[f"os.environ.setdefault({k!r}, {v!r})" for k, v in (item.split("=", 1) for item in args.prepend_env)],
            "",
        ]
        lines = text.splitlines(keepends=True)
        insert_idx = 0
        # Skip leading docstring if present
        stripped = text.lstrip()
        if stripped.startswith(('"""', "'''")):
            quote = stripped[:3]
            start = text.index(quote)
            end = text.find(quote, start + 3)
            if end != -1:
                prefix = text[: end + 3]
                insert_idx = len(prefix.splitlines(keepends=True))
                if insert_idx < len(lines) and lines[insert_idx].strip() == "":
                    insert_idx += 1
        # Advance past any from __future__ import lines
        i = insert_idx
        while i < len(lines):
            s = lines[i].strip()
            if s.startswith("from __future__ import ") or s == "" or s.startswith("#"):
                i += 1
                if s.startswith("from __future__ import "):
                    insert_idx = i
            else:
                break
        text = "".join(lines[:insert_idx]) + "\n" + "\n".join(env_lines) + "".join(lines[insert_idx:])

    body: dict[str, Any] = {
        "slug": args.slug,
        "newTitle": args.title,
        "text": text,
        "language": "python",
        "kernelType": args.kernel_type,
        "isPrivate": not args.public,
        "enableGpu": not args.cpu,
        "enableInternet": not args.no_internet,
    }
    if not args.cpu:
        body["machineShape"] = args.machine_shape
    if args.dataset:
        body["datasetDataSources"] = list(args.dataset)
    res = _request_json("POST", "/kernels/push", payload=body, timeout=120)
    print(json.dumps(res, indent=2))
    if res.get("error"):
        return 1
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    owner, name = _split_slug(args.slug)
    res = _request_json("GET", "/kernels/status", params={"userName": owner, "kernelSlug": name})
    print(json.dumps(res, indent=2))
    return 0


def cmd_output(args: argparse.Namespace) -> int:
    owner, name = _split_slug(args.slug)
    params: dict[str, Any] = {"userName": owner, "kernelSlug": name, "pageSize": args.page_size}
    if args.page_token:
        params["pageToken"] = args.page_token
    res = _request_json("GET", "/kernels/output", params=params, timeout=120)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    summary = {
        "files": [
            {"fileName": f.get("fileName"), "sizeBytes": f.get("fileSize") or f.get("sizeBytes")}
            for f in (res.get("files") or [])
        ],
        "has_log": bool(res.get("log")),
        "log_len": len(res.get("log") or ""),
        "nextPageToken": res.get("nextPageToken"),
    }
    print(json.dumps(summary, indent=2))
    if args.save_log and res.get("log"):
        log_path = Path(args.save_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_text = res["log"]
        if isinstance(log_text, str):
            try:
                events = json.loads(log_text)
                if isinstance(events, list):
                    lines = [
                        (ev.get("data", "") if isinstance(ev, dict) else str(ev))
                        for ev in events
                    ]
                    log_text = "".join(lines)
            except json.JSONDecodeError:
                pass
        log_path.write_text(log_text, encoding="utf-8")
    if args.download_dir:
        out_dir = Path(args.download_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        allowed = set(args.only or [])
        for f in res.get("files") or []:
            fname = f.get("fileName") or ""
            url = f.get("url") or ""
            if not fname or not url:
                continue
            if allowed and fname not in allowed and Path(fname).name not in allowed:
                continue
            dest = (out_dir / fname).resolve()
            if out_dir.resolve() not in dest.parents:
                raise RuntimeError(f"Unsafe output filename blocked: {fname}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Signed storage URLs must NOT receive the Kaggle bearer token.
            req = urllib.request.Request(url, method="GET")
            if urllib.parse.urlparse(url).hostname in ("www.kaggle.com", "api.kaggle.com"):
                req.add_header("Authorization", f"Bearer {_token()}")
            with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
            print(f"Downloaded {fname} -> {dest} ({dest.stat().st_size} bytes)")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    owner, name = _split_slug(args.slug)
    res = _request_json("GET", "/kernels/pull", params={"userName": owner, "kernelSlug": name})
    print(json.dumps(res.get("metadata", {}), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Minimal Kaggle REST API client.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("whoami")
    sp.set_defaults(func=cmd_whoami)

    sp = sub.add_parser("push")
    sp.add_argument("--slug", required=True, help="owner/kernel-slug")
    sp.add_argument("--title", required=True)
    sp.add_argument("--code-file", required=True)
    sp.add_argument("--kernel-type", choices=("script", "notebook"), default="script")
    sp.add_argument("--machine-shape", default="NvidiaTeslaT4")
    sp.add_argument("--cpu", action="store_true")
    sp.add_argument("--public", action="store_true")
    sp.add_argument("--no-internet", action="store_true")
    sp.add_argument("--dataset", action="append", default=[])
    sp.add_argument("--prepend-env", action="append", default=[], help="KEY=VALUE injected before script body")
    sp.set_defaults(func=cmd_push)

    sp = sub.add_parser("status")
    sp.add_argument("--slug", required=True)
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("output")
    sp.add_argument("--slug", required=True)
    sp.add_argument("--page-size", type=int, default=50)
    sp.add_argument("--page-token", default=None)
    sp.add_argument("--out-json", default=None)
    sp.add_argument("--save-log", default=None)
    sp.add_argument("--download-dir", default=None)
    sp.add_argument("--only", action="append", default=[], help="Only download matching fileName or basename.")
    sp.set_defaults(func=cmd_output)

    sp = sub.add_parser("pull")
    sp.add_argument("--slug", required=True)
    sp.set_defaults(func=cmd_pull)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
