#!/usr/bin/env python
"""
Talk to the deployed SANDAG runs app (modal_runs/app.py) over HTTPS. Standard
library only.

The address: ``--url``, or the environment variable ``MODAL_RUNS_URL``, or
the file ``modal_runs/control_url.txt``. The proxy token: the environment
variables ``MODAL_PROXY_TOKEN_ID`` and ``MODAL_PROXY_TOKEN_SECRET`` (sent as
Modal-Key and Modal-Secret).

    python modal_runs/client.py info
    python modal_runs/client.py prepare-data
    python modal_runs/client.py start asim_core --households 10000 --processes 8 --memory-gib 64 --max-hours 3
    python modal_runs/client.py start asim1 --households 10000 --processes 8 --memory-gib 300 --max-hours 6
    python modal_runs/client.py list
    python modal_runs/client.py status RUN_ID
    python modal_runs/client.py log RUN_ID --lines 100
    python modal_runs/client.py files RUN_ID
    python modal_runs/client.py get RUN_ID summary.json --out summary.json
    python modal_runs/client.py cancel RUN_ID
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def base_url(arg: str | None) -> str:
    url = arg or os.environ.get("MODAL_RUNS_URL")
    if not url and (HERE / "control_url.txt").exists():
        url = (HERE / "control_url.txt").read_text().strip()
    if not url:
        raise SystemExit("no address: --url, MODAL_RUNS_URL or modal_runs/control_url.txt")
    return url.rstrip("/")


def request(url: str, method: str = "GET", body: dict | None = None, timeout: float = 120) -> bytes:
    key, secret = os.environ.get("MODAL_PROXY_TOKEN_ID"), os.environ.get("MODAL_PROXY_TOKEN_SECRET")
    if not key or not secret:
        raise SystemExit("MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET must be set")
    headers = {"Modal-Key": key, "Modal-Secret": secret, "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    cafile = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return r.read()
    except urllib.error.HTTPError as err:
        text = err.read().decode("utf-8", "replace")
        raise SystemExit(f"HTTP {err.code}: {text[:2000]}") from None


def show(raw: bytes) -> None:
    try:
        print(json.dumps(json.loads(raw), indent=1))
    except json.JSONDecodeError:
        print(raw.decode("utf-8", "replace"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    pd = sub.add_parser("prepare-data")
    pd.add_argument("--again", action="store_true")
    pd.add_argument("--code-ref", default=None)
    st = sub.add_parser("start")
    st.add_argument("program", choices=["asim_core", "asim1"])
    st.add_argument("--households", type=int, default=0, help="0: the whole region")
    st.add_argument("--processes", type=int, default=1)
    st.add_argument("--cpu", type=float, default=None, help="physical cores (default: the processes)")
    st.add_argument("--memory-gib", type=float, required=True)
    st.add_argument("--max-hours", type=float, default=4)
    st.add_argument("--shadow-pricing", action="store_true")
    st.add_argument("--skims", default=None, help="asim_core: default, flipped or flipped_prefetch")
    st.add_argument("--asim1-ref", default=None, help="1.x: self (the code's) or a branch of the fork")
    st.add_argument("--asim1-skims", default=None, help="1.x: flipped (the pull requests' memory-mapped skims)")
    st.add_argument("--asim1-whole-skims", default=None, help="1.x: private or shared (pull request 5)")
    st.add_argument("--patch", nargs="*", default=None, help="1.x: harness patches (asim1_patches.py)")
    st.add_argument("--explicit-chunk", type=int, default=None)
    st.add_argument("--accessibility-chunk", type=int, default=None)
    st.add_argument("--fork-workers", action="store_true", help="1.x: fork its worker processes (default: spawn)")
    st.add_argument("--data", default="full", choices=["full", "example"])
    st.add_argument("--no-copy-data", action="store_true")
    st.add_argument("--no-outputs", action="store_true")
    st.add_argument("--nonpreemptible", action="store_true")
    st.add_argument("--code-ref", default=None)
    st.add_argument("--label", default=None)
    st.add_argument("--note", default=None)
    for name in ("status", "log", "files", "cancel"):
        q = sub.add_parser(name)
        q.add_argument("run_id")
        if name == "log":
            q.add_argument("--lines", type=int, default=200)
    sub.add_parser("list")
    g = sub.add_parser("get")
    g.add_argument("run_id")
    g.add_argument("path")
    g.add_argument("--out", default=None)
    args = p.parse_args(argv)
    url = base_url(args.url)
    q = urllib.parse.quote

    if args.cmd == "info":
        show(request(f"{url}/info"))
    elif args.cmd == "prepare-data":
        params = {"again": "true" if args.again else "false", **({"code_ref": args.code_ref} if args.code_ref else {})}
        show(request(f"{url}/prepare-data?{urllib.parse.urlencode(params)}", "POST"))
    elif args.cmd == "start":
        body = {"program": args.program, "households": args.households, "processes": args.processes,
                "memory_gib": args.memory_gib, "max_hours": args.max_hours, "shadow_pricing": args.shadow_pricing,
                "data": args.data, "copy_data": not args.no_copy_data, "keep_outputs": not args.no_outputs,
                "nonpreemptible": args.nonpreemptible}
        optional = {"cpu": args.cpu, "skims": args.skims, "asim1_ref": args.asim1_ref, "asim1_skims": args.asim1_skims,
                    "asim1_whole_skims": args.asim1_whole_skims, "patches": args.patch,
                    "explicit_chunk": args.explicit_chunk, "accessibility_chunk": args.accessibility_chunk,
                    "code_ref": args.code_ref, "label": args.label, "note": args.note}
        body.update({k: v for k, v in optional.items() if v is not None})
        if args.program == "asim1" and args.fork_workers:
            body["spawn"] = False
        show(request(f"{url}/runs", "POST", body))
    elif args.cmd == "list":
        show(request(f"{url}/runs"))
    elif args.cmd == "status":
        show(request(f"{url}/runs/{q(args.run_id)}"))
    elif args.cmd == "log":
        print(request(f"{url}/runs/{q(args.run_id)}/log?lines={args.lines}").decode("utf-8", "replace"))
    elif args.cmd == "files":
        show(request(f"{url}/runs/{q(args.run_id)}/files"))
    elif args.cmd == "get":
        raw = request(f"{url}/runs/{q(args.run_id)}/file?path={q(args.path)}", timeout=600)
        if args.out:
            Path(args.out).write_bytes(raw)
            print(f"{len(raw):,} bytes to {args.out}")
        else:
            show(raw)
    elif args.cmd == "cancel":
        show(request(f"{url}/runs/{q(args.run_id)}/cancel", "POST"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
