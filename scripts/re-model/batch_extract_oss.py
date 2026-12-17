#!/usr/bin/env python3
"""Memory-guarded parallel `kraftwerk-extract` runner over the OSS DWARF corpus."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


def make_rlimit_fn(limit_bytes: int):
    def _set() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    return _set


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch extract OSS DWARF binaries via kraftwerk-extract")
    ap.add_argument("--manifest", default="corpus-private/oss/manifest.jsonl")
    ap.add_argument("--extractor", default="build-full/bin/kraftwerk-extract")
    ap.add_argument("--out-dir", default="corpus-private/oss/extracted")
    ap.add_argument("--workers", "-w", type=int, default=8)
    ap.add_argument("--inner-jobs", "-j", type=int, default=2)
    ap.add_argument("--mem-limit-gb", type=float, default=4.0)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--min-ops", type=int, default=6)
    ap.add_argument("--max-code-chars", type=int, default=7000)
    ap.add_argument("--max-functions", type=int, default=0, help="0 = extract all functions")
    ap.add_argument("--mask-passes", nargs="+", default=["1.0", "0.4"],
                    help="Callee masking rates to extract per binary (eval projects use 1.0 only)")
    ap.add_argument("--eval-projects", nargs="*",
                    default=["oss_zlib", "oss_libpng", "oss_lua", "oss_pcre2", "oss_cjson"],
                    help="Held-out eval projects (always extracted with mask=1.0 only)")
    ap.add_argument("--include-ir", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    extractor = Path(args.extractor)
    if not extractor.is_file():
        print(f"error: extractor not found: {extractor}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_projs = set(args.eval_projects)

    items = [
        json.loads(l)
        for l in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    tasks: list[tuple[dict[str, Any], str, int]] = []
    for rec in items:
        passes = ["1.0"] if rec["project"] in eval_projs else args.mask_passes
        for idx, m in enumerate(passes):
            tasks.append((rec, m, args.seed + idx * 97))

    print(f"OSS manifest: {len(items)} binaries -> {len(tasks)} extraction tasks", flush=True)

    mem_bytes = int(args.mem_limit_gb * (1024**3))
    lock = threading.Lock()
    stats = {"ok": 0, "empty": 0, "oom": 0, "timeout": 0, "error": 0, "funcs": 0, "with_vars": 0}

    def run_one(t: tuple[dict[str, Any], str, int]) -> None:
        rec, mask, seed = t
        bin_p = Path(rec["binary"])
        safe_m = mask.replace(".", "p")
        out_p = out_dir / f"{rec['project']}__{rec['variant']}__{bin_p.name}__m{safe_m}.jsonl"
        if out_p.is_file() and out_p.stat().st_size > 0:
            n = 0
            nv = 0
            with out_p.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        n += 1
                        if '"has_locals":true' in line:
                            nv += 1
            with lock:
                stats["ok"] += 1
                stats["funcs"] += n
                stats["with_vars"] += nv
            return

        part_p = out_p.with_suffix(".jsonl.part")
        cmd = [
            str(extractor),
            str(bin_p),
            f"--project={rec['project']}",
            f"--compiler={rec['compiler']}",
            f"--min-ops={args.min_ops}",
            f"--max-code-chars={args.max_code_chars}",
            f"--mask-callees={mask}",
            f"--seed={seed}",
            f"--jobs={args.inner_jobs}",
            "-o",
            str(part_p),
        ]
        if args.max_functions > 0:
            cmd.append(f"--max-functions={args.max_functions}")
        if args.include_ir:
            cmd.append("--include-ir")

        status = "ok"
        n = 0
        nv = 0
        with tempfile.TemporaryDirectory(prefix="kw-oss-") as ctmp:
            env = os.environ.copy()
            env["TMPDIR"] = ctmp
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=args.timeout,
                    env=env,
                    preexec_fn=make_rlimit_fn(mem_bytes),
                )
                if proc.returncode != 0:
                    low = proc.stderr.lower()
                    status = "oom" if ("bad_alloc" in low or proc.returncode in (-6, -9)) else "error"
                    part_p.unlink(missing_ok=True)
                elif part_p.is_file():
                    with part_p.open("r", encoding="utf-8") as pf:
                        for line in pf:
                            if line.strip():
                                n += 1
                                if '"has_locals":true' in line:
                                    nv += 1
                    if n > 0:
                        part_p.replace(out_p)
                    else:
                        part_p.unlink(missing_ok=True)
                        status = "empty"
                else:
                    status = "empty"
            except subprocess.TimeoutExpired:
                status = "timeout"
                part_p.unlink(missing_ok=True)
            except Exception:
                status = "error"
                part_p.unlink(missing_ok=True)

        with lock:
            stats[status] += 1
            stats["funcs"] += n
            stats["with_vars"] += nv

    t0 = time.monotonic()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            done += 1
            if done % 25 == 0 or done == len(tasks):
                dt = max(0.1, time.monotonic() - t0)
                print(
                    f"[{done}/{len(tasks)}] ok={stats['ok']} empty={stats['empty']} "
                    f"to={stats['timeout']} oom={stats['oom']} err={stats['error']} | "
                    f"funcs={stats['funcs']:,} (with_vars={stats['with_vars']:,}, {stats['funcs']/dt:.0f}/s)",
                    flush=True,
                )

    print(
        f"Done in {time.monotonic()-t0:.1f}s: {stats['funcs']:,} OSS functions extracted "
        f"({stats['with_vars']:,} with variable names) -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
