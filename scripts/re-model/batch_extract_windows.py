#!/usr/bin/env python3
"""Resumable, memory-guarded parallel batch runner for `kraftwerk-extract`.

Reads `corpus-private/windows/manifest.jsonl`, invokes `kraftwerk-extract` per DLL
in isolated subprocesses with:
  - Hard per-child virtual memory limits (`RLIMIT_AS`) so a pathological function
    can never trigger a host OOM kill.
  - Live `/proc/meminfo` `MemAvailable` throttling.
  - Per-child temporary directories cleaned up even on crash/timeout/OOM.
  - Atomic `.part` -> `.jsonl` writes and resumable `status.jsonl`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


def det_fraction(seed: int, key: str) -> float:
    h = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def free_gb(path: Path) -> float:
    check = path if path.exists() else path.parent
    while not check.exists() and check != check.parent:
        check = check.parent
    return shutil.disk_usage(check).free / (1024**3)


def avail_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return 999.0


def make_rlimit_fn(limit_bytes: int):
    def _set() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
    return _set


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch extract Windows DLL+PDB corpus via kraftwerk-extract")
    ap.add_argument("--manifest", default="corpus-private/windows/manifest.jsonl")
    ap.add_argument("--extractor", default="build-full/bin/kraftwerk-extract")
    ap.add_argument("--out-dir", default="corpus-private/windows/extracted")
    ap.add_argument("--workers", "-w", type=int, default=8,
                    help="Concurrent kraftwerk-extract processes for normal PDBs")
    ap.add_argument("--inner-jobs", "-j", type=int, default=1,
                    help="Worker threads per kraftwerk-extract process (normal PDBs)")
    ap.add_argument("--mem-limit-gb", type=float, default=3.0,
                    help="Hard RLIMIT_AS memory cap per normal child process (GB)")
    ap.add_argument("--huge-pdb-mb", type=float, default=50.0,
                    help="PDBs above this size run with capped concurrency (--huge-workers)")
    ap.add_argument("--huge-workers", type=int, default=1,
                    help="Max concurrent huge-PDB extractions (RAM safety)")
    ap.add_argument("--huge-inner-jobs", type=int, default=2,
                    help="Inner threads for huge PDBs")
    ap.add_argument("--huge-mem-limit-gb", type=float, default=8.0,
                    help="Hard RLIMIT_AS memory cap for huge-PDB child process (GB)")
    ap.add_argument("--min-free-ram-gb", type=float, default=14.0,
                    help="Pause spawning new children while host MemAvailable is below this (GB)")
    ap.add_argument("--max-functions", type=int, default=400,
                    help="Max uniformly sampled functions per DLL (0 = unlimited)")
    ap.add_argument("--min-ops", type=int, default=6)
    ap.add_argument("--max-code-chars", type=int, default=7000)
    ap.add_argument("--partial-mask-ratio", type=float, default=0.30,
                    help="Fraction of DLLs extracted with --mask-callees=0.5 instead of 1.0")
    ap.add_argument("--timeout", type=int, default=90,
                    help="Per-DLL timeout in seconds (normal PDBs)")
    ap.add_argument("--huge-timeout", type=int, default=480,
                    help="Per-DLL timeout in seconds (huge PDBs)")
    ap.add_argument("--min-free-gb", type=float, default=12.0,
                    help="Stop cleanly if free disk space drops below this many GB")
    ap.add_argument("--include-ir", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N DLLs (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    extractor = Path(args.extractor)
    if not extractor.is_file():
        print(f"error: extractor binary not found: {extractor}", file=sys.stderr)
        return 1

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.jsonl"

    done_ids: set[str] = set()
    prev_funcs = 0
    if status_path.is_file():
        with status_path.open("r", encoding="utf-8") as sf:
            for line in sf:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("id"):
                        done_ids.add(rec["id"])
                    prev_funcs += int(rec.get("emitted", 0))
                except Exception:
                    pass

    all_items: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as mf:
        for line in mf:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            dll_p = Path(rec["dll"])
            pdb_p = Path(rec["pdb"])
            if not dll_p.is_file() or not pdb_p.is_file():
                continue
            rec["id"] = f"{rec['arch']}/{dll_p.stem}"
            all_items.append(rec)

    all_items.sort(key=lambda r: (r["pdb_bytes"], r["id"]))
    todo = [r for r in all_items if r["id"] not in done_ids]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"Manifest: {len(all_items)} valid DLL+PDB pairs | already done: {len(done_ids)} "
        f"({prev_funcs:,} funcs) | remaining: {len(todo)} | "
        f"disk free: {free_gb(out_dir):.1f} GB | RAM avail: {avail_ram_gb():.1f} GB",
        flush=True,
    )
    if not todo:
        return 0

    huge_threshold = int(args.huge_pdb_mb * 1_000_000)
    huge_sem = threading.Semaphore(max(1, args.huge_workers))
    stop_event = threading.Event()
    write_lock = threading.Lock()
    status_f = status_path.open("a", encoding="utf-8")

    totals = {
        "ok": 0,
        "empty": 0,
        "timeout": 0,
        "oom": 0,
        "error": 0,
        "emitted": 0,
        "out_bytes": 0,
    }

    def run_one(item: dict[str, Any]) -> None:
        if stop_event.is_set():
            return
        if free_gb(out_dir) < args.min_free_gb:
            stop_event.set()
            return

        # Wait gently if system RAM dips below threshold.
        while not stop_event.is_set() and avail_ram_gb() < args.min_free_ram_gb:
            time.sleep(1.0)

        dll_path = Path(item["dll"])
        arch = item["arch"]
        stem = dll_path.stem
        is_huge = item["pdb_bytes"] > huge_threshold
        inner_j = args.huge_inner_jobs if is_huge else args.inner_jobs
        timeout_s = args.huge_timeout if is_huge else args.timeout
        mem_cap_bytes = int((args.huge_mem_limit_gb if is_huge else args.mem_limit_gb) * (1024**3))

        # Project key strips any `_<guid8>` disambiguator so x64/x86 variants of
        # the same Windows DLL stay in the SAME train or eval split (zero leakage!).
        base_proj = stem.lower()
        if len(base_proj) > 9 and base_proj[-9] == "_" and all(c in "0123456789abcdef" for c in base_proj[-8:]):
            base_proj = base_proj[:-9]
        project_tag = f"win_{base_proj}"

        mask_val = (
            "0.5"
            if det_fraction(args.seed, f"mask:{project_tag}") < args.partial_mask_ratio
            else "1.0"
        )

        arch_out = out_dir / arch
        arch_out.mkdir(parents=True, exist_ok=True)
        final_out = arch_out / f"{stem}.jsonl"
        part_out = arch_out / f"{stem}.jsonl.part"

        cmd = [
            str(extractor),
            str(dll_path),
            f"--pdb={item['pdb']}",
            f"--project={project_tag}",
            f"--compiler=msvc-win-{arch}",
            f"--min-ops={args.min_ops}",
            f"--max-code-chars={args.max_code_chars}",
            f"--mask-callees={mask_val}",
            f"--seed={args.seed}",
            f"--jobs={inner_j}",
            "-o",
            str(part_out),
        ]
        if args.max_functions > 0:
            cmd.append(f"--max-functions={args.max_functions}")
        if args.include_ir:
            cmd.append("--include-ir")

        t0 = time.monotonic()
        status = "ok"
        note = ""
        emitted = 0
        out_bytes = 0

        # Per-child temp dir guarantees zero leftover SQLite files even if killed.
        with tempfile.TemporaryDirectory(prefix="kw-ext-") as child_tmp:
            env = os.environ.copy()
            env["TMPDIR"] = child_tmp
            try:
                if is_huge:
                    huge_sem.acquire()
                try:
                    proc = subprocess.run(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=timeout_s,
                        env=env,
                        preexec_fn=make_rlimit_fn(mem_cap_bytes),
                    )
                finally:
                    if is_huge:
                        huge_sem.release()

                if proc.returncode != 0:
                    err_txt = proc.stderr.strip()
                    low = err_txt.lower()
                    if "bad_alloc" in low or "out of memory" in low or proc.returncode in (-6, -9):
                        status = "oom"
                    else:
                        status = "error"
                    note = f"rc={proc.returncode}: {err_txt[:200]}"
                    part_out.unlink(missing_ok=True)
                else:
                    if part_out.is_file():
                        with part_out.open("rb") as pf:
                            emitted = sum(1 for _ in pf)
                        out_bytes = part_out.stat().st_size
                        if emitted > 0:
                            part_out.replace(final_out)
                        else:
                            part_out.unlink(missing_ok=True)
                            status = "empty"
                    else:
                        status = "empty"
            except subprocess.TimeoutExpired:
                status = "timeout"
                note = f"timeout after {timeout_s}s"
                part_out.unlink(missing_ok=True)
            except Exception as e:
                status = "error"
                note = str(e)[:200]
                part_out.unlink(missing_ok=True)

        dt = round(time.monotonic() - t0, 2)
        srec = {
            "id": item["id"],
            "project": project_tag,
            "arch": arch,
            "pdb_bytes": item["pdb_bytes"],
            "mask_callees": float(mask_val),
            "status": status,
            "emitted": emitted,
            "out_bytes": out_bytes,
            "seconds": dt,
        }
        if note:
            srec["note"] = note
        if status == "ok":
            srec["output"] = str(final_out)

        with write_lock:
            totals[status] = totals.get(status, 0) + 1
            totals["emitted"] += emitted
            totals["out_bytes"] += out_bytes
            status_f.write(json.dumps(srec) + "\n")
            status_f.flush()

    t_start = time.monotonic()
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(run_one, item) for item in todo]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            completed += 1
            if completed % 100 == 0 or completed == len(todo):
                dt = max(0.1, time.monotonic() - t_start)
                rate = completed / dt
                frate = totals["emitted"] / dt
                print(
                    f"[{completed}/{len(todo)}] ok={totals['ok']} empty={totals['empty']} "
                    f"to={totals['timeout']} oom={totals['oom']} err={totals['error']} | "
                    f"funcs={totals['emitted']:,} ({frate:.0f}/s) | "
                    f"out={totals['out_bytes']/1e9:.2f}GB | ram={avail_ram_gb():.1f}GB "
                    f"disk={free_gb(out_dir):.1f}GB ({rate:.1f} dll/s)",
                    flush=True,
                )

    status_f.close()
    if stop_event.is_set():
        print(
            f"STOPPED EARLY: free disk space dropped below --min-free-gb={args.min_free_gb:.1f} GB",
            file=sys.stderr,
        )
        return 2

    print(
        f"Done in {time.monotonic() - t_start:.1f}s: {totals['ok']} DLLs extracted, "
        f"{totals['emitted']:,} functions ({totals['out_bytes']/1e9:.2f} GB JSONL), "
        f"{totals['empty']} empty, {totals['timeout']} timeouts, {totals['oom']} oom-capped, "
        f"{totals['error']} errors.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
