#!/usr/bin/env python3
"""Collect native Windows DLLs and download their matching PDBs into Kraftwerk's cache.

Scans a Windows directory (e.g. `/mnt/windows/Windows`), parses each PE's RSDS
CodeView record, downloads matching PDBs from Microsoft's public symbol server
into Kraftwerk's standard symsrv cache (`~/.cache/kraftwerk/debug` or
`--cache-dir`), validates MSF 7.00 magic + PDB GUID, and copies only the DLLs
that have a matching PDB into `--out-dir/dlls/<arch>/` along with a
`manifest.jsonl`.

Fully resumable and disk-space guarded (`--min-free-gb`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MSF7_MAGIC = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\x00\x00\x00"
DEFAULT_SKIP_DIRS = frozenset({
    "WinSxS",
    "SoftwareDistribution",
    "Installer",
    "CbsTemp",
    "Temp",
    "servicing",
    "Prefetch",
    "Logs",
    "LiveKernelReports",
    "Minidump",
})


def default_kraftwerk_cache() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "kraftwerk" / "debug"


def parse_pe_rsds(path: str) -> dict[str, Any] | None:
    """Return PE arch, CLR flag, PDB base name, GUID bytes, age, and symsrv key."""
    try:
        with open(path, "rb") as f:
            mz = f.read(64)
            if len(mz) < 64 or mz[:2] != b"MZ":
                return None
            pe_off = struct.unpack_from("<I", mz, 0x3C)[0]
            f.seek(pe_off)
            sig = f.read(24)
            if len(sig) < 24 or sig[:4] != b"PE\0\0":
                return None
            machine, nsec = struct.unpack_from("<HH", sig, 4)
            opt_sz = struct.unpack_from("<H", sig, 20)[0]
            opt = f.read(opt_sz)
            if len(opt) < 120:
                return None
            magic = struct.unpack_from("<H", opt, 0)[0]
            if magic == 0x20B:
                dd_off = 112
                arch = "arm64" if machine == 0xAA64 else "x64"
            elif magic == 0x10B:
                dd_off = 96
                arch = "x86"
            else:
                return None
            if len(opt) < dd_off + 15 * 8:
                return None
            dbg_rva, dbg_sz = struct.unpack_from("<II", opt, dd_off + 6 * 8)
            clr_rva, clr_sz = struct.unpack_from("<II", opt, dd_off + 14 * 8)
            is_clr = bool(clr_rva and clr_sz)
            if not dbg_rva or not dbg_sz:
                return None

            secs: list[tuple[int, int, int]] = []
            for _ in range(nsec):
                sh = f.read(40)
                if len(sh) < 40:
                    break
                vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", sh, 8)
                secs.append((vaddr, max(vsize, rsize), rptr))

            def rva_to_off(rva: int) -> int | None:
                for va, sz, rp in secs:
                    if va <= rva < va + sz:
                        return rp + (rva - va)
                return None

            off = rva_to_off(dbg_rva)
            if off is None:
                return None
            f.seek(off)
            for _ in range(min(dbg_sz // 28, 32)):
                ent = f.read(28)
                if len(ent) < 28:
                    break
                dtype = struct.unpack_from("<I", ent, 12)[0]
                sz_data, _, ptr_raw = struct.unpack_from("<III", ent, 16)
                if dtype == 2 and ptr_raw and 24 <= sz_data < 4096:
                    pos = f.tell()
                    f.seek(ptr_raw)
                    cv = f.read(sz_data)
                    f.seek(pos)
                    if cv[:4] == b"RSDS":
                        guid_raw = cv[4:20]
                        d1, d2, d3 = struct.unpack_from("<IHH", guid_raw, 0)
                        d4 = guid_raw[8:16]
                        age = struct.unpack_from("<I", cv, 20)[0]
                        raw_pdb = cv[24:].split(b"\0", 1)[0].decode("utf-8", "ignore")
                        pdb_base = raw_pdb.replace("\\", "/").split("/")[-1].strip()
                        if not pdb_base or not pdb_base.lower().endswith(".pdb"):
                            continue
                        key = (
                            f"{d1:08X}{d2:04X}{d3:04X}"
                            + "".join(f"{b:02X}" for b in d4)
                            + f"{age:X}"
                        )
                        return {
                            "arch": arch,
                            "is_clr": is_clr,
                            "pdb_name": pdb_base,
                            "guid_raw": guid_raw,
                            "age": age,
                            "key": key,
                        }
    except OSError:
        return None
    return None


def verify_pdb_guid(pdb_path: Path, expected_guid_raw: bytes) -> tuple[bool, str]:
    """Verify MSF 7.00 magic and match PDB Info Stream (stream 1) GUID."""
    try:
        with pdb_path.open("rb") as f:
            hdr = f.read(56)
            if len(hdr) < 56 or hdr[:32] != MSF7_MAGIC:
                return False, "not MSF 7.00"
            block_size, _, num_blocks, dir_bytes, _, block_map_addr = struct.unpack_from(
                "<IIIIII", hdr, 32
            )
            if block_size not in (512, 1024, 2048, 4096, 8192, 16384, 32768) or num_blocks == 0:
                return False, f"bad block_size={block_size}"
            if dir_bytes == 0 or dir_bytes > 64 * 1024 * 1024:
                return False, f"bad dir_bytes={dir_bytes}"

            dir_blocks_count = (dir_bytes + block_size - 1) // block_size
            f.seek(block_map_addr * block_size)
            dir_block_ids = struct.unpack(f"<{dir_blocks_count}I", f.read(4 * dir_blocks_count))

            dir_buf = bytearray()
            for bid in dir_block_ids:
                f.seek(bid * block_size)
                dir_buf.extend(f.read(block_size))
            dir_buf = dir_buf[:dir_bytes]

            if len(dir_buf) < 4:
                return False, "truncated stream dir"
            num_streams = struct.unpack_from("<I", dir_buf, 0)[0]
            if num_streams < 2 or len(dir_buf) < 4 + 4 * num_streams:
                return False, f"bad num_streams={num_streams}"
            stream_sizes = struct.unpack_from(f"<{num_streams}I", dir_buf, 4)

            # Find block list for stream 1 (PDB Info Stream).
            off = 4 + 4 * num_streams
            s0_size = stream_sizes[0]
            s0_blocks = 0 if s0_size == 0xFFFFFFFF else (s0_size + block_size - 1) // block_size
            off += 4 * s0_blocks
            s1_size = stream_sizes[1]
            if s1_size == 0xFFFFFFFF or s1_size < 28:
                return False, f"bad stream1 size={s1_size}"
            if off + 4 > len(dir_buf):
                return False, "truncated stream1 blocks"
            s1_first_block = struct.unpack_from("<I", dir_buf, off)[0]
            f.seek(s1_first_block * block_size)
            s1_hdr = f.read(28)
            if len(s1_hdr) < 28:
                return False, "truncated stream1"
            # Stream 1 header: Version(4), Signature(4), Age(4), Guid(16)
            pdb_guid_raw = s1_hdr[12:28]
            if pdb_guid_raw != expected_guid_raw:
                return False, "GUID mismatch"
            return True, "ok"
    except Exception as e:
        return False, f"parse error: {e}"


def extract_cab(cab_path: Path, out_path: Path) -> bool:
    for tool in ("cabextract", "7z", "bsdtar"):
        exe = shutil.which(tool)
        if not exe:
            continue
        with tempfile.TemporaryDirectory(prefix="kw-cab-") as td:
            if tool == "cabextract":
                cmd = [exe, "-q", "-d", td, str(cab_path)]
            elif tool == "7z":
                cmd = [exe, "e", "-y", f"-o{td}", str(cab_path)]
            else:
                cmd = [exe, "-xf", str(cab_path), "-C", td]
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if r.returncode == 0:
                files = [p for p in Path(td).rglob("*") if p.is_file()]
                if files:
                    shutil.move(str(files[0]), str(out_path))
                    return True
    return False


def download_url(url: str, dest: Path, timeout: int, retries: int = 3) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Microsoft-Symbol-Server/10.0.0.0",
            "Accept": "*/*",
        },
    )
    last_status, last_note = 0, "unknown"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    last_status, last_note = status, f"HTTP {status}"
                else:
                    with dest.open("wb") as out:
                        shutil.copyfileobj(resp, out, length=256 * 1024)
                    return 200, "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, "HTTP 404"
            last_status, last_note = e.code, f"HTTP {e.code}"
        except Exception as e:
            last_status, last_note = 0, str(e)
        if attempt + 1 < retries:
            time.sleep(min(15.0, (2.0**attempt) + (0.5 if last_status == 429 else 0.0)))
    return last_status, last_note


def fetch_pdb(
    server: str,
    pdb_name: str,
    key: str,
    guid_raw: bytes,
    cache_dir: Path,
    timeout: int,
) -> tuple[str, Path | None, str]:
    """Ensure PDB is in Kraftwerk's symsrv cache. Returns (status, path, note)."""
    final_path = cache_dir / pdb_name / key / pdb_name
    if final_path.is_file():
        ok, note = verify_pdb_guid(final_path, guid_raw)
        if ok:
            return "cached", final_path, "ok"
        final_path.unlink(missing_ok=True)

    final_path.parent.mkdir(parents=True, exist_ok=True)
    enc_pdb = urllib.parse.quote(pdb_name)
    base_url = server.rstrip("/")

    # 1. Try uncompressed .pdb
    tmp_path = final_path.with_suffix(".pdb.part")
    url = f"{base_url}/{enc_pdb}/{key}/{enc_pdb}"
    status, note = download_url(url, tmp_path, timeout)
    if status == 200:
        ok, vnote = verify_pdb_guid(tmp_path, guid_raw)
        if ok:
            tmp_path.replace(final_path)
            return "downloaded", final_path, "ok"
        tmp_path.unlink(missing_ok=True)
        return "invalid", None, vnote
    tmp_path.unlink(missing_ok=True)

    # 2. If 404, try compressed cabinet (.pd_)
    if status == 404 and pdb_name.lower().endswith(".pdb"):
        cab_name = pdb_name[:-1] + "_"
        enc_cab = urllib.parse.quote(cab_name)
        cab_url = f"{base_url}/{enc_pdb}/{key}/{enc_cab}"
        cab_tmp = final_path.with_suffix(".pd_.part")
        cstatus, cnote = download_url(cab_url, cab_tmp, timeout)
        if cstatus == 200:
            unpacked = final_path.with_suffix(".pdb.unpack")
            if extract_cab(cab_tmp, unpacked):
                cab_tmp.unlink(missing_ok=True)
                ok, vnote = verify_pdb_guid(unpacked, guid_raw)
                if ok:
                    unpacked.replace(final_path)
                    return "downloaded_cab", final_path, "ok"
                unpacked.unlink(missing_ok=True)
                return "invalid", None, vnote
            cab_tmp.unlink(missing_ok=True)
            unpacked.unlink(missing_ok=True)
            return "cab_failed", None, "could not unpack .pd_"
        cab_tmp.unlink(missing_ok=True)
        if cstatus == 404:
            return "not_found", None, "HTTP 404"
        return "error", None, cnote

    if status == 404:
        return "not_found", None, "HTTP 404"
    return "error", None, note


def free_gb(path: Path) -> float:
    check = path if path.exists() else path.parent
    while not check.exists() and check != check.parent:
        check = check.parent
    return shutil.disk_usage(check).free / (1024**3)


def scan_windows_dlls(
    windows_dir: Path,
    *,
    include_clr: bool,
    arches: set[str],
    skip_dirs: set[str],
    subdirs: list[str],
) -> list[dict[str, Any]]:
    roots = [windows_dir / s for s in subdirs] if subdirs else [windows_dir]
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for root in roots:
        if not root.exists():
            continue
        for dp, dns, fns in os.walk(root):
            rel = os.path.relpath(dp, windows_dir)
            top = rel.split(os.sep)[0] if rel != "." else "."
            if top in skip_dirs:
                dns[:] = []
                continue
            for fn in fns:
                if not fn.lower().endswith(".dll"):
                    continue
                fp = os.path.join(dp, fn)
                info = parse_pe_rsds(fp)
                if not info:
                    continue
                if not include_clr and info["is_clr"]:
                    continue
                if arches and info["arch"] not in arches:
                    continue
                dedup_key = (info["pdb_name"].lower(), info["key"])
                if dedup_key in seen:
                    continue
                try:
                    sz = os.path.getsize(fp)
                except OSError:
                    continue
                seen[dedup_key] = {
                    "source": fp,
                    "rel": os.path.relpath(fp, windows_dir),
                    "filename": fn,
                    "dll_bytes": sz,
                    **info,
                }
    # Prefer System32/SysWOW64 core DLLs first, then deterministic order.
    def sort_key(item: dict[str, Any]) -> tuple[int, str, str]:
        top = item["rel"].split(os.sep)[0].lower()
        prio = 0 if top == "system32" else (1 if top == "syswow64" else 2)
        return (prio, item["arch"], item["filename"].lower())

    return sorted(seen.values(), key=sort_key)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Collect Windows DLLs and download matching PDBs into Kraftwerk's cache"
    )
    ap.add_argument("--windows-dir", default="/mnt/windows/Windows",
                    help="Path to Windows directory")
    ap.add_argument("--out-dir", default="corpus-private/windows",
                    help="Output directory for collected DLLs and manifest.jsonl")
    ap.add_argument("--cache-dir", default=str(default_kraftwerk_cache()),
                    help="Kraftwerk PDB cache dir (default: ~/.cache/kraftwerk/debug)")
    ap.add_argument("--symbol-server", default="https://msdl.microsoft.com/download/symbols")
    ap.add_argument("--subdirs", nargs="*", default=[],
                    help="Restrict scan to these subdirs under --windows-dir (default: all non-cache)")
    ap.add_argument("--arch", nargs="*", default=["x64", "x86"],
                    help="Architectures to include (x64, x86, arm64)")
    ap.add_argument("--include-clr", action="store_true",
                    help="Also include .NET CLR assemblies")
    ap.add_argument("--no-copy-dlls", action="store_true",
                    help="Download PDBs only; record original /mnt/windows paths without copying DLLs")
    ap.add_argument("--jobs", "-j", type=int, default=48, help="Concurrent download workers")
    ap.add_argument("--timeout", type=int, default=60, help="Per-socket-read timeout (seconds)")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N candidate DLLs (0 = all)")
    ap.add_argument("--min-free-gb", type=float, default=12.0,
                    help="Stop cleanly if free disk space drops below this many GB")
    ap.add_argument("--retry-missing", action="store_true",
                    help="Re-try DLLs previously recorded as 404 in missing.jsonl")
    args = ap.parse_args()

    win_dir = Path(args.windows_dir)
    if not win_dir.is_dir():
        print(f"error: Windows directory not found: {win_dir}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.jsonl"
    missing_path = out_dir / "missing.jsonl"

    # Load previous progress for instant resume.
    done_keys: set[tuple[str, str]] = set()
    used_dll_names: dict[str, set[str]] = {}
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    done_keys.add((rec["pdb_name"].lower(), rec["key"]))
                    arch = rec.get("arch", "x64")
                    used_dll_names.setdefault(arch, set()).add(Path(rec["dll"]).name.lower())
                except Exception:
                    pass

    missing_keys: set[tuple[str, str]] = set()
    if not args.retry_missing and missing_path.is_file():
        with missing_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    missing_keys.add((rec["pdb_name"].lower(), rec["key"]))
                except Exception:
                    pass

    t0 = time.monotonic()
    print(f"Scanning {win_dir} for DLLs with RSDS PDB records...", flush=True)
    candidates = scan_windows_dlls(
        win_dir,
        include_clr=args.include_clr,
        arches=set(args.arch),
        skip_dirs=set(DEFAULT_SKIP_DIRS),
        subdirs=args.subdirs,
    )
    print(
        f"Found {len(candidates)} unique DLLs ({sum(c['dll_bytes'] for c in candidates)/1e9:.2f} GB) "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )

    todo = [
        c for c in candidates
        if (c["pdb_name"].lower(), c["key"]) not in done_keys
        and (c["pdb_name"].lower(), c["key"]) not in missing_keys
    ]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"Already collected: {len(done_keys)}, known missing: {len(missing_keys)}, "
        f"remaining to fetch: {len(todo)} (free disk: {free_gb(cache_dir):.1f} GB)",
        flush=True,
    )
    if not todo:
        return 0

    stop_event = threading.Event()
    write_lock = threading.Lock()
    counts = {
        "downloaded": 0,
        "downloaded_cab": 0,
        "cached": 0,
        "not_found": 0,
        "error": 0,
        "invalid": 0,
        "cab_failed": 0,
        "dll_bytes": 0,
        "pdb_bytes": 0,
    }

    manifest_f = manifest_path.open("a", encoding="utf-8")
    missing_f = missing_path.open("a", encoding="utf-8")

    def alloc_dll_dest(arch: str, filename: str, key: str) -> Path:
        arch_dir = out_dir / "dlls" / arch
        arch_dir.mkdir(parents=True, exist_ok=True)
        used = used_dll_names.setdefault(arch, set())
        name = filename
        if name.lower() in used:
            stem = Path(filename).stem
            suf = Path(filename).suffix
            name = f"{stem}_{key[:8]}{suf}"
        used.add(name.lower())
        return arch_dir / name

    def process_one(item: dict[str, Any]) -> None:
        if stop_event.is_set():
            return
        if free_gb(cache_dir) < args.min_free_gb or free_gb(out_dir) < args.min_free_gb:
            stop_event.set()
            return

        status, pdb_path, note = fetch_pdb(
            args.symbol_server,
            item["pdb_name"],
            item["key"],
            item["guid_raw"],
            cache_dir,
            args.timeout,
        )

        if pdb_path is not None:
            pdb_bytes = pdb_path.stat().st_size
            dll_dest_str = item["source"]
            if not args.no_copy_dlls:
                with write_lock:
                    dest = alloc_dll_dest(item["arch"], item["filename"], item["key"])
                if not dest.is_file():
                    shutil.copy2(item["source"], dest)
                dll_dest_str = str(dest)

            rec = {
                "dll": dll_dest_str,
                "source": item["source"],
                "rel": item["rel"],
                "arch": item["arch"],
                "dll_bytes": item["dll_bytes"],
                "pdb": str(pdb_path),
                "pdb_name": item["pdb_name"],
                "key": item["key"],
                "pdb_bytes": pdb_bytes,
                "status": status,
            }
            with write_lock:
                counts[status] += 1
                counts["dll_bytes"] += item["dll_bytes"]
                counts["pdb_bytes"] += pdb_bytes
                manifest_f.write(json.dumps(rec) + "\n")
                manifest_f.flush()
        else:
            rec = {
                "source": item["source"],
                "arch": item["arch"],
                "pdb_name": item["pdb_name"],
                "key": item["key"],
                "status": status,
                "note": note,
            }
            with write_lock:
                counts[status] = counts.get(status, 0) + 1
                if status == "not_found":
                    missing_f.write(json.dumps(rec) + "\n")
                    missing_f.flush()

    t_fetch = time.monotonic()
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = [ex.submit(process_one, item) for item in todo]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
            completed += 1
            if completed % 50 == 0 or completed == len(todo):
                ok_n = counts["downloaded"] + counts["downloaded_cab"] + counts["cached"]
                dt = max(0.1, time.monotonic() - t_fetch)
                rate = completed / dt
                print(
                    f"[{completed}/{len(todo)}] ok={ok_n} (dl={counts['downloaded']}, "
                    f"cab={counts['downloaded_cab']}, cached={counts['cached']}) "
                    f"404={counts['not_found']} err={counts['error']} "
                    f"pdbs={counts['pdb_bytes']/1e9:.2f}GB dlls={counts['dll_bytes']/1e9:.2f}GB "
                    f"free={free_gb(cache_dir):.1f}GB ({rate:.1f}/s)",
                    flush=True,
                )

    manifest_f.close()
    missing_f.close()

    if stop_event.is_set():
        print(
            f"STOPPED EARLY: free disk space dropped below --min-free-gb={args.min_free_gb:.1f} GB.",
            file=sys.stderr,
        )
        return 2

    ok_n = counts["downloaded"] + counts["downloaded_cab"] + counts["cached"]
    print(
        f"Done in {time.monotonic() - t_fetch:.1f}s: {ok_n} DLLs with valid PDBs "
        f"({counts['pdb_bytes']/1e9:.2f} GB PDBs, {counts['dll_bytes']/1e9:.2f} GB DLLs), "
        f"{counts['not_found']} not on MS symbol server, {counts['error']} transient errors.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
