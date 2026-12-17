#!/usr/bin/env python3
"""Build a multi-version OSS C/C++ corpus (CVE-boundary release tags) and extract
stripped pseudo-C + optimized LLVM IR with kraftwerk-extract.

Designed for Phase 3 (Model B contrastive function-embedding training and
local multi-version OSS indexing for direct CVE version spotting).

Resumable: skips already-extracted (project, version, compiler, opt) variants.
Memory-safe: enforces per-child RLIMIT_AS and bounded worker concurrency so it
can run safely on CPU alongside GPU training.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import build_oss_corpus as boc  # noqa: E402

# Curated historical + CVE-boundary release tags per project.
# Tuple format: (normalized_version, git_tag)
MULTI_VERSION_TAGS: dict[str, list[tuple[str, str]]] = {
    "zlib": [
        ("1.2.11", "v1.2.11"),
        ("1.2.12", "v1.2.12"),
        ("1.2.13", "v1.2.13"),
        ("1.3.1", "v1.3.1"),
    ],
    "libwebp": [
        ("1.2.4", "v1.2.4"),
        ("1.3.1", "v1.3.1"),   # CVE-2023-4863 (BuildHuffmanTable)
        ("1.3.2", "v1.3.2"),   # fixed
        ("1.5.0", "v1.5.0"),
    ],
    "libpng": [
        ("1.6.37", "v1.6.37"),
        ("1.6.39", "v1.6.39"),
        ("1.6.43", "v1.6.43"),
        ("1.6.47", "v1.6.47"),
    ],
    "libexpat": [
        ("2.4.1", "R_2_4_1"),  # CVE-2022-25235 / 25236
        ("2.4.8", "R_2_4_8"),  # CVE-2022-40674
        ("2.5.0", "R_2_5_0"),  # CVE-2024-45491 / 45492
        ("2.6.4", "R_2_6_4"),
    ],
    "libjpeg-turbo": [
        ("2.1.5.1", "2.1.5.1"),
        ("3.0.1", "3.0.1"),
        ("3.0.4", "3.0.4"),
        ("3.1.0", "3.1.0"),
    ],
    "curl": [
        ("7.88.1", "curl-7_88_1"),  # CVE-2023-38545
        ("8.4.0", "curl-8_4_0"),    # fixed
        ("8.7.1", "curl-8_7_1"),
        ("8.11.1", "curl-8_11_1"),
    ],
    "openssl": [
        ("1.1.1w", "OpenSSL_1_1_1w"),
        ("3.0.7", "openssl-3.0.7"),
        ("3.0.15", "openssl-3.0.15"),
        ("3.3.2", "openssl-3.3.2"),
    ],
    "freetype": [
        ("2.12.1", "VER-2-12-1"),
        ("2.13.0", "VER-2-13-0"),
        ("2.13.2", "VER-2-13-2"),
        ("2.13.3", "VER-2-13-3"),
    ],
    "libarchive": [
        ("3.6.2", "v3.6.2"),
        ("3.7.2", "v3.7.2"),
        ("3.7.7", "v3.7.7"),
        ("3.8.5", "v3.8.5"),
    ],
    "pcre2": [
        ("10.40", "pcre2-10.40"),
        ("10.42", "pcre2-10.42"),
        ("10.44", "pcre2-10.44"),
        ("10.45", "pcre2-10.45"),
    ],
    "lz4": [
        ("1.9.3", "v1.9.3"),
        ("1.9.4", "v1.9.4"),
        ("1.10.0", "v1.10.0"),
    ],
    "xz": [
        ("5.4.6", "v5.4.6"),
        ("5.6.2", "v5.6.2"),
        ("5.6.4", "v5.6.4"),
    ],
    "nghttp2": [
        ("1.55.1", "v1.55.1"),  # CVE-2023-44487
        ("1.57.0", "v1.57.0"),
        ("1.61.0", "v1.61.0"),
        ("1.64.0", "v1.64.0"),
    ],
    "c-ares": [
        ("1.19.1", "cares-1_19_1"),
        ("1.27.0", "cares-1_27_0"),
        ("1.34.4", "v1.34.4"),
    ],
    "cjson": [
        ("1.7.15", "v1.7.15"),
        ("1.7.17", "v1.7.17"),
        ("1.7.18", "v1.7.18"),
    ],
    "sqlite": [
        ("3.40.1", "version-3.40.1"),
        ("3.43.2", "version-3.43.2"),
        ("3.45.3", "version-3.45.3"),
        ("3.47.2", "version-3.47.2"),
    ],
    "wolfssl": [
        ("5.6.3", "v5.6.3-stable"),
        ("5.6.6", "v5.6.6-stable"),
        ("5.7.2", "v5.7.2-stable"),
        ("5.7.6", "v5.7.6-stable"),
    ],
    "libxml2": [
        ("2.10.4", "v2.10.4"),
        ("2.11.7", "v2.11.7"),
        ("2.12.9", "v2.12.9"),
        ("2.13.5", "v2.13.5"),
    ],
    "brotli": [
        ("1.0.9", "v1.0.9"),
        ("1.1.0", "v1.1.0"),
    ],
    "libuv": [
        ("1.44.2", "v1.44.2"),
        ("1.46.0", "v1.46.0"),
        ("1.48.0", "v1.48.0"),
        ("1.49.2", "v1.49.2"),
    ],
    "lua": [
        ("5.4.4", "v5.4.4"),
        ("5.4.6", "v5.4.6"),
        ("5.4.7", "v5.4.7"),
    ],
    "libyaml": [
        ("0.2.2", "0.2.2"),
        ("0.2.5", "0.2.5"),
    ],
}


def ensure_repo(proj: dict[str, Any], src_root: Path) -> Path | None:
    dst = src_root / proj["name"]
    if dst.is_dir() and (dst / ".git").exists():
        return dst
    shutil.rmtree(dst, ignore_errors=True)
    # Minimal bare-ish init; we fetch only the exact tags we need with --depth 1.
    dst.mkdir(parents=True, exist_ok=True)
    ok, out = boc.run_cmd(["git", "init"], dst, timeout=30)
    if not ok:
        print(f"  [git init FAIL] {proj['name']}: {out.strip()}", flush=True)
        return None
    ok, out = boc.run_cmd(["git", "remote", "add", "origin", proj["url"]], dst, timeout=30)
    if not ok:
        print(f"  [git remote FAIL] {proj['name']}: {out.strip()}", flush=True)
        return None
    return dst


def checkout_tag(repo_dir: Path, tag: str) -> bool:
    ok, out = boc.run_cmd(
        ["git", "fetch", "--depth", "1", "origin", f"refs/tags/{tag}"],
        repo_dir,
        timeout=240,
    )
    if not ok:
        print(f"    [git fetch FAIL] {repo_dir.name}@{tag}: {out.strip()[-180:]}", flush=True)
        return False
    ok, out = boc.run_cmd(["git", "checkout", "-f", "FETCH_HEAD"], repo_dir, timeout=60)
    if not ok:
        print(f"    [git checkout FAIL] {repo_dir.name}@{tag}: {out.strip()[-180:]}", flush=True)
        return False
    boc.run_cmd(["git", "clean", "-fdx"], repo_dir, timeout=60)
    return True


def build_tag_variant(
    proj: dict[str, Any],
    src_dir: Path,
    build_dir: Path,
    cc: str,
    cxx: str,
    opt: str,
    jobs: int,
) -> list[Path]:
    # Clone project dict and make older tags compile cleanly on modern CMake/GCC/Clang.
    p = dict(proj)
    extra = list(p.get("extra", []))
    if p["kind"] == "cmake":
        if not any("CMAKE_POLICY_VERSION_MINIMUM" in x for x in extra):
            extra.append("-DCMAKE_POLICY_VERSION_MINIMUM=3.5")
        extra.append("-DCMAKE_C_FLAGS_RELWITHDEBINFO=")
        extra.append("-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=")
        # Avoid -Werror failures on historical tags with newer GCC/Clang.
        extra.append("-DCMAKE_COMPILE_WARNING_AS_ERROR=OFF")
        if p["name"] == "curl":
            # Avoid system OpenSSL 4.x API breaks on historical curl tags.
            extra += ["-DCURL_USE_OPENSSL=OFF", "-DBUILD_CURL_EXE=OFF", "-DCURL_USE_LIBSSH2=OFF", "-DUSE_LIBIDN2=OFF"]
    p["extra"] = extra

    # Patch CFLAGS temporarily by delegating with -Wno-error in opt string
    opt_safe = f"{opt} -Wno-error -Wno-implicit-function-declaration"
    bins = boc.build_variant(p, src_dir, build_dir, cc, cxx, opt_safe, jobs)
    # Prefer shared libraries (.so) when produced so test/example wrappers don't bloat the index.
    sos = [b for b in bins if ".so" in b.name]
    return sos if sos else bins


def extract_binary(
    extractor: Path,
    binary: Path,
    out_jsonl: Path,
    project: str,
    version: str,
    compiler_tag: str,
    include_ir: bool,
    mem_limit_gb: int,
    timeout_s: int,
) -> tuple[bool, int, str]:
    part = out_jsonl.with_suffix(".jsonl.part")
    tmp_dir = tempfile.mkdtemp(prefix="kw-mv-")

    def _limits() -> None:
        lim = mem_limit_gb * 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))

    cmd = [
        str(extractor),
        str(binary),
        "-o", str(part),
        "--project", project,
        "--compiler", f"{version}:{compiler_tag}",
        "--mask-callees", "1.0",
        "--min-ops", "5",
        "--max-code-chars", "12000",
        "-j", "1",
    ]
    if include_ir:
        cmd.append("--include-ir")

    env = os.environ.copy()
    env["TMPDIR"] = tmp_dir
    try:
        r = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            preexec_fn=_limits,
        )
        if r.returncode != 0 or not part.is_file():
            part.unlink(missing_ok=True)
            return False, 0, (r.stdout or "").strip()[-240:]
        # Count lines & tag explicit version/opt fields onto each record.
        tmp_tagged = out_jsonl.with_suffix(".jsonl.tagged")
        n = 0
        with part.open("r", encoding="utf-8") as fin, tmp_tagged.open("w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["version"] = version
                rec["build_config"] = compiler_tag
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        part.unlink(missing_ok=True)
        tmp_tagged.replace(out_jsonl)
        return True, n, ""
    except subprocess.TimeoutExpired:
        part.unlink(missing_ok=True)
        return False, 0, f"timeout>{timeout_s}s"
    except Exception as e:
        part.unlink(missing_ok=True)
        return False, 0, str(e)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & extract multi-version OSS corpus for Model B / CVE spotting")
    ap.add_argument("--out-dir", default="corpus-private/oss-multiversion")
    ap.add_argument("--extractor", default="build-full/bin/kraftwerk-extract")
    ap.add_argument("--projects", nargs="*", default=[], help="Restrict to these project names")
    ap.add_argument("--configs", nargs="*", default=["gcc:-O2", "clang:-O2", "gcc:-Os"],
                    help="Compiler:opt pairs")
    ap.add_argument("--jobs", "-j", type=int, default=8, help="Build parallelism (kept modest for GPU coexistence)")
    ap.add_argument("--include-ir", action="store_true", default=True)
    ap.add_argument("--no-ir", action="store_true", help="Disable --include-ir")
    ap.add_argument("--mem-limit-gb", type=int, default=4)
    ap.add_argument("--extract-timeout", type=int, default=180)
    ap.add_argument("--keep-bins", action="store_true", default=True,
                    help="Keep compiled ELF binaries for end-to-end CVE/OssIndex testing")
    args = ap.parse_args()

    include_ir = args.include_ir and not args.no_ir
    out_dir = Path(args.out_dir).resolve()
    extractor = Path(args.extractor).resolve()
    if not extractor.is_file():
        print(f"ERROR: extractor not found: {extractor}", file=sys.stderr)
        return 1

    src_root = out_dir / "src"
    bld_root = out_dir / "build"
    bin_root = out_dir / "bin"
    ext_root = out_dir / "extracted"
    for d in (src_root, bld_root, bin_root, ext_root):
        d.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    proj_map = {p["name"]: p for p in boc.PROJECTS}
    selected = list(MULTI_VERSION_TAGS.keys())
    if args.projects:
        want = set(args.projects)
        selected = [p for p in selected if p in want]

    parsed_configs: list[tuple[str, str, str]] = []
    for spec in args.configs:
        cc, opt = spec.split(":", 1)
        cxx = "g++" if cc == "gcc" else "clang++"
        parsed_configs.append((cc, cxx, opt))

    t_start = time.time()
    total_bins = 0
    total_funcs = 0
    skipped = 0

    for pname in selected:
        proj = proj_map[pname]
        versions = MULTI_VERSION_TAGS[pname]
        print(f"\n=== {pname} ({len(versions)} versions x {len(parsed_configs)} configs) ===", flush=True)
        repo_dir = ensure_repo(proj, src_root)
        if repo_dir is None:
            continue

        for ver, tag in versions:
            # Check if all configs already extracted for this (project, version).
            marker = ext_root / f".done__{pname}__{ver}"
            if marker.is_file():
                skipped += 1
                print(f"  [skip] {pname} {ver} (already done)", flush=True)
                continue

            if not checkout_tag(repo_dir, tag):
                continue

            ver_ok_any = False
            for cc, cxx, opt in parsed_configs:
                cfg_tag = f"{cc}_{opt.lstrip('-')}"
                bdir = bld_root / f"{pname}-{ver}-{cfg_tag}"
                t0 = time.time()
                bins = build_tag_variant(proj, repo_dir, bdir, cc, cxx, opt, args.jobs)
                dt_build = time.time() - t0
                if not bins:
                    print(f"  [{pname} {ver} {cfg_tag}] build produced 0 DWARF ELFs ({dt_build:.1f}s)", flush=True)
                    shutil.rmtree(bdir, ignore_errors=True)
                    continue

                dst_bin_dir = bin_root / pname / ver / cfg_tag
                dst_bin_dir.mkdir(parents=True, exist_ok=True)
                for b in bins:
                    dst_bin = dst_bin_dir / b.name
                    shutil.copy2(b, dst_bin)
                    out_jsonl = ext_root / f"{pname}__{ver}__{cfg_tag}__{b.name}.jsonl"
                    t1 = time.time()
                    ok, nfuncs, err = extract_binary(
                        extractor=extractor,
                        binary=dst_bin,
                        out_jsonl=out_jsonl,
                        project=pname,
                        version=ver,
                        compiler_tag=f"{cc}-{opt.lstrip('-')}",
                        include_ir=include_ir,
                        mem_limit_gb=args.mem_limit_gb,
                        timeout_s=args.extract_timeout,
                    )
                    dt_ext = time.time() - t1
                    if ok:
                        ver_ok_any = True
                        total_bins += 1
                        total_funcs += nfuncs
                        rec = {
                            "project": pname,
                            "version": ver,
                            "tag": tag,
                            "compiler": cc,
                            "opt": opt,
                            "binary": str(dst_bin),
                            "jsonl": str(out_jsonl),
                            "functions": nfuncs,
                            "build_s": round(dt_build, 1),
                            "extract_s": round(dt_ext, 1),
                        }
                        with manifest_path.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(rec) + "\n")
                        print(
                            f"  [{pname} {ver} {cfg_tag}] {b.name}: {nfuncs} funcs "
                            f"(build {dt_build:.1f}s, extract {dt_ext:.1f}s)",
                            flush=True,
                        )
                    else:
                        print(
                            f"  [{pname} {ver} {cfg_tag}] {b.name}: EXTRACT FAIL ({err})",
                            flush=True,
                        )
                    if not args.keep_bins:
                        dst_bin.unlink(missing_ok=True)

                shutil.rmtree(bdir, ignore_errors=True)

            if ver_ok_any:
                marker.write_text(f"{tag}\n", encoding="utf-8")

    elapsed = time.time() - t_start
    print(
        f"\nDONE in {elapsed/60:.1f}m: {total_bins} binaries extracted, "
        f"{total_funcs:,} functions total ({skipped} project-versions skipped).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
