#!/usr/bin/env python3
"""Clone and build a diverse C/C++ OSS corpus with full DWARF `-g` debug info.

Builds each project across multiple compilers and optimization levels (default:
`gcc -O2 -g` and `clang -O1 -g`, plus optional `-Os -g`) into linked ELF shared
libraries / executables, copies them into `corpus-private/oss/bin/`, cleans heavy
build directories, and writes `corpus-private/oss/manifest.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Curated C/C++ open-source projects covering compression, crypto, parsing,
# networking, databases, scripting/VMs, and systems programming.
PROJECTS: list[dict[str, Any]] = [
    # Compression
    {"name": "zlib", "url": "https://github.com/madler/zlib.git", "kind": "cmake", "extra": []},
    {"name": "zstd", "url": "https://github.com/facebook/zstd.git", "kind": "cmake", "subdir": "build/cmake",
     "extra": ["-DZSTD_BUILD_PROGRAMS=ON", "-DZSTD_BUILD_SHARED=ON", "-DZSTD_BUILD_STATIC=OFF", "-DZSTD_BUILD_TESTS=OFF"]},
    {"name": "lz4", "url": "https://github.com/lz4/lz4.git", "kind": "cmake", "subdir": "build/cmake",
     "extra": ["-DLZ4_BUILD_CLI=ON", "-DBUILD_SHARED_LIBS=ON"]},
    {"name": "brotli", "url": "https://github.com/google/brotli.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DBROTLI_DISABLE_TESTS=ON"]},
    {"name": "xz", "url": "https://github.com/tukaani-project/xz.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DBUILD_TESTING=OFF"]},
    # Crypto / TLS
    {"name": "mbedtls", "url": "https://github.com/Mbed-TLS/mbedtls.git", "kind": "cmake",
     "submodules": True,
     "extra": ["-DUSE_SHARED_MBEDTLS_LIBRARY=ON", "-DUSE_STATIC_MBEDTLS_LIBRARY=OFF", "-DENABLE_TESTING=OFF", "-DENABLE_PROGRAMS=OFF"]},
    {"name": "wolfssl", "url": "https://github.com/wolfSSL/wolfssl.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DWOLFSSL_EXAMPLES=OFF", "-DWOLFSSL_CRYPT_TESTS=OFF"]},
    {"name": "openssl", "url": "https://github.com/openssl/openssl.git", "kind": "openssl"},
    # Parsing / Formats / Media
    {"name": "libexpat", "url": "https://github.com/libexpat/libexpat.git", "kind": "cmake", "subdir": "expat",
     "extra": ["-DEXPAT_SHARED_LIBS=ON", "-DEXPAT_BUILD_TESTS=OFF", "-DEXPAT_BUILD_EXAMPLES=OFF", "-DEXPAT_BUILD_DOCS=OFF"]},
    {"name": "cjson", "url": "https://github.com/DaveGamble/cJSON.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DENABLE_CJSON_TEST=OFF", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"]},
    {"name": "yyjson", "url": "https://github.com/ibireme/yyjson.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON"]},
    {"name": "libpng", "url": "https://github.com/pnggroup/libpng.git", "kind": "cmake",
     "extra": ["-DPNG_SHARED=ON", "-DPNG_STATIC=OFF", "-DPNG_TESTS=OFF", "-DPNG_TOOLS=OFF"]},
    {"name": "libjpeg-turbo", "url": "https://github.com/libjpeg-turbo/libjpeg-turbo.git", "kind": "cmake",
     "extra": ["-DENABLE_SHARED=ON", "-DENABLE_STATIC=OFF", "-DWITH_TURBOJPEG=ON"]},
    {"name": "libwebp", "url": "https://github.com/webmproject/libwebp.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DWEBP_BUILD_ANIM_UTILS=OFF", "-DWEBP_BUILD_CWEBP=OFF", "-DWEBP_BUILD_DWEBP=OFF", "-DWEBP_BUILD_EXTRAS=OFF"]},
    {"name": "tinyxml2", "url": "https://github.com/leethomason/tinyxml2.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-Dtinyxml2_BUILD_TESTING=OFF"]},
    {"name": "libxml2", "url": "https://github.com/GNOME/libxml2.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DLIBXML2_WITH_TESTS=OFF", "-DLIBXML2_WITH_PYTHON=OFF", "-DLIBXML2_WITH_PROGRAMS=OFF", "-DLIBXML2_WITH_LZMA=OFF", "-DLIBXML2_WITH_ZLIB=OFF"]},
    {"name": "libyaml", "url": "https://github.com/yaml/libyaml.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DCMAKE_POLICY_VERSION_MINIMUM=3.5"]},
    {"name": "freetype", "url": "https://github.com/freetype/freetype.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DFT_DISABLE_HARFBUZZ=ON", "-DFT_DISABLE_BROTLI=ON"]},
    # Networking / Regex / Async
    {"name": "pcre2", "url": "https://github.com/PCRE2Project/pcre2.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DPCRE2_BUILD_TESTS=OFF", "-DPCRE2_BUILD_PCRE2GREP=ON"]},
    {"name": "libuv", "url": "https://github.com/libuv/libuv.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DLIBUV_BUILD_TESTS=OFF"]},
    {"name": "nghttp2", "url": "https://github.com/nghttp2/nghttp2.git", "kind": "cmake",
     "extra": ["-DENABLE_LIB_ONLY=ON", "-DBUILD_SHARED_LIBS=ON", "-DBUILD_STATIC_LIBS=OFF", "-DENABLE_DOC=OFF"]},
    {"name": "c-ares", "url": "https://github.com/c-ares/c-ares.git", "kind": "cmake",
     "extra": ["-DCARES_SHARED=ON", "-DCARES_STATIC=OFF", "-DCARES_BUILD_TESTS=OFF", "-DCARES_BUILD_TOOLS=OFF"]},
    {"name": "curl", "url": "https://github.com/curl/curl.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DBUILD_TESTING=OFF", "-DBUILD_CURL_EXE=ON", "-DCURL_USE_LIBPSL=OFF"]},
    # Databases / Scripting / Core
    {"name": "lua", "url": "https://github.com/lua/lua.git", "kind": "lua"},
    {"name": "quickjs", "url": "https://github.com/bellard/quickjs.git", "kind": "make_bin",
     "targets": ["qjs", "qjsc"]},
    {"name": "lmdb", "url": "https://github.com/LMDB/lmdb.git", "kind": "lmdb"},
    {"name": "xxhash", "url": "https://github.com/Cyan4973/xxHash.git", "kind": "cmake", "subdir": "build/cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DXXHASH_BUILD_XXHSUM=ON"]},
    {"name": "libarchive", "url": "https://github.com/libarchive/libarchive.git", "kind": "cmake",
     "extra": ["-DBUILD_SHARED_LIBS=ON", "-DENABLE_TEST=OFF", "-DENABLE_TAR=OFF", "-DENABLE_CPIO=OFF", "-DENABLE_CAT=OFF"]},
    {"name": "sqlite", "url": "https://github.com/sqlite/sqlite.git", "kind": "sqlite"},
]

CONFIGS = [
    ("gcc", "g++", "-O2"),
    ("clang", "clang++", "-O1"),
    ("gcc", "g++", "-Os"),
]


def is_elf_with_dwarf(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with path.open("rb") as f:
            hdr = f.read(20)
        if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
            return False
        # e_type: ET_EXEC (2) or ET_DYN (3); skip ET_REL (1)
        e_type = int.from_bytes(hdr[16:18], "little")
        if e_type not in (2, 3):
            return False
    except OSError:
        return False
    # Quick check for .debug_info section via readelf
    r = subprocess.run(["readelf", "-S", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return ".debug_info" in r.stdout


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str] | None = None, timeout: int = 600) -> tuple[bool, str]:
    try:
        r = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return r.returncode == 0, r.stdout[-800:]
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s"
    except Exception as e:
        return False, str(e)


def clone_project(proj: dict[str, Any], src_root: Path) -> Path | None:
    dst = src_root / proj["name"]
    if dst.is_dir() and any(dst.iterdir()):
        return dst
    cmd = ["git", "clone", "--depth", "1"]
    if proj.get("submodules"):
        cmd += ["--recurse-submodules", "--shallow-submodules"]
    cmd += [proj["url"], str(dst)]
    ok, out = run_cmd(cmd, src_root, timeout=300)
    if not ok:
        print(f"  [clone FAIL] {proj['name']}: {out.strip()[:200]}", flush=True)
        shutil.rmtree(dst, ignore_errors=True)
        return None
    return dst


def build_variant(
    proj: dict[str, Any],
    src_dir: Path,
    build_dir: Path,
    cc: str,
    cxx: str,
    opt: str,
    jobs: int,
) -> list[Path]:
    shutil.rmtree(build_dir, ignore_errors=True)
    build_dir.mkdir(parents=True, exist_ok=True)
    kind = proj["kind"]
    cflags = f"{opt} -g -gdwarf-4 -fno-omit-frame-pointer"
    env = os.environ.copy()
    env["CC"] = cc
    env["CXX"] = cxx
    env["CFLAGS"] = cflags
    env["CXXFLAGS"] = cflags

    if kind == "cmake":
        cmake_src = src_dir / proj["subdir"] if proj.get("subdir") else src_dir
        cfg_cmd = [
            "cmake", "-G", "Ninja", "-S", str(cmake_src), "-B", str(build_dir),
            f"-DCMAKE_C_COMPILER={cc}",
            f"-DCMAKE_CXX_COMPILER={cxx}",
            f"-DCMAKE_C_FLAGS={cflags}",
            f"-DCMAKE_CXX_FLAGS={cflags}",
            "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
            *proj.get("extra", []),
        ]
        ok, out = run_cmd(cfg_cmd, build_dir, env=env, timeout=180)
        if not ok:
            print(f"    [cmake FAIL] {proj['name']} ({cc} {opt}): {out.strip().splitlines()[-1] if out.strip() else ''}", flush=True)
            return []
        ok, out = run_cmd(["ninja", "-j", str(jobs)], build_dir, env=env, timeout=600)
        if not ok:
            print(f"    [ninja FAIL] {proj['name']} ({cc} {opt}): {out.strip().splitlines()[-1] if out.strip() else ''}", flush=True)
            # Still harvest any targets that succeeded before a failing optional target.

    elif kind == "openssl":
        ok, out = run_cmd(
            [str(src_dir / "Configure"), "linux-x86_64", "shared", "no-tests",
             f"CFLAGS={cflags}"],
            build_dir, env=env, timeout=180,
        )
        if not ok:
            print(f"    [openssl cfg FAIL] ({cc} {opt}): {out.strip().splitlines()[-1] if out.strip() else ''}", flush=True)
            return []
        run_cmd(["make", f"-j{jobs}", "build_libs"], build_dir, env=env, timeout=600)

    elif kind == "lua":
        # Lua is a flat directory of C files: compile directly into liblua.so!
        c_files = sorted(
            str(p) for p in src_dir.glob("*.c")
            if p.name not in ("lua.c", "luac.c", "onelua.c")
        )
        if not c_files:
            return []
        out_so = build_dir / "liblua.so"
        cmd = [cc, *cflags.split(), "-fPIC", "-shared", "-DLUA_USE_LINUX", *c_files, "-lm", "-ldl", "-o", str(out_so)]
        ok, out = run_cmd(cmd, build_dir, env=env, timeout=180)
        if not ok:
            print(f"    [lua FAIL] ({cc} {opt}): {out.strip().splitlines()[-1] if out.strip() else ''}", flush=True)
            return []

    elif kind == "lmdb":
        lmdb_src = src_dir / "libraries" / "liblmdb"
        out_so = build_dir / "liblmdb.so"
        cmd = [cc, *cflags.split(), "-fPIC", "-shared", str(lmdb_src / "mdb.c"), str(lmdb_src / "midl.c"), "-lpthread", "-o", str(out_so)]
        ok, out = run_cmd(cmd, build_dir, env=env, timeout=180)
        if not ok:
            print(f"    [lmdb FAIL] ({cc} {opt}): {out.strip().splitlines()[-1] if out.strip() else ''}", flush=True)
            return []

    elif kind == "make_bin":
        work = build_dir / "src"
        shutil.copytree(src_dir, work)
        # Override CC and CFLAGS cleanly via make args
        run_cmd(["make", f"-j{jobs}", f"CC={cc}", f"CFLAGS={cflags} -D_GNU_SOURCE -DCONFIG_VERSION=\\\"2025\\\"", *proj.get("targets", [])], work, env=env, timeout=300)

    elif kind == "sqlite":
        ok, out = run_cmd([str(src_dir / "configure"), "--disable-tcl"], build_dir, env=env, timeout=180)
        if ok:
            run_cmd(["make", f"-j{jobs}", "sqlite3.c"], build_dir, env=env, timeout=300)
        amalg = build_dir / "sqlite3.c"
        if amalg.is_file():
            out_so = build_dir / "libsqlite3.so"
            run_cmd(
                [cc, *cflags.split(), "-fPIC", "-shared", "-DSQLITE_ENABLE_FTS5", "-DSQLITE_ENABLE_JSON1",
                 str(amalg), "-lpthread", "-ldl", "-lm", "-o", str(out_so)],
                build_dir, env=env, timeout=300,
            )

    # Harvest linked ELF binaries with .debug_info
    found: list[Path] = []
    seen_names: set[str] = set()
    for p in sorted(build_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if "CMakeFiles" in p.parts:
            continue
        if p.stat().st_size < 16_000:
            continue
        if is_elf_with_dwarf(p):
            # Deduplicate versioned .so copies (e.g. libz.so.1.3.1)
            key = p.name.split(".so")[0] + (".so" if ".so" in p.name else "")
            if key in seen_names:
                continue
            seen_names.add(key)
            found.append(p)
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description="Build diverse OSS C/C++ corpus with DWARF -g")
    ap.add_argument("--out-dir", default="corpus-private/oss")
    ap.add_argument("--jobs", "-j", type=int, default=max(1, (os.cpu_count() or 8) - 4))
    ap.add_argument("--projects", nargs="*", default=[], help="Restrict to these project names")
    ap.add_argument("--configs", nargs="*", default=["gcc:-O2", "clang:-O1", "gcc:-Os"],
                    help="Compiler:opt pairs (e.g. gcc:-O2 clang:-O1 gcc:-Os)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    src_root = out_dir / "src"
    bld_root = out_dir / "build"
    bin_root = out_dir / "bin"
    for d in (src_root, bld_root, bin_root):
        d.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.jsonl"
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if Path(rec["binary"]).is_file():
                existing[(rec["project"], rec["variant"] + "/" + Path(rec["binary"]).name)] = rec

    parsed_cfgs: list[tuple[str, str, str]] = []
    for c in args.configs:
        cc, opt = c.split(":", 1)
        cxx = "clang++" if cc == "clang" else "g++"
        parsed_cfgs.append((cc, cxx, opt))

    selected = [p for p in PROJECTS if not args.projects or p["name"] in args.projects]
    t0 = time.monotonic()

    for idx, proj in enumerate(selected, 1):
        name = proj["name"]
        print(f"[{idx}/{len(selected)}] {name}...", flush=True)
        src_dir = clone_project(proj, src_root)
        if src_dir is None:
            continue

        for cc, cxx, opt in parsed_cfgs:
            variant = f"{cc}{opt}"
            dest_dir = bin_root / name / variant
            # Skip if already built and recorded
            if dest_dir.is_dir() and any(dest_dir.iterdir()):
                print(f"  {variant}: already built ({len(list(dest_dir.iterdir()))} bins)", flush=True)
                continue

            bdir = bld_root / name / variant
            t1 = time.monotonic()
            bins = build_variant(proj, src_dir, bdir, cc, cxx, opt, args.jobs)
            if bins:
                dest_dir.mkdir(parents=True, exist_ok=True)
                for b in bins:
                    dst = dest_dir / b.name
                    shutil.copy2(b, dst)
                    rec = {
                        "project": f"oss_{name}",
                        "name": name,
                        "variant": variant,
                        "compiler": f"{cc}{opt}",
                        "binary": str(dst),
                        "bytes": dst.stat().st_size,
                    }
                    existing[(rec["project"], variant + "/" + dst.name)] = rec
                print(
                    f"  {variant}: {len(bins)} ELF(s) with DWARF "
                    f"({sum(b.stat().st_size for b in bins)/1e6:.1f} MB) in {time.monotonic()-t1:.1f}s",
                    flush=True,
                )
            else:
                print(f"  {variant}: 0 binaries", flush=True)
            shutil.rmtree(bdir, ignore_errors=True)

    # Write clean deduplicated manifest
    with manifest_path.open("w", encoding="utf-8") as mf:
        for rec in sorted(existing.values(), key=lambda r: (r["project"], r["variant"], r["binary"])):
            mf.write(json.dumps(rec) + "\n")

    total_sz = sum(r["bytes"] for r in existing.values())
    projs_ok = len({r["project"] for r in existing.values()})
    print(
        f"\nDone in {time.monotonic()-t0:.1f}s: {len(existing)} DWARF ELF binaries across "
        f"{projs_ok} OSS projects ({total_sz/1e6:.1f} MB) -> {manifest_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
