#!/usr/bin/env python3
"""Build a local SQLite OSS function & version index (`oss-index.db`) from
extracted multi-version JSONL files (for Kraftwerk's C++ OssIndex & CVE.cpp).

Feature normalization (`canonicalize_pseudo_c`, `short_sha256_hex`, `simhash64`,
`extract_rare_constants`, `extract_string_literals`) matches
`lib/Service/OssIndex.cpp` byte-for-byte.

Optionally computes Model B semantic embeddings via an OpenAI-compatible
`/v1/embeddings` endpoint (`--embedding-endpoint`) or local SentenceTransformers
checkpoint (`--st-model`) and stores them as int8-quantized unit vectors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import struct
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any


def _is_ident(c: str) -> bool:
    return c.isalnum() or c == "_"


def _is_hex(s: str) -> bool:
    return bool(s) and all(c in "0123456789abcdefABCDEF" for c in s)


def _is_dec(s: str) -> bool:
    return bool(s) and s.isdigit()


def _is_trivial_const(v: int) -> bool:
    u = -v if v < 0 else v
    if u < 0x100 or u > 0xFFFFFFFF:
        return True
    if (u & (u - 1)) == 0:
        return True
    if ((u + 1) & u) == 0:
        return True
    if (u % 4096) == 0:
        return True
    return False


def _fnv1a64(s: str) -> int:
    h = 14695981039346656037
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def canonicalize_pseudo_c(code: str) -> str:
    """Must match kraftwerk::service::canonicalizePseudoC byte-for-byte."""
    body = code
    pos = 0
    n_all = len(code)
    while pos < n_all:
        nl = code.find("\n", pos)
        end = n_all if nl == -1 else nl
        line = code[pos:end].strip()
        nxt = n_all if nl == -1 else nl + 1
        if (
            line
            and not line.startswith("//")
            and not line.startswith("#")
            and not line.startswith("static inline")
            and "(" in line
            and line.endswith("{")
        ):
            body = code[nxt:]
            break
        pos = nxt

    out: list[str] = []
    prev_space = True

    def emit_space() -> None:
        nonlocal prev_space
        if not prev_space and out:
            out.append(" ")
            prev_space = True

    def emit_str(s: str) -> None:
        nonlocal prev_space
        out.append(s)
        prev_space = False

    i = 0
    n = len(body)
    while i < n:
        c = body[i]
        if c.isspace():
            emit_space()
            i += 1
            continue
        if c == '"':
            start = i
            i += 1
            while i < n and body[i] != '"':
                if body[i] == "\\" and i + 1 < n:
                    i += 1
                i += 1
            if i < n:
                i += 1
            emit_str(body[start:i])
            continue
        if c == "/" and i + 1 < n and body[i + 1] == "/":
            while i < n and body[i] != "\n":
                i += 1
            emit_space()
            continue
        if c == "0" and i + 2 < n and body[i + 1] in "xX" and body[i + 2] in "0123456789abcdefABCDEF":
            start = i
            i += 2
            while i < n and body[i] in "0123456789abcdefABCDEF":
                i += 1
            tok = body[start:i]
            emit_str("DAT" if len(tok) >= 7 else tok)
            continue
        if c.isalpha() or c == "_":
            start = i
            i += 1
            while i < n and _is_ident(body[i]):
                i += 1
            tok = body[start:i]
            if (tok.startswith("sub_") and _is_hex(tok[4:])) or (tok.startswith("fn_") and _is_hex(tok[3:])):
                emit_str("SUB")
            elif tok.startswith("dat_") and _is_hex(tok[4:]):
                emit_str("DAT")
            elif tok.startswith("loc_") and _is_hex(tok[4:]):
                emit_str("LOC")
            elif tok.startswith("local_") and _is_hex(tok[6:]):
                emit_str("LOCAL")
            elif tok.startswith("buf_") and _is_hex(tok[4:]):
                emit_str("BUF")
            elif tok.startswith("arg_") and _is_hex(tok[4:]):
                emit_str("ARG")
            elif tok.startswith("ret_") and _is_dec(tok[4:]):
                emit_str("RET")
            elif len(tok) >= 2 and tok[0] == "t" and _is_dec(tok[1:]):
                emit_str("T")
            else:
                emit_str(tok)
            continue
        out.append(c)
        prev_space = False
        i += 1

    res = "".join(out)
    if res.endswith(" "):
        res = res[:-1]
    return res


def short_sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def simhash64(norm_c: str) -> int:
    """Must match kraftwerk::service::simhash64 bit-for-bit."""
    toks: list[str] = []
    i = 0
    n = len(norm_c)
    while i < n:
        c = norm_c[i]
        if c.isspace():
            i += 1
            continue
        if _is_ident(c):
            s = i
            i += 1
            while i < n and _is_ident(norm_c[i]):
                i += 1
            toks.append(norm_c[s:i])
        else:
            toks.append(c)
            i += 1
    if not toks:
        return 0

    acc = [0] * 64

    def add_hash(h: int) -> None:
        for b in range(64):
            acc[b] += 1 if ((h >> b) & 1) else -1

    if len(toks) < 3:
        for t in toks:
            add_hash(_fnv1a64(t))
    else:
        for k in range(len(toks) - 2):
            add_hash(_fnv1a64(f"{toks[k]}\x1f{toks[k + 1]}\x1f{toks[k + 2]}"))

    fp = 0
    for b in range(64):
        if acc[b] > 0:
            fp |= (1 << b)
    # Convert uint64 -> signed int64 for SQLite INTEGER storage.
    if fp >= (1 << 63):
        fp -= (1 << 64)
    return fp


def extract_rare_constants(code: str) -> list[int]:
    """Must match kraftwerk::service::extractRareConstants."""
    found: set[int] = set()
    i = 0
    n = len(code)
    while i < n:
        c = code[i]
        if c == '"':
            i += 1
            while i < n and code[i] != '"':
                if code[i] == "\\" and i + 1 < n:
                    i += 1
                i += 1
            if i < n:
                i += 1
            continue
        if c == "/" and i + 1 < n and code[i + 1] == "/":
            while i < n and code[i] != "\n":
                i += 1
            continue
        if c.isalpha() or c == "_":
            while i < n and _is_ident(code[i]):
                i += 1
            continue
        if c.isdigit():
            start = i
            base = 10
            if c == "0" and i + 2 < n and code[i + 1] in "xX" and code[i + 2] in "0123456789abcdefABCDEF":
                base = 16
                i += 2
                while i < n and code[i] in "0123456789abcdefABCDEF":
                    i += 1
            else:
                while i < n and code[i].isdigit():
                    i += 1
            num = code[start:i]
            while i < n and code[i] in "uUlL":
                i += 1
            try:
                uv = int(num, base)
                if uv <= 0xFFFFFFFF and not _is_trivial_const(uv):
                    found.add(uv)
            except ValueError:
                pass
            continue
        i += 1
    return sorted(found)[:64]


def extract_string_literals(code: str) -> list[str]:
    """Must match kraftwerk::service::extractStringLiterals."""
    found: set[str] = set()
    i = 0
    n = len(code)
    while i < n:
        if code[i] == "/" and i + 1 < n and code[i + 1] == "/":
            while i < n and code[i] != "\n":
                i += 1
            continue
        if code[i] != '"':
            i += 1
            continue
        i += 1
        chars: list[str] = []
        while i < n and code[i] != '"':
            if code[i] == "\\" and i + 1 < n:
                chars.append(code[i])
                chars.append(code[i + 1])
                i += 2
            else:
                chars.append(code[i])
                i += 1
        if i < n:
            i += 1
        lit = "".join(chars)
        if 5 <= len(lit) <= 160:
            found.add(lit)
    return sorted(found)[:32]


def version_sort_key(ver: str) -> tuple[Any, ...]:
    parts: list[Any] = []
    for tok in re.split(r"([0-9]+)", ver):
        if not tok:
            continue
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok.lower()))
    return tuple(parts)


def quantize_unit_vec(vec: list[float]) -> bytes:
    norm_sq = sum(x * x for x in vec)
    inv = 1.0 / math.sqrt(norm_sq) if norm_sq > 1e-12 else 0.0
    q = [max(-127, min(127, int(round(x * inv * 127.0)))) for x in vec]
    return struct.pack(f"<{len(q)}b", *q)


def fetch_embeddings_http(
    endpoint: str, model: str, texts: list[str], batch_size: int = 8
) -> tuple[int, list[bytes]]:
    url = endpoint.rstrip("/")
    if not url.endswith("/embeddings"):
        url += "/embeddings"
    out: list[bytes] = []
    dim = 0
    for i in range(0, len(texts), batch_size):
        batch = [t[:2800] for t in texts[i : i + batch_size]]
        payload: dict[str, Any] = {"input": batch}
        if model:
            payload["model"] = model
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = sorted(data["data"], key=lambda x: x["index"])
        for it in items:
            vec = it["embedding"]
            if dim == 0:
                dim = len(vec)
            out.append(quantize_unit_vec(vec))
        if (i + batch_size) % 1024 == 0 or i + batch_size >= len(texts):
            print(f"  embedded {min(i + batch_size, len(texts))}/{len(texts)}", flush=True)
    return dim, out


def compute_embeddings_hf(
    model_path: str, texts: list[str], batch_size: int = 64, max_length: int = 768
) -> tuple[int, list[bytes]]:
    """Fast length-sorted PyTorch GPU embedding pass (matches Qwen3-Embedding last-token pooling)."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    mdl.eval()
    backbone = mdl.model if hasattr(mdl, "model") else mdl

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list[bytes] = [b""] * len(texts)
    dim = 0
    done = 0
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [texts[i][:3500] for i in idxs]
            enc = tok(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            hs = backbone(**enc).last_hidden_state
            # Left-padded last-token pooling (identical to train_encoder.py & llama-server --pooling last)
            emb = hs[:, -1].float()
            emb = F.normalize(emb, p=2, dim=-1)
            q = torch.clamp(torch.round(emb * 127.0), -127, 127).to(torch.int8).cpu().numpy()
            if dim == 0:
                dim = int(q.shape[1])
            for k, orig_i in enumerate(idxs):
                out[orig_i] = q[k].tobytes()
            done += len(idxs)
            if done % 4096 < batch_size or done == len(texts):
                print(f"  embedded {done}/{len(texts)}", flush=True)
    return dim, out


def iter_jsonl_files(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
    return files


def infer_version(rec: dict[str, Any]) -> str:
    if rec.get("version"):
        return str(rec["version"])
    comp = str(rec.get("compiler", ""))
    if ":" in comp:
        return comp.split(":", 1)[0]
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build local SQLite OSS function & version index")
    ap.add_argument("inputs", nargs="+", help="Extracted JSONL files or directories")
    ap.add_argument("-o", "--output", required=True, help="Output SQLite DB path (e.g. oss-index.db)")
    ap.add_argument("--min-ops", type=int, default=6, help="Skip tiny functions below N mach ops")
    ap.add_argument("--embedding-endpoint", default="",
                    help="Optional OpenAI-compatible /v1/embeddings URL (Model B)")
    ap.add_argument("--hf-model", default="",
                    help="Optional local HF Model B checkpoint for fast GPU batch embedding")
    ap.add_argument("--hf-batch-size", type=int, default=64)
    ap.add_argument("--embedding-model", default="", help="Model name stored in DB metadata")
    ap.add_argument("--project-override", default="", help="Override project name when missing")
    ap.add_argument("--version-override", default="", help="Override version string when missing")
    args = ap.parse_args()

    files = iter_jsonl_files(args.inputs)
    if not files:
        print("ERROR: no input JSONL files found", file=sys.stderr)
        return 1

    # Aggregate unique (project, func_name, norm_c_hash) variants.
    projects_vers: dict[str, set[str]] = defaultdict(set)
    func_all_vers: dict[tuple[str, str], set[str]] = defaultdict(set)
    variants: dict[tuple[str, str, str], dict[str, Any]] = {}

    total_rows = 0
    kept_rows = 0
    for f in files:
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total_rows += 1
                rec = json.loads(line)
                code = rec.get("stripped_c") or rec.get("pseudo_c") or ""
                if not code:
                    continue
                ir_ops = int(rec.get("ir_ops", 0))
                if ir_ops < args.min_ops:
                    continue
                proj = str(rec.get("project") or args.project_override or "unknown")
                ver = str(args.version_override or infer_version(rec))
                gt = rec.get("gt") or rec.get("ground_truth") or {}
                fname = str(gt.get("name") or rec.get("name") or "").strip()
                if not fname or fname.startswith(("sub_", "__", "_GLOBAL_", ".")):
                    continue

                norm_c = canonicalize_pseudo_c(code)
                if len(norm_c) < 20:
                    continue
                c_hash = short_sha256_hex(norm_c)
                ir_text = rec.get("stripped_ir") or rec.get("llvm_ir") or ""
                ir_hash = short_sha256_hex(ir_text) if ir_text else ""

                projects_vers[proj].add(ver)
                func_all_vers[(proj, fname)].add(ver)
                kept_rows += 1

                key = (proj, fname, c_hash)
                ent = variants.get(key)
                if ent is None:
                    variants[key] = {
                        "project": proj,
                        "func_name": fname,
                        "versions": {ver},
                        "norm_c": norm_c,
                        "norm_c_hash": c_hash,
                        "norm_ir_hash": ir_hash,
                        "norm_c_simhash": simhash64(norm_c),
                        "ir_ops": ir_ops,
                        "n_lines": code.count("\n") + 1,
                        "consts": set(extract_rare_constants(code)),
                        "strings": set(extract_string_literals(code)),
                    }
                else:
                    ent["versions"].add(ver)
                    ent["consts"].update(extract_rare_constants(code))
                    ent["strings"].update(extract_string_literals(code))

    print(
        f"Loaded {kept_rows:,}/{total_rows:,} functions from {len(files)} files -> "
        f"{len(variants):,} unique signature variants across {len(projects_vers)} projects",
        flush=True,
    )

    ordered_variants = list(variants.values())
    emb_dim = 0
    emb_blobs: list[bytes | None] = [None] * len(ordered_variants)
    if args.hf_model and ordered_variants:
        print(f"Computing Model B embeddings locally via {args.hf_model} ...", flush=True)
        texts = [v["norm_c"] for v in ordered_variants]
        emb_dim, blobs = compute_embeddings_hf(
            args.hf_model, texts, batch_size=args.hf_batch_size
        )
        emb_blobs = list(blobs)
        print(f"Computed {len(blobs):,} embeddings (dim={emb_dim})", flush=True)
    elif args.embedding_endpoint and ordered_variants:
        print(f"Computing Model B embeddings via {args.embedding_endpoint} ...", flush=True)
        texts = [v["norm_c"] for v in ordered_variants]
        emb_dim, blobs = fetch_embeddings_http(
            args.embedding_endpoint, args.embedding_model, texts
        )
        emb_blobs = list(blobs)
        print(f"Computed {len(blobs):,} embeddings (dim={emb_dim})", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".db.part")
    tmp_path.unlink(missing_ok=True)

    con = sqlite3.connect(str(tmp_path))
    cur = con.cursor()
    cur.executescript("""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE projects (
            id INTEGER PRIMARY KEY,
            name TEXT UNIQUE NOT NULL
        );
        CREATE TABLE versions (
            id INTEGER PRIMARY KEY,
            project_id INTEGER NOT NULL,
            version TEXT NOT NULL,
            ord INTEGER NOT NULL,
            UNIQUE(project_id, version)
        );
        CREATE TABLE signatures (
            id INTEGER PRIMARY KEY,
            project_id INTEGER NOT NULL,
            func_name TEXT NOT NULL,
            version_ids TEXT NOT NULL,
            all_version_ids TEXT NOT NULL,
            norm_c_hash TEXT NOT NULL,
            norm_ir_hash TEXT NOT NULL,
            norm_c_simhash INTEGER NOT NULL,
            ir_ops INTEGER NOT NULL,
            n_lines INTEGER NOT NULL,
            consts TEXT NOT NULL,
            strings TEXT NOT NULL,
            embedding BLOB
        );
        CREATE INDEX idx_sig_c_hash ON signatures(norm_c_hash);
        CREATE INDEX idx_sig_proj_func ON signatures(project_id, func_name);
    """)

    cur.executemany(
        "INSERT INTO meta VALUES(?, ?)",
        [
            ("schema_version", "1"),
            ("embedding_dim", str(emb_dim)),
            ("embedding_model", args.embedding_model),
        ],
    )

    proj_ids: dict[str, int] = {}
    ver_ids: dict[tuple[str, str], int] = {}
    for pname in sorted(projects_vers.keys()):
        cur.execute("INSERT INTO projects(name) VALUES(?)", (pname,))
        pid = cur.lastrowid
        assert pid is not None
        proj_ids[pname] = pid
        for ord_idx, ver in enumerate(sorted(projects_vers[pname], key=version_sort_key)):
            cur.execute(
                "INSERT INTO versions(project_id, version, ord) VALUES(?, ?, ?)",
                (pid, ver, ord_idx),
            )
            vid = cur.lastrowid
            assert vid is not None
            ver_ids[(pname, ver)] = vid

    disc_count = 0
    rows_to_insert = []
    for v, emb in zip(ordered_variants, emb_blobs):
        proj = v["project"]
        fname = v["func_name"]
        pid = proj_ids[proj]
        vids = sorted(ver_ids[(proj, ver)] for ver in v["versions"])
        all_vids = sorted(ver_ids[(proj, ver)] for ver in func_all_vers[(proj, fname)])
        if len(vids) < len(all_vids):
            disc_count += 1
        consts_csv = ",".join(str(c) for c in sorted(v["consts"])[:64])
        strings_nl = "\n".join(sorted(v["strings"])[:32])
        rows_to_insert.append((
            pid,
            fname,
            ",".join(str(x) for x in vids),
            ",".join(str(x) for x in all_vids),
            v["norm_c_hash"],
            v["norm_ir_hash"],
            v["norm_c_simhash"],
            v["ir_ops"],
            v["n_lines"],
            consts_csv,
            strings_nl,
            emb,
        ))

    cur.executemany(
        "INSERT INTO signatures("
        "project_id, func_name, version_ids, all_version_ids, "
        "norm_c_hash, norm_ir_hash, norm_c_simhash, ir_ops, n_lines, "
        "consts, strings, embedding) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        rows_to_insert,
    )
    con.commit()
    con.close()
    tmp_path.replace(out_path)

    print(
        f"Wrote {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB): "
        f"{len(proj_ids)} projects, {len(ver_ids)} versions, "
        f"{len(rows_to_insert):,} signatures ({disc_count:,} version-discriminating).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
