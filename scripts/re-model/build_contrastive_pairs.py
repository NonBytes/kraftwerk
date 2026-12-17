#!/usr/bin/env python3
"""Build contrastive training triplets (anchor, positive, hard_negative) and
cross-compiler retrieval eval sets for Model B (OSS function embedding encoder).

Uses the exact same `canonicalize_pseudo_c()` representation as
`lib/Service/OssIndex.cpp` so training matches runtime query text 100%.

Positives: same `(project, func_name)` compiled with different compiler/opt
           flags (e.g. `gcc -O2` vs `clang -O2` vs `gcc -Os`) or across
           adjacent versions.
Hard negatives: different function from the SAME project with similar IR op
                count so the encoder learns semantics rather than length/style.
"""

from __future__ import annotations

import argparse
import bisect
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from build_oss_index import canonicalize_pseudo_c, infer_version, iter_jsonl_files  # noqa: E402

DEFAULT_EVAL_PROJECTS = {"zlib", "libwebp", "cjson"}


def format_encoder_text(norm_c: str, max_chars: int = 3500) -> str:
    """Compact canonical text fed into Model B (matches OssIndex query)."""
    if len(norm_c) > max_chars:
        return norm_c[:max_chars]
    return norm_c


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Model B contrastive pairs & retrieval eval set")
    ap.add_argument("inputs", nargs="+", help="Extracted OSS JSONL files or directories")
    ap.add_argument("-o", "--out-dir", required=True, help="Output directory")
    ap.add_argument("--eval-projects", nargs="*", default=sorted(DEFAULT_EVAL_PROJECTS),
                    help="Projects held out for unseen-library cross-compiler retrieval eval")
    ap.add_argument("--min-ops", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=3500)
    ap.add_argument("--max-pairs-per-func", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    eval_projs = {p.lower() for p in args.eval_projects}
    files = iter_jsonl_files(args.inputs)
    if not files:
        print("ERROR: no input JSONL files found", file=sys.stderr)
        return 1

    # Group variants: (project, func_name) -> list of {text, compiler, version, ir_ops}
    by_func: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_dedup: set[tuple[str, str, str]] = set()

    total = 0
    for f in files:
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                total += 1
                rec = json.loads(line)
                code = rec.get("stripped_c") or rec.get("pseudo_c") or ""
                ir_ops = int(rec.get("ir_ops", 0))
                if not code or ir_ops < args.min_ops:
                    continue
                proj = str(rec.get("project") or "unknown").lower()
                # Normalize "oss_zlib" -> "zlib" if mixing v1 OSS extracted files.
                if proj.startswith("oss_"):
                    proj = proj[4:]
                gt = rec.get("gt") or rec.get("ground_truth") or {}
                fname = str(gt.get("name") or rec.get("name") or "").strip()
                if not fname or fname.startswith(("sub_", "__", "_GLOBAL_", ".")):
                    continue
                norm_c = format_encoder_text(canonicalize_pseudo_c(code), args.max_chars)
                if len(norm_c) < 32:
                    continue
                comp = str(rec.get("build_config") or rec.get("compiler") or "")
                ver = infer_version(rec)
                dedup_key = (proj, fname, norm_c)
                if dedup_key in seen_dedup:
                    continue
                seen_dedup.add(dedup_key)
                by_func[(proj, fname)].append({
                    "text": norm_c,
                    "compiler": comp,
                    "version": ver,
                    "ir_ops": ir_ops,
                })

    # Index per-project functions sorted by ir_ops for hard-negative sampling.
    proj_pool: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for (proj, fname), variants in by_func.items():
        avg_ops = sum(v["ir_ops"] for v in variants) // len(variants)
        proj_pool[proj].append((avg_ops, fname, variants[0]["text"]))
    for proj in proj_pool:
        proj_pool[proj].sort(key=lambda x: x[0])

    proj_ops_keys = {
        proj: [x[0] for x in items] for proj, items in proj_pool.items()
    }

    def sample_hard_negative(proj: str, fname: str, target_ops: int) -> str | None:
        pool = proj_pool.get(proj, [])
        if len(pool) < 2:
            return None
        ops_list = proj_ops_keys[proj]
        pos = bisect.bisect_left(ops_list, target_ops)
        lo = max(0, pos - 24)
        hi = min(len(pool), pos + 24)
        cands = [pool[i][2] for i in range(lo, hi) if pool[i][1] != fname]
        if not cands:
            cands = [x[2] for x in pool if x[1] != fname]
        return rng.choice(cands) if cands else None

    train_triplets: list[dict[str, Any]] = []
    eval_queries: list[dict[str, Any]] = []
    eval_corpus: list[dict[str, Any]] = []

    for (proj, fname), variants in sorted(by_func.items()):
        if len(variants) < 2:
            continue
        if proj in eval_projs:
            # Prefer a cross-compiler pair (different compiler tag) for eval!
            rng.shuffle(variants)
            q_var = variants[0]
            pos_var = next(
                (v for v in variants[1:] if v["compiler"] != q_var["compiler"]),
                variants[1],
            )
            eval_queries.append({
                "project": proj,
                "func_name": fname,
                "compiler": q_var["compiler"],
                "version": q_var["version"],
                "text": q_var["text"],
            })
            eval_corpus.append({
                "project": proj,
                "func_name": fname,
                "compiler": pos_var["compiler"],
                "version": pos_var["version"],
                "text": pos_var["text"],
            })
            continue

        # Generate positive pairs across distinct compiler/version variants.
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                # Prioritize cross-compiler pairs first.
                pairs.append((variants[i], variants[j]))
        rng.shuffle(pairs)
        pairs.sort(key=lambda ab: 0 if ab[0]["compiler"] != ab[1]["compiler"] else 1)

        for a, b in pairs[: args.max_pairs_per_func]:
            neg = sample_hard_negative(proj, fname, a["ir_ops"])
            if not neg:
                continue
            train_triplets.append({
                "project": proj,
                "func_name": fname,
                "anchor": a["text"],
                "positive": b["text"],
                "negative": neg,
            })

    rng.shuffle(train_triplets)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train_triplets.jsonl").open("w", encoding="utf-8") as f:
        for row in train_triplets:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "eval_queries.jsonl").open("w", encoding="utf-8") as f:
        for row in eval_queries:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "eval_corpus.jsonl").open("w", encoding="utf-8") as f:
        for row in eval_corpus:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Processed {total:,} records -> {len(by_func):,} unique functions\n"
        f"  train_triplets.jsonl: {len(train_triplets):,} triplets\n"
        f"  eval_queries/corpus:  {len(eval_queries):,} cross-compiler held-out functions "
        f"(projects: {sorted(eval_projs)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
