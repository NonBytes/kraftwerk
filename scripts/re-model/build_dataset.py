#!/usr/bin/env python3
"""Build deduplicated SFT train/eval datasets from `kraftwerk-extract` JSONL.

Guarantees binary/project-level train/eval separation (no function leakage
across splits) and formats examples in Kraftwerk's exact `runNaming` and
type-recovery schemas.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from prompts import (
    TYPE_RECOVERY_PROMPT,
    build_naming_system_prompt,
    build_naming_user_prompt,
    is_valid_c_ident,
    sanitize_name,
)

# Compiler/CRT internal names that add noise if over-represented.
_JUNK_NAME_RE = re.compile(
    r"^(sub_|FUN_|loc_|__x86\.get_pc_thunk|_GLOBAL__sub_I_|__do_global_|"
    r"frame_dummy|register_tm_clones|deregister_tm_clones|__libc_csu_)"
)
_ADDR_HEX_RE = re.compile(r"\b(sub|dat)_[0-9a-fA-F]+\b")
_TRIVIAL_VAR_RE = re.compile(r"^(t[0-9]+|local_[0-9a-fA-F]+|arg_[0-9a-fA-F]+|v[0-9]+|a[0-9]+)$")


def normalize_for_dedup(code: str) -> str:
    """Normalize function/data addresses so identical code across builds hashes equal."""
    norm = _ADDR_HEX_RE.sub(r"\1_X", code)
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def is_informative_var(name: str) -> bool:
    if not is_valid_c_ident(name):
        return False
    if _TRIVIAL_VAR_RE.match(name):
        return False
    return True


def clean_gt_variables(raw_vars: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    used: set[str] = set()
    for k, v in raw_vars.items():
        if not isinstance(v, str):
            continue
        if not is_informative_var(v):
            continue
        if v == k or v in used:
            continue
        out[k] = v
        used.add(v)
    return out


def project_in_eval(project: str, eval_projects: set[str], eval_ratio: float, seed: int) -> bool:
    if eval_projects:
        return project in eval_projects
    if eval_ratio <= 0.0:
        return False
    h = hashlib.sha256(f"{seed}:{project}".encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "big") / float(1 << 64)
    return val < eval_ratio


def make_naming_example(
    rec: dict[str, Any],
    *,
    with_variables: bool,
    use_ir: bool,
    max_code_chars: int,
) -> dict[str, Any] | None:
    gt = rec.get("gt", {})
    gt_name = sanitize_name(gt.get("name", ""))
    if not gt_name or _JUNK_NAME_RE.match(gt_name):
        return None

    clean_vars = clean_gt_variables(gt.get("variables", {})) if with_variables else {}
    if with_variables and not clean_vars:
        return None

    sys_prompt = build_naming_system_prompt(with_variables=with_variables)
    user_prompt = build_naming_user_prompt(
        rec, use_ir=use_ir, max_code_chars=max_code_chars
    )

    # Use stored comment (e.g. from Studio DB or teacher enrichment) when available,
    # otherwise a concise factual fallback so the JSON schema matches `runNaming`.
    comment = gt.get("comment") or f"Implements {gt.get('name', gt_name)}."
    answer: dict[str, Any] = {
        "name": gt_name,
        "comment": comment,
        "confidence": 0.9 if (clean_vars or rec.get("strings") or rec.get("imports")) else 0.75,
    }
    if with_variables:
        answer["variables"] = clean_vars

    return {
        "task": "naming_vars" if with_variables else ("naming_ir" if use_ir else "naming_func"),
        "project": rec.get("project", ""),
        "binary": rec.get("binary", ""),
        "debug_kind": rec.get("debug_kind", ""),
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ],
    }


def make_type_example(rec: dict[str, Any], *, max_code_chars: int) -> dict[str, Any] | None:
    gt = rec.get("gt", {})
    proto = gt.get("prototype", "")
    structs = gt.get("structs", [])
    if not proto and not structs:
        return None
    user_prompt = build_naming_user_prompt(rec, use_ir=False, max_code_chars=max_code_chars)
    answer = {"prototype": proto, "structs": structs}
    return {
        "task": "type_recovery",
        "project": rec.get("project", ""),
        "binary": rec.get("binary", ""),
        "debug_kind": rec.get("debug_kind", ""),
        "messages": [
            {"role": "system", "content": TYPE_RECOVERY_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ],
    }


def iter_input_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(p.rglob("*.jsonl")))
        elif p.is_file():
            out.append(p)
        else:
            print(f"warning: input not found: {raw}", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Kraftwerk RE SFT train/eval datasets")
    ap.add_argument("inputs", nargs="+", help="JSONL files or directories from kraftwerk-extract")
    ap.add_argument("-o", "--out-dir", required=True, help="Output directory")
    ap.add_argument("--min-ops", type=int, default=6, help="Minimum IR ops")
    ap.add_argument("--max-code-chars", type=int, default=7000, help="Max pseudo-C length")
    ap.add_argument("--eval-ratio", type=float, default=0.05,
                    help="Fraction of projects held out for eval (when --eval-projects is empty)")
    ap.add_argument("--eval-projects", nargs="*", default=[],
                    help="Explicit list of project names held out for eval")
    ap.add_argument("--include-types", action="store_true",
                    help="Also emit type/struct recovery training examples")
    ap.add_argument("--include-ir", action="store_true",
                    help="Also emit LLVM IR naming examples when stripped_ir is present")
    ap.add_argument("--replay-jsonl", default="",
                    help="Optional general coding/tool-use JSONL (messages format) to mix into train")
    ap.add_argument("--replay-ratio", type=float, default=0.15,
                    help="Target fraction of replay examples in train.jsonl")
    ap.add_argument("--max-per-name", type=int, default=50,
                    help="Cap distinct training examples sharing the same sanitized function name (0 = unlimited)")
    ap.add_argument("--max-eval", type=int, default=2000,
                    help="Cap held-out eval_raw.jsonl records (uniform deterministic sample; 0 = unlimited)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    files = iter_input_files(args.inputs)
    if not files:
        print("error: no input JSONL files found", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_projects = set(args.eval_projects)

    seen_hashes: set[str] = set()
    name_counts: Counter[str] = Counter()
    train_examples: list[dict[str, Any]] = []
    eval_raw: list[dict[str, Any]] = []
    stats = Counter()
    projects_train: set[str] = set()
    projects_eval: set[str] = set()

    for path in files:
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"warning: {path}:{line_no}: bad JSON ({e})", file=sys.stderr)
                    stats["bad_json"] += 1
                    continue

                stats["raw_total"] += 1
                code = rec.get("stripped_c", "")
                if not code or rec.get("ir_ops", 0) < args.min_ops:
                    stats["filtered_small"] += 1
                    continue
                if len(code) > args.max_code_chars:
                    stats["filtered_large"] += 1
                    continue

                gt_name = rec.get("gt", {}).get("name", "")
                if not gt_name or _JUNK_NAME_RE.match(gt_name):
                    stats["filtered_junk_name"] += 1
                    continue

                h = normalize_for_dedup(code)
                if h in seen_hashes:
                    stats["dedup_dropped"] += 1
                    continue
                seen_hashes.add(h)

                proj = rec.get("project") or rec.get("binary") or "unknown"
                is_eval = project_in_eval(proj, eval_projects, args.eval_ratio, args.seed)
                if is_eval:
                    projects_eval.add(proj)
                    eval_raw.append(rec)
                    stats["eval_records"] += 1
                    continue

                projects_train.add(proj)
                san_name = sanitize_name(gt_name)
                if args.max_per_name > 0 and san_name:
                    if name_counts[san_name.lower()] >= args.max_per_name:
                        stats["capped_per_name"] += 1
                        continue
                    name_counts[san_name.lower()] += 1
                clean_vars = clean_gt_variables(rec.get("gt", {}).get("variables", {}))
                if clean_vars:
                    ex = make_naming_example(
                        rec, with_variables=True, use_ir=False, max_code_chars=args.max_code_chars
                    )
                    if ex:
                        train_examples.append(ex)
                        stats["train_naming_vars"] += 1
                else:
                    # Public PDBs / symbol-only binaries: train function naming only so
                    # the model is never rewarded for emitting empty variable maps.
                    ex = make_naming_example(
                        rec, with_variables=False, use_ir=False, max_code_chars=args.max_code_chars
                    )
                    if ex:
                        train_examples.append(ex)
                        stats["train_naming_func"] += 1

                if args.include_ir and rec.get("stripped_ir"):
                    ex_ir = make_naming_example(
                        rec, with_variables=False, use_ir=True, max_code_chars=args.max_code_chars
                    )
                    if ex_ir:
                        train_examples.append(ex_ir)
                        stats["train_naming_ir"] += 1

                if args.include_types:
                    ex_ty = make_type_example(rec, max_code_chars=args.max_code_chars)
                    if ex_ty:
                        train_examples.append(ex_ty)
                        stats["train_type_recovery"] += 1

    # Mix optional general coding/tool-use replay to prevent catastrophic forgetting.
    rng = random.Random(args.seed)
    if args.replay_jsonl and train_examples:
        replay_path = Path(args.replay_jsonl)
        if replay_path.is_file():
            replay: list[dict[str, Any]] = []
            with replay_path.open("r", encoding="utf-8") as rf:
                for line in rf:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if "messages" in obj:
                        obj.setdefault("task", "replay")
                        replay.append(obj)
            target_n = int(len(train_examples) * args.replay_ratio / max(1e-6, 1.0 - args.replay_ratio))
            rng.shuffle(replay)
            chosen = replay[:target_n]
            train_examples.extend(chosen)
            stats["train_replay"] += len(chosen)

    rng.shuffle(train_examples)
    if args.max_eval > 0 and len(eval_raw) > args.max_eval:
        rng.shuffle(eval_raw)
        eval_raw = eval_raw[: args.max_eval]

    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval_raw.jsonl"
    stats_path = out_dir / "stats.json"

    with train_path.open("w", encoding="utf-8") as tf:
        for ex in train_examples:
            tf.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as ef:
        for rec in eval_raw:
            ef.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "counts": dict(stats),
        "train_examples": len(train_examples),
        "eval_records": len(eval_raw),
        "train_projects": sorted(projects_train),
        "eval_projects": sorted(projects_eval),
    }
    stats_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Wrote {len(train_examples)} train examples ({len(projects_train)} projects) -> {train_path}\n"
        f"Wrote {len(eval_raw)} eval records ({len(projects_eval)} projects) -> {eval_path}\n"
        f"Summary -> {stats_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
