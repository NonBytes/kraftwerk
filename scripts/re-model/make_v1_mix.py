#!/usr/bin/env python3
"""Create a balanced v1 SFT training/validation/eval mix from Windows + OSS datasets."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from build_dataset import clean_gt_variables, make_naming_example, make_type_example


def sample_by_task(
    path: Path, quotas: dict[str, int], seed: int
) -> list[dict[str, Any]]:
    """Reservoir-sample up to `quotas[task]` examples per task in a single streaming pass."""
    rng = random.Random(seed)
    reservoirs: dict[str, list[dict[str, Any]]] = {t: [] for t in quotas}
    seen: Counter[str] = Counter()

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            task = ex.get("task", "")
            cap = quotas.get(task, 0)
            if cap <= 0:
                continue
            seen[task] += 1
            buf = reservoirs[task]
            if len(buf) < cap:
                buf.append(ex)
            else:
                j = rng.randrange(seen[task])
                if j < cap:
                    buf[j] = ex

    out: list[dict[str, Any]] = []
    for buf in reservoirs.values():
        out.extend(buf)
    return out


def eval_raw_to_sft(records: list[dict[str, Any]], max_code_chars: int = 7000) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in records:
        has_v = bool(clean_gt_variables(rec.get("gt", {}).get("variables", {})))
        ex = make_naming_example(rec, with_variables=has_v, use_ir=False, max_code_chars=max_code_chars)
        if ex:
            out.append(ex)
        ty = make_type_example(rec, max_code_chars=max_code_chars)
        if ty:
            out.append(ty)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build balanced Windows + OSS v1 dataset")
    ap.add_argument("--oss-dir", default="corpus-private/oss/dataset")
    ap.add_argument("--win-dir", default="corpus-private/windows/dataset")
    ap.add_argument("-o", "--out-dir", default="corpus-private/v1-dataset")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    oss_dir = Path(args.oss_dir)
    win_dir = Path(args.win_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Balanced ~250k SFT mixture:
    # - Keep ALL high-value OSS DWARF naming_vars/type_recovery/naming_func + 30k naming_ir
    # - Subsample Windows PDB evenly across tasks so Windows doesn't drown out OSS locals
    oss_quotas = {
        "naming_vars": 500_000,
        "type_recovery": 500_000,
        "naming_func": 500_000,
        "naming_ir": 30_000,
    }
    win_quotas = {
        "naming_func": 65_000,
        "naming_vars": 40_000,
        "type_recovery": 35_000,
    }

    print("Sampling OSS DWARF train set...", flush=True)
    oss_train = sample_by_task(oss_dir / "train.jsonl", oss_quotas, args.seed)
    print(f"  Selected {len(oss_train):,} OSS examples", flush=True)

    print("Streaming-sampling Windows PDB train set (4.1 GB)...", flush=True)
    win_train = sample_by_task(win_dir / "train.jsonl", win_quotas, args.seed + 1)
    print(f"  Selected {len(win_train):,} Windows examples", flush=True)

    merged = oss_train + win_train
    rng = random.Random(args.seed)
    rng.shuffle(merged)

    train_out = out_dir / "train.jsonl"
    by_source_task = Counter()
    with train_out.open("w", encoding="utf-8") as tf:
        for ex in merged:
            src = "oss" if str(ex.get("project", "")).startswith("oss_") else "windows"
            by_source_task[f"{src}:{ex.get('task', '')}"] += 1
            tf.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # Build clean eval suites (500 OSS + 500 Windows) + validation SFT split
    oss_eval = [json.loads(l) for l in (oss_dir / "eval_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    win_eval = [json.loads(l) for l in (win_dir / "eval_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rng.shuffle(oss_eval)
    rng.shuffle(win_eval)

    eval_oss_500 = oss_eval[:500]
    eval_win_500 = win_eval[:500]
    eval_combined = eval_oss_500 + eval_win_500

    # SFT validation split from held-out eval projects (separate slice from eval_500 where available)
    val_src = (oss_eval[500:1000] or eval_oss_500[:250]) + (win_eval[500:1000] or eval_win_500[:250])
    val_sft = eval_raw_to_sft(val_src)
    rng.shuffle(val_sft)
    val_sft = val_sft[:1500]

    for fname, rows in (
        ("eval_oss.jsonl", eval_oss_500),
        ("eval_windows.jsonl", eval_win_500),
        ("eval_combined.jsonl", eval_combined),
        ("val.jsonl", val_sft),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(merged),
        "val_total": len(val_sft),
        "eval_oss": len(eval_oss_500),
        "eval_windows": len(eval_win_500),
        "eval_combined": len(eval_combined),
        "train_breakdown": dict(sorted(by_source_task.items())),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
