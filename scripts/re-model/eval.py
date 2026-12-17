#!/usr/bin/env python3
"""Benchmark any OpenAI-compatible LLM (e.g. llama-server) on Kraftwerk RE eval sets.

Measures JSON compliance, valid C identifier compliance, function-name subtoken F1
& exact match, variable-name subtoken F1 / precision / recall, and throughput.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from prompts import (
    build_naming_system_prompt,
    build_naming_user_prompt,
    is_valid_c_ident,
    sanitize_name,
    split_subtokens,
)


def extract_json_object(text: str) -> dict[str, Any] | None:
    a = text.find("{")
    b = text.rfind("}")
    if a == -1 or b == -1 or b <= a:
        return None
    try:
        obj = json.loads(text[a : b + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def subtoken_f1(pred: str, gold: str) -> float:
    p_toks = set(split_subtokens(pred))
    g_toks = set(split_subtokens(gold))
    if not p_toks or not g_toks:
        return 0.0
    inter = len(p_toks & g_toks)
    if inter == 0:
        return 0.0
    prec = inter / len(p_toks)
    rec = inter / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def call_llm(
    endpoint: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    json_mode: bool,
    timeout: int,
) -> tuple[str | None, str | None, float]:
    url = endpoint.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if model:
        body["model"] = model
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    data = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        return None, f"HTTP {e.code}: {err_body}", time.monotonic() - t0
    except Exception as e:
        return None, str(e), time.monotonic() - t0

    elapsed = time.monotonic() - t0
    try:
        parsed = json.loads(raw)
        content = parsed["choices"][0]["message"]["content"]
        return content, None, elapsed
    except Exception as e:
        return None, f"bad response JSON: {e}", elapsed


def eval_one(
    rec: dict[str, Any],
    endpoint: str,
    model: str,
    api_key: str,
    temperature: float,
    timeout: int,
    max_code_chars: int,
) -> dict[str, Any]:
    gt = rec.get("gt", {})
    gt_name = sanitize_name(gt.get("name", ""))
    gt_vars = {
        k: v
        for k, v in gt.get("variables", {}).items()
        if isinstance(v, str) and is_valid_c_ident(v) and v != k
    }
    want_vars = bool(gt_vars)

    messages = [
        {"role": "system", "content": build_naming_system_prompt(with_variables=want_vars)},
        {"role": "user", "content": build_naming_user_prompt(rec, max_code_chars=max_code_chars)},
    ]

    reply, err, elapsed = call_llm(
        endpoint, model, api_key, messages,
        temperature=temperature, json_mode=True, timeout=timeout,
    )
    if reply is None and err and err.startswith("HTTP 4"):
        reply, err, elapsed = call_llm(
            endpoint, model, api_key, messages,
            temperature=temperature, json_mode=False, timeout=timeout,
        )

    out: dict[str, Any] = {
        "project": rec.get("project", ""),
        "binary": rec.get("binary", ""),
        "addr": rec.get("addr", ""),
        "gt_name": gt_name,
        "gt_vars": gt_vars,
        "elapsed_s": round(elapsed, 3),
        "error": err,
        "valid_json": False,
        "pred_name": "",
        "pred_vars": {},
        "func_exact": 0.0,
        "func_f1": 0.0,
        "var_f1_sum": 0.0,
        "var_exact_sum": 0.0,
        "var_gt_count": len(gt_vars),
        "var_pred_count": 0,
        "var_valid_ident": 0,
        "var_collisions": 0,
    }
    if reply is None:
        return out

    obj = extract_json_object(reply)
    if obj is None:
        out["error"] = "no JSON object in reply"
        return out

    out["valid_json"] = True
    pred_name = sanitize_name(str(obj.get("name", "")))
    out["pred_name"] = pred_name
    out["confidence"] = obj.get("confidence")
    out["func_exact"] = 1.0 if (pred_name and pred_name.lower() == gt_name.lower()) else 0.0
    out["func_f1"] = subtoken_f1(pred_name, gt_name)

    if want_vars and isinstance(obj.get("variables"), dict):
        pred_vars = {str(k): str(v) for k, v in obj["variables"].items()}
        out["pred_vars"] = pred_vars
        seen_vals: set[str] = set()
        for k, v in pred_vars.items():
            out["var_pred_count"] += 1
            if is_valid_c_ident(v):
                out["var_valid_ident"] += 1
            if v in seen_vals:
                out["var_collisions"] += 1
            seen_vals.add(v)
        for k, gv in gt_vars.items():
            pv = pred_vars.get(k, "")
            if pv:
                out["var_f1_sum"] += subtoken_f1(pv, gv)
                if pv.lower() == gv.lower():
                    out["var_exact_sum"] += 1.0
    return out


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"count": 0}
    valid_json = sum(1 for r in results if r["valid_json"])
    errors = sum(1 for r in results if r["error"])
    func_exact = sum(r["func_exact"] for r in results) / n
    func_f1 = sum(r["func_f1"] for r in results) / n

    var_gt_total = sum(r["var_gt_count"] for r in results)
    var_pred_total = sum(r["var_pred_count"] for r in results)
    var_valid_total = sum(r["var_valid_ident"] for r in results)
    var_collisions = sum(r["var_collisions"] for r in results)
    var_f1 = (sum(r["var_f1_sum"] for r in results) / var_gt_total) if var_gt_total else 0.0
    var_exact = (sum(r["var_exact_sum"] for r in results) / var_gt_total) if var_gt_total else 0.0
    var_valid_rate = (var_valid_total / var_pred_total) if var_pred_total else 1.0
    avg_s = sum(r["elapsed_s"] for r in results) / n

    return {
        "count": n,
        "errors": errors,
        "valid_json_rate": round(valid_json / n, 4),
        "func_exact": round(func_exact, 4),
        "func_subtoken_f1": round(func_f1, 4),
        "var_gt_total": var_gt_total,
        "var_exact": round(var_exact, 4),
        "var_subtoken_f1": round(var_f1, 4),
        "var_valid_ident_rate": round(var_valid_rate, 4),
        "var_collisions": var_collisions,
        "avg_seconds_per_func": round(avg_s, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate an LLM on Kraftwerk RE naming benchmark")
    ap.add_argument("eval_jsonl", help="eval_raw.jsonl from build_dataset.py (or kraftwerk-extract)")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="Evaluate at most N records (0 = all)")
    ap.add_argument("--max-code-chars", type=int, default=7000)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--out-report", default="", help="Write summary metrics JSON here")
    ap.add_argument("--out-preds", default="", help="Write per-function predictions JSONL here")
    ap.add_argument("--compare", default="", help="Baseline report JSON to print deltas against")
    args = ap.parse_args()

    records: list[dict[str, Any]] = []
    with Path(args.eval_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if args.limit > 0:
        records = records[: args.limit]
    if not records:
        print("error: no evaluation records loaded", file=sys.stderr)
        return 1

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.parallel)) as ex:
        futs = [
            ex.submit(
                eval_one, rec, args.endpoint, args.model, args.api_key,
                args.temperature, args.timeout, args.max_code_chars,
            )
            for rec in records
        ]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            results.append(fut.result())
            if i % 25 == 0 or i == len(records):
                print(f"\rEvaluated {i}/{len(records)}...", end="", file=sys.stderr)
    print("", file=sys.stderr)

    summary = aggregate(results)
    summary["wall_seconds"] = round(time.monotonic() - t0, 2)
    summary["endpoint"] = args.endpoint
    summary["model"] = args.model

    if args.out_preds:
        with Path(args.out_preds).open("w", encoding="utf-8") as pf:
            for r in results:
                pf.write(json.dumps(r, ensure_ascii=False) + "\n")
    if args.out_report:
        Path(args.out_report).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    baseline = json.loads(Path(args.compare).read_text(encoding="utf-8")) if args.compare else None
    print("\n=== Kraftwerk RE Naming Benchmark ===")
    for k in (
        "count", "errors", "valid_json_rate", "func_exact", "func_subtoken_f1",
        "var_gt_total", "var_exact", "var_subtoken_f1", "var_valid_ident_rate",
        "var_collisions", "avg_seconds_per_func", "wall_seconds",
    ):
        val = summary.get(k)
        delta_str = ""
        if baseline and isinstance(val, (int, float)) and isinstance(baseline.get(k), (int, float)):
            d = val - baseline[k]
            delta_str = f"  ({d:+.4f})" if isinstance(val, float) else f"  ({d:+d})"
        print(f"  {k:24s}: {val}{delta_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
