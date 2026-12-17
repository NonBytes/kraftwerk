#!/usr/bin/env python3
"""Train Model B: a contrastive pseudo-C function embedding encoder on RX 7900 XTX.

Default base model: `Qwen/Qwen3-Embedding-0.6B` (native `llama.cpp` GGUF
embedding support via `convert_hf_to_gguf.py` + `llama-server --embedding`).

Loss: symmetric InfoNCE / MultipleNegativesRankingLoss with both in-batch
negatives and explicit same-library hard negatives (`anchor, positive, negative`).
Evaluates zero-shot Recall@1 / Recall@5 / MRR on held-out unseen libraries
before training and after every epoch, then optionally merges the LoRA adapter
for direct GGUF export.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Standard Qwen3-Embedding last-token pooling (works for both left & right padding)."""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


class TripletDataset(Dataset):
    def __init__(self, path: Path, max_samples: int = 0) -> None:
        self.rows: list[dict[str, str]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.rows.append(json.loads(line))
                if max_samples > 0 and len(self.rows) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return self.rows[idx]


class LengthBucketBatchSampler:
    """Group similar-length triplets into micro-batches (cuts padding waste ~3x
    and makes in-batch negatives harder by matching function lengths)."""

    def __init__(self, rows: list[dict[str, str]], batch_size: int, seed: int = 42) -> None:
        self.lengths = [
            max(len(r["anchor"]), len(r["positive"]), len(r["negative"]))
            for r in rows
        ]
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        # Add small jitter to lengths so bucket boundaries vary across epochs.
        order = sorted(
            range(len(self.lengths)),
            key=lambda i: self.lengths[i] + rng.randint(-120, 120),
        )
        batches = [
            order[i : i + self.batch_size]
            for i in range(0, len(order) - self.batch_size + 1, self.batch_size)
        ]
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size


def backbone_of(model: torch.nn.Module) -> torch.nn.Module:
    """Return the transformer backbone (skipping lm_head) through PEFT wrappers."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    return m.model if hasattr(m, "model") else m


@torch.no_grad()
def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: list[str],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    backbone = backbone_of(model)
    chunks: list[torch.Tensor] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        tok = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        out = backbone(**tok)
        emb = last_token_pool(out.last_hidden_state, tok["attention_mask"])
        emb = F.normalize(emb.float(), p=2, dim=-1)
        chunks.append(emb.cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def evaluate_retrieval(
    model: torch.nn.Module,
    tokenizer: Any,
    queries_path: Path,
    corpus_path: Path,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    queries = [json.loads(l) for l in queries_path.open("r", encoding="utf-8") if l.strip()]
    corpus = [json.loads(l) for l in corpus_path.open("r", encoding="utf-8") if l.strip()]
    if not queries or not corpus:
        return {}

    q_emb = encode_texts(model, tokenizer, [q["text"] for q in queries], max_length, batch_size, device)
    c_emb = encode_texts(model, tokenizer, [c["text"] for c in corpus], max_length, batch_size, device)

    sims = q_emb @ c_emb.T  # [Q, C]
    r1 = r5 = r10 = 0
    mrr = 0.0
    for i, q in enumerate(queries):
        target = (q["project"], q["func_name"])
        order = torch.argsort(sims[i], descending=True).tolist()
        for rank, cid in enumerate(order, 1):
            c = corpus[cid]
            if (c["project"], c["func_name"]) == target:
                if rank == 1:
                    r1 += 1
                if rank <= 5:
                    r5 += 1
                if rank <= 10:
                    r10 += 1
                mrr += 1.0 / rank
                break

    n = len(queries)
    return {
        "n_queries": n,
        "recall_at_1": r1 / n,
        "recall_at_5": r5 / n,
        "recall_at_10": r10 / n,
        "mrr": mrr / n,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Model B contrastive OSS function encoder on ROCm")
    ap.add_argument("--base-model", default="Qwen/Qwen3-Embedding-0.6B")
    ap.add_argument("--train-jsonl", required=True, help="train_triplets.jsonl from build_contrastive_pairs.py")
    ap.add_argument("--eval-queries", default="", help="eval_queries.jsonl")
    ap.add_argument("--eval-corpus", default="", help="eval_corpus.jsonl")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--merge-out", default="", help="Merged bf16 HF checkpoint ready for GGUF export")
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=16, help="Triplets per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--save-steps", type=int, default=400, help="Save intermediate adapter every N steps (0=off)")
    ap.add_argument("--eval-steps", type=int, default=0, help="Run retrieval eval every N steps (0=epoch end only)")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing (faster if VRAM permits)")
    ap.add_argument("--skip-zero-shot", action="store_true", help="Skip pre-training eval")
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(
            f"Device: {torch.cuda.get_device_name(0)} "
            f"({torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB)",
            flush=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    base.config.use_cache = False
    if not args.no_grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    eval_q = Path(args.eval_queries) if args.eval_queries else None
    eval_c = Path(args.eval_corpus) if args.eval_corpus else None
    if not args.skip_zero_shot and eval_q and eval_c and eval_q.is_file() and eval_c.is_file():
        m0 = evaluate_retrieval(model, tokenizer, eval_q, eval_c, args.max_length, 32, device)
        print(f"[Zero-shot eval] {json.dumps(m0)}", flush=True)

    ds = TripletDataset(Path(args.train_jsonl), args.max_train_samples)

    def collate(batch: list[dict[str, str]]) -> dict[str, Any]:
        anchors = [b["anchor"] for b in batch]
        positives = [b["positive"] for b in batch]
        negatives = [b["negative"] for b in batch]
        return {
            "a": tokenizer(anchors, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt"),
            "p": tokenizer(positives, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt"),
            "n": tokenizer(negatives, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt"),
        }

    batch_sampler = LengthBucketBatchSampler(ds.rows, args.batch_size, seed=args.seed)
    loader = DataLoader(ds, batch_sampler=batch_sampler, collate_fn=collate)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(10, int(total_steps * 0.05)),
        num_training_steps=max(1, total_steps),
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, 1):
            a_in = {k: v.to(device) for k, v in batch["a"].items()}
            p_in = {k: v.to(device) for k, v in batch["p"].items()}
            n_in = {k: v.to(device) for k, v in batch["n"].items()}

            backbone = backbone_of(model)
            a_emb = F.normalize(last_token_pool(backbone(**a_in).last_hidden_state, a_in["attention_mask"]).float(), dim=-1)
            p_emb = F.normalize(last_token_pool(backbone(**p_in).last_hidden_state, p_in["attention_mask"]).float(), dim=-1)
            n_emb = F.normalize(last_token_pool(backbone(**n_in).last_hidden_state, n_in["attention_mask"]).float(), dim=-1)

            # In-batch positives + hard negatives: [B, 2B]
            candidates = torch.cat([p_emb, n_emb], dim=0)
            logits = (a_emb @ candidates.T) / args.temperature
            labels = torch.arange(a_emb.shape[0], device=device)
            loss = F.cross_entropy(logits, labels) / args.grad_accum
            loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step % 25 == 0:
                    print(
                        f"epoch {epoch}/{args.epochs} step {global_step}/{total_steps} "
                        f"loss={running_loss / step:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"elapsed={(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                if args.save_steps > 0 and global_step % args.save_steps == 0:
                    ckpt_dir = out_dir / f"checkpoint-{global_step}"
                    model.save_pretrained(str(ckpt_dir))
                    print(f"Saved checkpoint -> {ckpt_dir}", flush=True)
                if args.eval_steps > 0 and global_step % args.eval_steps == 0 and eval_q and eval_c and eval_q.is_file() and eval_c.is_file():
                    me = evaluate_retrieval(model, tokenizer, eval_q, eval_c, args.max_length, 32, device)
                    print(f"[Step {global_step} eval] {json.dumps(me)}", flush=True)
                    model.train()

        if eval_q and eval_c and eval_q.is_file() and eval_c.is_file():
            me = evaluate_retrieval(model, tokenizer, eval_q, eval_c, args.max_length, 32, device)
            print(f"[Epoch {epoch} eval] {json.dumps(me)}", flush=True)

    adapter_dir = out_dir / "final-adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved Model B LoRA adapter -> {adapter_dir}", flush=True)

    if args.merge_out:
        print(f"Merging Model B adapter -> {args.merge_out}", flush=True)
        del model
        del base
        torch.cuda.empty_cache()
        cpu_base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="cpu")
        merged = PeftModel.from_pretrained(cpu_base, str(adapter_dir)).merge_and_unload()
        Path(args.merge_out).mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(args.merge_out, safe_serialization=True)
        tokenizer.save_pretrained(args.merge_out)
        print(f"Merged Model B checkpoint ready for GGUF export -> {args.merge_out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
