#!/usr/bin/env python3
"""bf16 LoRA (and optional 4-bit QLoRA) SFT trainer tuned for AMD RX 7900 XTX (24 GB).

Works natively on Linux with PyTorch ROCm (RDNA3 `gfx1100`) or inside
`rocm/pytorch:latest`. Trains on `train.jsonl` / `val.jsonl` using
`completion_only_loss=True` so 100% of the loss focuses on the predicted JSON
answer (function names, variable names, prototypes, structs) rather than the
input pseudo-C prompt.
"""

from __future__ import annotations

import argparse
import os
import types
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fine-tune a code LLM for Kraftwerk RE on RX 7900 XTX")
    ap.add_argument("--base-model", default="Qwen/Qwen3-8B",
                    help="HuggingFace model ID or local snapshot path")
    ap.add_argument("--train-jsonl", required=True, help="train.jsonl from build_dataset.py / make_v1_mix.py")
    ap.add_argument("--val-jsonl", default="", help="Optional validation JSONL (messages format)")
    ap.add_argument("--output-dir", required=True, help="Directory for LoRA checkpoints")
    ap.add_argument("--merge-out", default="",
                    help="If set, merge final LoRA into bf16 HF weights here for GGUF export")
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="Override total optimizer steps (-1 = use --epochs)")
    ap.add_argument("--max-train-samples", type=int, default=0,
                    help="Optional cap on training examples (0 = all)")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Per-device micro-batch size (1-2 fits 8B bf16 LoRA on 24 GB)")
    ap.add_argument("--grad-accum", type=int, default=16,
                    help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, default=500)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--qlora", action="store_true",
                    help="Use 4-bit NF4 QLoRA (requires ROCm bitsandbytes; needed for 14B+ on 24 GB)")
    ap.add_argument("--attn-impl", default="auto",
                    help="Attention implementation: auto, sdpa, or eager")
    ap.add_argument("--resume", default="", help="Resume from checkpoint path")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def to_prompt_completion(example: dict) -> dict:
    msgs = example["messages"]
    return {
        "prompt": msgs[:-1],
        "completion": [msgs[-1]],
    }


def main() -> int:
    args = parse_args()

    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.base_model)
    is_gemma4 = getattr(cfg, "model_type", "") == "gemma4"

    # RDNA3 / ROCm friendly defaults (keep TunableOp off for dynamic seq lengths).
    # Gemma 4's sliding-window attention + logit softcapping produces NaN grads
    # under ROCm AOTriton experimental SDPA; disable it and fall back to eager.
    if is_gemma4 and args.attn_impl in ("auto", "eager"):
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
    else:
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No ROCm/CUDA GPU visible to PyTorch. Check `/dev/kfd` and `/dev/dri` "
            "permissions and that PyTorch ROCm is installed."
        )
    print(
        f"Device: {torch.cuda.get_device_name(0)} "
        f"({torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB)",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict = {
        "dtype": torch.bfloat16,
        "device_map": {"": 0},
    }
    if args.attn_impl != "auto":
        model_kwargs["attn_implementation"] = args.attn_impl
    elif is_gemma4:
        model_kwargs["attn_implementation"] = "eager"
    elif not getattr(cfg, "audio_config", None):
        model_kwargs["attn_implementation"] = "sdpa"
    if args.qlora:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    model.config.use_cache = False

    # For multimodal / PLE models (e.g. Gemma4ForConditionalGeneration / Bolt-E4B),
    # scope LoRA strictly to the text backbone (plus PLE projections), and keep
    # unused vision/audio towers + the frozen 5+ GB per-layer embedding lookup
    # table on CPU so 3072-token batches have ample VRAM headroom on 24 GB GPUs.
    has_lm_sub = hasattr(model, "model") and hasattr(model.model, "language_model")
    if has_lm_sub:
        ple = getattr(model.model.language_model, "embed_tokens_per_layer", None)
        if ple is not None:
            orig_ple_fwd = ple.forward
            base_inner = model.model

            def _cpu_ple_forward(self, input_ids):
                # Trainer / accelerate may move the wrapped model back to GPU
                # during setup; lazily offload frozen towers + PLE table once.
                if self.weight.device.type != "cpu":
                    offloaded = []
                    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
                        sub = getattr(base_inner, attr, None)
                        if sub is not None:
                            sub.to("cpu")
                            offloaded.append(attr)
                    self.to("cpu")
                    offloaded.append("embed_tokens_per_layer")
                    torch.cuda.empty_cache()
                    vram_gb = torch.cuda.memory_allocated() / (1024**3)
                    print(
                        f"Offloaded frozen modules to CPU ({', '.join(offloaded)}); "
                        f"GPU model footprint: {vram_gb:.2f} GB",
                        flush=True,
                    )
                with torch.no_grad():
                    return orig_ple_fwd(input_ids.to("cpu")).to(
                        input_ids.device, non_blocking=True
                    )

            ple.forward = types.MethodType(_cpu_ple_forward, ple)

        target_modules = (
            r".*language_model.*\."
            r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
            r"per_layer_input_gate|per_layer_projection)$"
        )
    else:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    data_files = {"train": args.train_jsonl}
    if args.val_jsonl:
        data_files["validation"] = args.val_jsonl
    ds = load_dataset("json", data_files=data_files)

    train_ds = ds["train"]
    if args.max_train_samples > 0 and len(train_ds) > args.max_train_samples:
        train_ds = train_ds.select(range(args.max_train_samples))
    train_ds = train_ds.map(
        to_prompt_completion,
        remove_columns=train_ds.column_names,
        num_proc=min(8, os.cpu_count() or 1),
    )

    val_ds = None
    if "validation" in ds:
        val_ds = ds["validation"].map(
            to_prompt_completion,
            remove_columns=ds["validation"].column_names,
            num_proc=min(4, os.cpu_count() or 1),
        )

    sft_cfg = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_seq_len,
        packing=False,
        completion_only_loss=True,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=args.eval_steps if val_ds is not None else None,
        optim="adamw_torch",
        report_to="none",
        seed=args.seed,
        dataset_num_proc=min(8, os.cpu_count() or 1),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )

    trainer.train(resume_from_checkpoint=args.resume or None)

    adapter_dir = Path(args.output_dir) / "final-adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved final LoRA adapter -> {adapter_dir}", flush=True)

    if args.merge_out:
        print(f"Merging adapter into bf16 weights -> {args.merge_out}", flush=True)
        del trainer
        del model
        torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype=torch.bfloat16, device_map="cpu"
        )
        merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
        Path(args.merge_out).mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(args.merge_out, safe_serialization=True)
        tokenizer.save_pretrained(args.merge_out)
        print(f"Merged checkpoint ready for GGUF conversion -> {args.merge_out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
