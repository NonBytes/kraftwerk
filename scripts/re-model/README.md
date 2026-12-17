# Kraftwerk RE Model Training Pipeline (RX 7900 XTX)

End-to-end fine-tuning pipeline for Kraftwerk Studio (`runNaming`, pseudo-C
variable/function naming, and struct/type recovery). See
[`docs/re-model-plan.md`](../../docs/re-model-plan.md) for the full design.

Pre-trained GGUF weights and the prebuilt multi-version OSS index are published
on Hugging Face (and can also be downloaded and launched directly from Kraftwerk
Studio's toolbar **Models…** dialog):

- **Model A — Primary RE LLM (`Qwen3-8B` `Q6_K` + `DFlash` drafter):**
  [`pgarba/kraftwerk-re-qwen3-8b-v1-gguf`](https://huggingface.co/pgarba/kraftwerk-re-qwen3-8b-v1-gguf)
- **Model A — Fast batch-naming companion (`Nemotron-3.5-Bolt-E4B` `Q6_K`):**
  [`pgarba/kraftwerk-re-bolt-e4b-v1-gguf`](https://huggingface.co/pgarba/kraftwerk-re-bolt-e4b-v1-gguf)
- **Model B — OSS function encoder (`Qwen3-Embedding-0.6B` `Q8_0`) + 22-library `oss-index.db`:**
  [`pgarba/kraftwerk-re-oss-embed-0.6b-v1-gguf`](https://huggingface.co/pgarba/kraftwerk-re-oss-embed-0.6b-v1-gguf)

## 1. Extract Stripped-vs-Debug Pairs

Run `kraftwerk-extract` over binaries that have DWARF or PDB debug info (or
annotated Kraftwerk Studio `.kraftwerk.db` projects via `--use-project-db`):

```sh
# Linux ELF with DWARF (e.g. OSS compiled with -O2 -g, or -dbgsym)
kraftwerk-extract path/to/libz.so \
  --project=zlib --compiler=gcc-O2 \
  --mask-callees=1.0 -j 8 \
  -o raw/zlib-gcc-O2.jsonl

# Windows PE with PDB (local PDB or symsrv cache)
kraftwerk-extract path/to/target.dll \
  --pdb=path/to/target.pdb --project=target --compiler=msvc-O2 \
  -j 8 -o raw/target.jsonl
```

Tip: Extract each binary at two masking rates (`--mask-callees=1.0` and
`--mask-callees=0.4 --seed=101`) so the model learns both cold-start stripped
naming and bottom-up naming where some callees already have names.

## 2. Build Deduplicated Train/Eval Datasets

```sh
python3 scripts/re-model/build_dataset.py raw/ \
  -o dataset/ \
  --eval-projects zlib libpng \
  --include-types
```

Outputs:
- `dataset/train.jsonl` — deduplicated SFT examples in Kraftwerk's exact prompt schema
- `dataset/eval_raw.jsonl` — held-out projects for benchmarking (zero binary leakage)
- `dataset/stats.json` — split & task summary

## 3. Record Baseline Score on Your Current `llama-server`

```sh
python3 scripts/re-model/eval.py dataset/eval_raw.jsonl \
  --endpoint http://127.0.0.1:8080/v1 \
  --parallel 2 \
  --out-report runs/baseline.json \
  --out-preds runs/baseline-preds.jsonl
```

## 4. Fine-Tune on AMD RX 7900 XTX (24 GB VRAM, bf16 LoRA)

```sh
docker build -f scripts/re-model/Dockerfile.rocm -t kraftwerk-re-train .

docker run --rm -it \
  --device=/dev/kfd --device=/dev/dri \
  --group-add=video --ipc=host --shm-size=16G \
  -e TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
  -v "$PWD:/workspace" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -w /workspace kraftwerk-re-train \
  python3 scripts/re-model/train_rocm.py \
    --base-model Qwen/Qwen3-8B \
    --train-jsonl dataset/train.jsonl \
    --val-jsonl dataset/val.jsonl \
    --output-dir runs/qwen3-8b-re-v1 \
    --merge-out runs/qwen3-8b-re-v1-merged \
    --max-steps 2000 --batch-size 1 --grad-accum 16 --max-seq-len 3072
```

## 5. Export to GGUF, Serve with DFlash, & Re-Benchmark

```sh
# Inside your llama.cpp checkout:
python3 convert_hf_to_gguf.py path/to/qwen3-8b-re-v1-merged \
  --outtype f16 --outfile kraftwerk-re-qwen3-8b-v1-f16.gguf
llama-quantize kraftwerk-re-qwen3-8b-v1-f16.gguf kraftwerk-re-qwen3-8b-v1-q6_k.gguf Q6_K

# Optional: convert a Qwen3-8B DFlash drafter (e.g. z-lab/Qwen3-8B-DFlash-b16)
python3 convert_hf_to_gguf.py path/to/Qwen3-8B-DFlash-b16 \
  --target-model-dir path/to/Qwen3-8B \
  --outtype q8_0 --outfile qwen3-8b-dflash-b16-q8_0.gguf

# Serve for Kraftwerk Studio (on multi-GPU machines, set GGML_VK_VISIBLE_DEVICES=0
# to pin Vulkan to your primary GPU so layers are not split onto a display card;
# use --parallel 1 so AgentPane gets the full 32K context window):
GGML_VK_VISIBLE_DEVICES=0 llama-server \
  -m path/to/kraftwerk-re-qwen3-8b-v1-q6_k.gguf \
  -md path/to/qwen3-8b-dflash-b16-q8_0.gguf \
  --spec-type draft-dflash -ngl 99 -ngld 99 \
  --port 8080 --ctx-size 32768 --parallel 1 --flash-attn on \
  --reasoning-budget 0 --jinja

# Without a DFlash drafter (plain Q6_K target model):
GGML_VK_VISIBLE_DEVICES=0 llama-server \
  -m path/to/kraftwerk-re-qwen3-8b-v1-q6_k.gguf \
  -ngl 99 --port 8080 --ctx-size 32768 --parallel 1 --flash-attn on \
  --reasoning-budget 0 --jinja

# Benchmark against your saved baseline:
python3 scripts/re-model/eval.py dataset/eval_raw.jsonl \
  --endpoint http://127.0.0.1:8080/v1 \
  --parallel 4 \
  --compare runs/baseline.json \
  --out-report runs/v1.json
```

## 6. Phase 3: Multi-Version OSS Indexing, Version Spotting & CVE Matching

```bash
# Build & extract multi-version CVE-boundary OSS libraries (gcc -O2, clang -O2, gcc -Os):
python3 scripts/re-model/build_oss_multiversion.py --jobs 8

# Build the local SQLite OSS index (~/.cache/kraftwerk/oss-index.db is auto-detected):
python3 scripts/re-model/build_oss_index.py \
  corpus-private/oss-multiversion/extracted \
  -o ~/.cache/kraftwerk/oss-index.db

# Optional: serve Model B embeddings locally for semantic Tier 2 matching
# (Kraftwerk Studio's Models... dialog can also download and manage this for you):
GGML_VK_VISIBLE_DEVICES=0 llama-server \
  -m path/to/kraftwerk-re-oss-embed-0.6b-v1-q8_0.gguf \
  --embedding --pooling last -ngl 99 --port 8081 \
  --ctx-size 32768 --batch-size 16384 --ubatch-size 16384 --parallel 1

# Identify statically linked OSS libraries & versions in any stripped binary:
kraftwerk-server path/to/stripped-binary \
  --tool=oss_identify \
  --tool-args='{"embedding_endpoint":"http://127.0.0.1:8081/v1"}'

# Run CVE matching with stripped-function resolution via the OSS index + Z3 guard proof:
kraftwerk-server path/to/stripped-binary \
  --tool=cve_match \
  --tool-args='{"id":"CVE-2023-4863","embedding_endpoint":"http://127.0.0.1:8081/v1"}'

# Optional Model B contrastive function encoder (Qwen3-Embedding-0.6B LoRA):
python3 scripts/re-model/build_contrastive_pairs.py \
  corpus-private/oss-multiversion/extracted \
  -o corpus-private/model-b-dataset

python3 scripts/re-model/train_encoder.py \
  --train-jsonl corpus-private/model-b-dataset/train_triplets.jsonl \
  --eval-queries corpus-private/model-b-dataset/eval_queries.jsonl \
  --eval-corpus corpus-private/model-b-dataset/eval_corpus.jsonl \
  --output-dir runs/model-b-qwen3-emb \
  --merge-out runs/model-b-qwen3-emb-merged
```
