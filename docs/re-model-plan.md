# Kraftwerk RE Model Training Plan

Design and roadmap for training private, local reverse-engineering models
tailored directly to Kraftwerk's MLIR/LLVM/pseudo-C pipeline and running on a
single **AMD Radeon RX 7900 XTX (24 GB VRAM, RDNA3 `gfx1100`)**.

---

## 1. Goals & Core Architecture

We want local models that improve Kraftwerk across two distinct capabilities:

1. **Semantic RE Understanding & Naming (Model A — Fine-tuned Code LLM)**:
   - Higher-quality pseudo-C parameter and local variable names (`runNaming`).
   - Better stripped function names, one-line behavioral summaries, and
     calibrated confidence scores.
   - Struct / type / prototype recovery from pointer-offset accesses.
   - Windows internals, compiler boilerplate, crypto/obfuscation idioms, and
     strong Kraftwerk Studio `AgentPane` tool use.
2. **Open-Source Function Identification & Direct CVE Version Spotting
   (Model B — Contrastive IR/Pseudo-C Embedding Model + Local Index)**:
   - Identify statically linked / stripped open-source library functions across
     compilers, optimization levels, and architectures.
   - Aggregate function matches across a binary to spot older library versions
     directly.
   - Feed exact candidate stripped function addresses into `lib/Service/CVE.cpp`
     so Kraftwerk's Z3 guard prover decides `patched` vs. `vulnerable` (handling
     distro backports without LLM hallucination).

### Why Two Models Instead of One

Trying to fine-tune a generative LLM to memorize exact open-source functions and
version numbers across hundreds of libraries causes version hallucination and
goes stale on every new release/CVE. Kraftwerk's MLIR/LLVM lifting pipeline
already normalizes ISAs (x86-64, AArch64, x86, ARMv7, RISC-V) into canonical
optimized LLVM IR and pseudo-C, which makes a **hybrid two-model architecture**
far stronger:

```text
Stripped binary
   │
   ▼  Kraftwerk LiftPipeline (MLIR -> opt LLVM IR + pseudo C)
   ├──────────────────────────────────────────┐
   ▼                                          ▼
Model B (IR/Pseudo-C Encoder, ~150-600M)    Model A (Fine-tuned Code LLM, 7B-32B GGUF)
   │  ANN search (USearch/HNSW)               ▲  via llama-server (--llm)
   ▼                                          │
Local OSS Index (OpenSSL, zlib, curl, ...)    │  (optional RAG: top-K OSS matches)
   │                                          │
   ├─► Library + Version aggregation          ├─► Function & variable naming
   │   ("libpng 1.6.37 -> candidate CVEs")    ├─► Struct / prototype recovery
   └─► Stripped candidate addrs ──► CVE.cpp (Z3 proof)
```

---

## 2. Phase 1 & 2 Scope (Immediate Focus: Private RX 7900 XTX)

### 2.1 Dataset Extractor: `tools/kraftwerk-extract`

Existing public decompilation datasets use Hex-Rays or Ghidra pseudo-C (`v1`,
`a1`, `iVar1`). Training directly on **Kraftwerk's own pseudo-C** (`t1`, `ret_2`,
`rdi`, `local_18`, `stack + 0xffbc`) eliminates distribution shift.

`kraftwerk-extract` reuses Kraftwerk's existing C++ libraries
(`Session`, `DebugInfo`, `PrototypeDB`, `LiftPipeline`, `PseudoC`, `VarNames`)
to produce 100%-aligned training pairs:

1. **Load Ground Truth** (`DebugImport` + `PrototypeDB` overlay):
   - Function names (demangled + linkage), prototypes (return type, parameter
     names and types), applied stack locals (`appliedLocals`), register-held
     variable location ranges (`registerVarNamesAt`), and referenced record
     definitions (`RecordType::text()`).
   - Optional `--from-project-db` mode to harvest your own manual renames,
     variable names, comments, and user types from Kraftwerk Studio `.kraftwerk.db`
     databases.
2. **Lift Stripped** (no debug overlay, no `registerVarsFrom`):
   - Target function named `sub_<addr>`.
   - Configurable `--mask-callees=<0.0..1.0>` masks internal callee/global names
     as `sub_<addr>` / `dat_<addr>` while preserving external imports and string
     literals — matching both cold-start and warm-start stages of `runNaming`.
   - `wantAsm = false`, `wantLLVM = false` for high-throughput batch extraction.
   - Runs in an isolated temporary project directory (deleted on exit) so it
     never pollutes `~/.local/share/kraftwerk/projects` or writes `.kraftwerk.db`
     files beside corpus binaries.
3. **Align Stripped Variables to Ground Truth**:
   - **Parameters**: matched by ABI parameter position (`rdi`/`rcx`/`x0`, ...)
     against `Prototype::params`.
   - **Stack slots**: matched by offset from entry SP (`local_<hex>` / `arg_<hex>`)
     against `PrototypeDB::appliedLocals(addr)`.
   - **Register-held temporaries (`tN`)**: matched by decoding the assignment
     instruction at `lineAddrs[i]` and querying `Session::registerVarNamesAt(addr + len)`
     (the exact same rule as `nameRegisterVars` in `LiftPipeline.cpp`).
4. **Emit JSONL** (one record per function) with stripped pseudo-C, stripped
   LLVM IR, signature line, imports, strings, and ground-truth metadata (`name`,
   `prototype`, `variables`, `structs`, `has_locals`).

### 2.2 Private Data Corpus (3 Complementary Tiers)

Target **150k–300k deduplicated, filtered functions** for v1:

| Tier | Sources | What It Teaches | Target Volume |
| :--- | :--- | :--- | :--- |
| **1. Full-symbol DWARF (OSS)** | 40–60 C/C++ repos (OpenSSL, zlib, curl, SQLite, libpng, git, nginx, redis, ffmpeg, musl, busybox, etc.) built with GCC & Clang at `-O1`, `-O2`, `-Os` with `-g`, or distro `-debuginfo`/`-dbgsym` packages | Local variable names, parameter names, struct layouts, idiomatic C naming | ~120k–180k funcs |
| **2. Windows Private PDBs** | Open-source Windows C/C++ projects built with MSVC `/Zi` (`/O2`, `/Od`): ReactOS, 7-Zip, System Informer, `vcpkg` builds of curl/OpenSSL/zlib/SQLite | MSVC codegen idioms, Win64 ABI (`rcx/rdx/r8/r9`), Win32 types (`HANDLE`, `HRESULT`, `DWORD`), locals + structs | ~30k–60k funcs |
| **3. Windows Public PDBs (MS Symsrv)** | Windows system DLLs/EXEs (`ntdll`, `kernelbase`, `advapi32`, `crypt32`, `bcrypt`, `rpcrt4`, `winhttp`, `ole32`, `ntoskrnl`, etc.) using Kraftwerk's `debugDownloads` + `extractCab` | Real-world Windows internals, NTAPI/COM/SEH/CRT boilerplate, function naming. **Important:** MS public PDBs strip local variable names, so these examples train with the *function-only* prompt (`kNamingPrompt`), never teaching empty `"variables"` maps. | ~40k–80k funcs |
| **4. Studio DBs & Synthetic Traces (Optional)** | Personal annotated `.kraftwerk.db` projects + teacher-generated 1-line comments, calibrated confidences, and `AgentPane` tool-use traces | Behavioral comments, calibrated `confidence`, multi-step Studio agent tool calling | ~15k–25k examples |

### 2.3 Dataset Construction & Filtering (`scripts/re-model/build_dataset.py`)

- **Strict binary/project-level holdout split** (deterministic hash of
  `project`/`binary` name so no functions from an eval binary ever leak into
  training).
- **Deduplication** by normalized stripped pseudo-C hash.
- **Quality filtering**:
  - Drop trivial wrappers (`ir_ops < 5` or `< 3` code lines) and oversized
    functions (`> 7000` chars, matching `NamingOptions::maxCodeChars`).
  - Drop compiler-generated/garbage names and functions with zero informative
    identifiers.
- **Multi-task SFT mixture**:
  1. **Exact `runNaming` (func + vars)**: verbatim `kNamingPrompt` +
     `kNamingVariablesPrompt` and user prompt layout from
     `tools/kraftwerk-server/kraftwerk-server.cpp`.
  2. **Exact `runNaming` (func-only)**: `kNamingPrompt` only (used for public
     PDBs where `has_locals == false` and for LLVM IR fallback examples).
  3. **Struct & prototype recovery**: stripped pseudo-C → C prototype +
     referenced `struct` definitions.
  4. **General coding / tool-calling replay (~15–20%)**: prevents catastrophic
     forgetting so the model remains a strong interactive `AgentPane` assistant.

### 2.4 Evaluation Benchmark (`scripts/re-model/eval.py`)

Run **before** training (against the unmodified base model in `llama-server`)
and after every training iteration:

- **JSON & C identifier compliance**: % valid JSON, % valid non-reserved C
  identifiers, 0 intra-function collisions.
- **Function naming**: subtoken F1 (splitting `snake_case`, `camelCase`, `::`)
  and exact-match rate.
- **Variable naming**: per-variable subtoken F1, exact match, precision/recall
  on named vs. unnamed temporaries.
- **Latency & throughput**: tokens/sec and functions/min on the RX 7900 XTX.

### 2.5 RX 7900 XTX (24 GB VRAM, `gfx1100`) Training Recipe

- **Runtime**: `rocm/pytorch:latest` Docker container passing `/dev/kfd` and
  `/dev/dri` (avoids host distro ROCm dependency conflicts).
  - Recommended RDNA3 env vars:
    - `PYTORCH_TUNABLEOP_ENABLED=1`
    - `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`
- **Base model (v1)**: `Qwen/Qwen2.5-Coder-7B-Instruct` (or `Qwen/Qwen3-8B`).
- **Precision**: **Pure `bf16` LoRA** (no 4-bit `bitsandbytes` needed on 7B–8B!):
  - Base weights (bf16): ~15 GB
  - LoRA (`r=32, alpha=64`, all linear projections) + AdamW states: ~1.5 GB
  - Activations (`gradient_checkpointing=True`, `max_seq_len=4096`,
    `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`): ~3–5 GB
  - **Peak VRAM**: ~20–22 GB — fits natively in 24 GB with clean convergence.
- **Export & Deployment**:
  1. Merge LoRA adapter (`peft.merge_and_unload()`).
  2. Convert to GGUF (`convert_hf_to_gguf.py`) and quantize to `Q6_K` or `Q8_0`.
  3. Serve via `llama-server` (Vulkan or HIP `gfx1100`) and point
     `kraftwerk-server --llm=http://127.0.0.1:8080/v1` at it — zero changes
     required in `kraftwerk-server`.
- **v2 Scaling**: Once v1 beats the baseline cleanly on `eval.py`, scale to a
  14B model (ROCm `bitsandbytes` QLoRA) or add DPO/GRPO preference tuning on
  identifier validity and calibration.

---

## 3. Phase 3 & 4 Roadmap (OSS Function Matching & Direct CVE Spotting)

Once Phase 1 & 2 are working:

1. **Multi-version OSS build matrix**: Compile 50–100 high-value C/C++
   libraries (OpenSSL, zlib, libpng, libjpeg-turbo, libcurl, SQLite, libexpat,
   libxml2, FFmpeg, libarchive, FreeType, mbedTLS, wolfSSL, lz4, zstd, etc.)
   across historical release tags (especially around OSV CVE fix commits) and
   `{GCC, Clang, MSVC} × {-O2, -Os, -O3} × {x86-64, AArch64}`.
2. **Contrastive Function-Embedding Model (Model B, 150M–600M)**:
   - Train on `(canonicalized_ir_or_c_build_A, canonicalized_ir_or_c_build_B)`
     positive pairs from the same source function using InfoNCE loss + hard
     negatives from the same library.
   - Fits effortlessly on the RX 7900 XTX in a few hours.
3. **Local Vector Index + Version Aggregation**:
   - Store quantized embeddings in a header-only C++ HNSW index (USearch) +
     SQLite metadata (`function -> project, name, version_set, constants`).
   - Aggregate matched functions across a binary and intersect version-discriminating
     functions to report *"Detected libpng ~1.6.37 (confidence 0.96, N known CVEs)"*.
4. **Integration with `lib/Service/CVE.cpp` & `AgentPane`**:
   - Use Model B matches as stripped-function candidate resolution inside
     `cve_match` (handling functions with zero string references), then run
     Kraftwerk's existing Z3 guard proof for exact patched/vulnerable verdicts.
   - Inject top-K OSS matches as RAG context into `runNaming` and `AgentPane`.

---

## 4. Implementation Checklist

- [x] `tools/kraftwerk-extract/` — C++ stripped-vs-debug dataset extractor + lit regression test
- [x] `scripts/re-model/build_dataset.py` — filtering, dedup, binary-level train/eval split, Kraftwerk prompt formatting
- [x] `scripts/re-model/eval.py` — OpenAI-compatible benchmark harness for `llama-server`
- [x] `scripts/re-model/train_rocm.py` & `scripts/re-model/Dockerfile.rocm` — RX 7900 XTX bf16 LoRA recipe + GGUF export helper
- [x] Smoke test on local DWARF + PDB binaries and record baseline `eval.py` numbers
- [x] Scale corpus extraction (25 OSS DWARF projects + 6,931 Windows DLL/PDB pairs) & train Model A v1 (`Qwen3-8B` Q6_K + `DFlash`)
- [x] Phase 3 C++ & tooling: `lib/Service/OssIndex.cpp`, `CVE.cpp` stripped candidate resolution + version spotting, `oss_identify` tool, `test/Service/oss-index-cve.test`, `build_oss_multiversion.py`, `build_oss_index.py`, `build_contrastive_pairs.py`, `train_encoder.py`
- [x] Phase 3 data & Model B training: **22-library / 76-version** multi-version OSS corpus (`curl`, `openssl`, `sqlite`, `wolfssl`, `libxml2`, `brotli`, `libuv`, `lua`, `libyaml`, `zlib`, `libpng`, `libwebp`, `libjpeg-turbo`, `libexpat`, `libarchive`, `freetype`, `c-ares`, `cjson`, `lz4`, `nghttp2`, `pcre2`, `xz`), Model B (`Qwen3-Embedding-0.6B` LoRA -> 610 MB `Q8_0` GGUF, Recall@1 `33.8% -> 58.4%`, MRR `0.427 -> 0.677`), and 84.2 MB `oss-index.db` with 61,528 signatures (35,819 version-discriminating) and 1024-d `int8` semantic vectors (published at `pgarba/kraftwerk-re-oss-embed-0.6b-v1-gguf`)
- [x] Model A v2 comparison: `NVIDIA-Nemotron-3.5-Bolt-E4B` 2,000-step run & head-to-head benchmark vs `Qwen3-8B` v1 (`Qwen3-8B` kept as primary all-rounder at `pgarba/kraftwerk-re-qwen3-8b-v1-gguf`; `Bolt-E4B` published as a fast batch-naming companion at `pgarba/kraftwerk-re-bolt-e4b-v1-gguf`)
- [x] Kraftwerk Studio Local AI & OSS/CVE UI: managed `llama-server` lifecycle (`ModelManager.h/.cpp`, `/api/models/*`, GPU auto-detection, one-click Hugging Face downloads), toolbar **Models…** 3-tab manager, 1-click **Name (AI)** in `OutputPane`, and **OSS Libraries** scanner + stripped **CVE Check** integration in `CvePane` (`test/Service/models-api.test`)

---

## 5. Model A v2 Roadmap (Planned — Fixing Win64 Local Variable Naming)

During real-world testing of `Qwen3-8B v1` on stripped Windows PE binaries, we observed that Windows public PDBs in `v1-dataset` introduced a training-data shortcut: because Microsoft public PDBs strip all local variables (leaving only `rcx -> this` on C++ methods), training those rows under `kNamingVariablesPrompt` caused Model A v1 to emit `"Implements Foo::Bar."` + `"variables": {"rcx": "this"}` on Win64 functions and skip `t1..tN`/`ret`/`local_*` locals.

For **Model A v2**, fix the dataset & training mixture as follows:

1. **Strict separation of public-PDB rows (`scripts/re-model/build_dataset.py` & `make_v1_mix.py`):**
   - Never train rows where `has_locals == false` (or where `variables` only maps `rcx -> this`) with `kNamingVariablesPrompt`. Train public-PDB rows strictly on the function-only prompt (`kNamingPrompt`), so `kNamingVariablesPrompt` ONLY ever sees functions with real parameter and local variable names.
2. **Win64 ABI training data with full local variables:**
   - Cross-compile the OSS C/C++ corpus for Win64 ABI (`clang --target=x86_64-windows-gnu -O2 -g` / MinGW or MSVC `/Zi` private PDBs) so the model learns Win64 register parameters (`rcx, rdx, r8, r9`, `xmm0..3`) alongside full local variable names (`t1..tN`, `ret`, `local_*`).
   - Optionally add Win64 register-remapping augmentation (`rdi->rcx`, `rsi->rdx`, `rdx->r8`, `rcx->r9`) on SysV DWARF functions during dataset construction.
3. **Richer comments & variable coverage:**
   - Replace repetitive `"Implements Class::Method."` synthetic comments on PDB rows with either concise behavioral summaries or omit boilerplate comment supervision where no behavioral description exists.
   - Add an explicit **Win64 local-variable F1 / non-`this` recall** metric to `scripts/re-model/eval.py` so v2 is gated on real local variable naming quality on Windows binaries.
4. **DFlash drafter adaptation (optional speed boost):**
   - Fine-tune the 5-layer `DFlash` drafter on hidden states of `Model A v2` to raise speculative acceptance from ~35–45% toward 70%+ (targeting 250–350+ t/s on RX 7900 XTX).
