Kraftwerk™ 0.5.0 — an MLIR-based lifter and deobfuscator for obfuscated code.

## What's new in 0.5.0

**RISC-V** (new)
- RV64GC (LP64D / LP64) and RV32 (ILP32D) through LLVM MC, with Zb*, Zicond, Zfa, Zfh, Zacas and Zabha; ELF and Android binaries, PLT stubs, jump tables and typed FP parameters in the C view.
- RVV 1.0 vector code with a static `vtype` dataflow (floating point, add-with-carry, mask scans, `vcompress`, `vrgatherei16`, `vfrec7` / `vfrsqrt7`).

**Local RE models and stripped-binary OSS matching** (new)
- A **Models…** manager in Studio: finds local GPUs, downloads the pre-trained GGUF models and the `oss-index.db`, and runs `llama-server` for the naming/agent model and the embedding encoder (32K context, flash attention, the GPU with the most VRAM).
- A multi-version OSS index identifies library versions in fully stripped binaries and feeds the matched functions to CVE matching.
- **Name (AI)** in the pseudo C view names functions, parameters and locals; large functions fall back to naming variables only.

**Memory snapshots and Windows binaries**
- Snapshot lifts no longer collapse to `__builtin_unreachable()` when a writable global that is zero in the file is dereferenced as a pointer.
- `GetProcAddress` / `dlsym` results are named `F_<Symbol>` and typed with the API's prototype; `LoadLibrary` / `dlopen` handles and the global slots they are stored in are named after the module and kept for the whole binary.
- Control Flow Guard dispatch thunks (`guard_dispatch_icall`, `jmp rax`) lift as indirect calls; stripped `__security_check_cookie` and `__chkstk` helpers are detected, so `rax` survives epilogue checks.
- PDB downloads from Microsoft's public symbol server, only on request, into a per-machine cache (`--symbol-server=none` turns it off).

**Pseudo C**
- String literals for strings at named data addresses (a function's `static const char[]`), pointer-typed parameters, `table[i]` indexing.
- Arguments of incomplete callees: restored volatile registers and proven stack arguments are kept.
- Negative stack offsets (`rsp - 0x30`) no longer print as `g_ffffffffffffffd0[rsp]`; no crash on wide constants stored through the first argument.
- x86: `call $+5` as a push, `pushfw` / `popfw`, more Windows API prototypes.

**Kraftwerk Studio**
- File and folder browser for binaries, memory dumps and models; Settings dialog with themes (including LCARS), fonts and sizes; clickable mapped addresses in the pseudo C.

## About Kraftwerk

**Lifting**: x86-64, i386, AArch64, ARMv7, RISC-V and eBPF machine code (ELF, PE, Mach-O, COFF `.lib`) to the `mach` dialect, LLVM IR, pseudo C and recompiled assembly, differentially tested against Unicorn and real hardware; .NET / CIL assemblies to the `clr` dialect and pseudo-C#; Android DEX/APK and Java class files/JARs to typed Java SSA (`jir`) and Java; WebAssembly to the `wasm` dialect; JavaScript and inline HTML `<script>` blocks to the `js` dialect and deobfuscated JavaScript.

**ML model files**: static safety checks for pickle/PyTorch, TorchScript, GGUF, safetensors, ONNX and Keras files.

**Deobfuscation**: exact resolution of jump tables and computed jumps, opaque predicates, MBA simplification (SiMBA++), Lean verification, DEX string decryption and control-flow un-flattening, JavaScript deobfuscation (string arrays/base64/RC4, proxy objects, control-flow unflattening, `eval`/`Function`/JSFuck unpacking, anti-debug guards, int32 MBA and Z3 opaque predicates), native and JavaScript VM devirtualization (`vm` dialect), and CVE fix matching with Z3.

**Kraftwerk Studio**: a local web UI (`kraftwerk-server BINARY`, then http://127.0.0.1:8765) with disassembly, graph, hex, xrefs, synced output views, .NET, DEX/APK and JavaScript sessions, background lifts, a project database and a local LLM agent.

Packages: `linux-x64` (glibc 2.35+, Ubuntu 22.04 or later), `windows-x64` (Windows 10+), and `macos-arm64` (Apple Silicon, macOS 14+). See README.txt inside. Checksums in SHA256SUMS.txt.

Release builds leave out the CPU emulator (Unicorn, GPL-2.0-only): the emulate tool and PE loader emulation are not available; build from source with `--unicorn` for them.

Build it yourself: `scripts/build.sh --package` (Linux / macOS) or `scripts\build.ps1 -Package` (Windows).

This is a pre-release: expect rough edges.
