Kraftwerk™ 0.4.0 — an MLIR-based lifter and deobfuscator for obfuscated code.

## What's new in 0.4.0

**.NET / CIL support** (new)
- **`kraftwerk-clr`** and Studio sessions for .NET / CIL assemblies (`.dll`, `.exe`, single-file bundles) and Portable PDBs: metadata reader, `clr` MLIR dialect, CIL lifter, abstract interpreter, deobfuscation, and pseudo-C# output.

**Windows `.lib` (COFF archive) support** (new)
- Open static `.lib` archives and short import libraries directly: COFF object section mapping, symbol resolution, synthetic `.idata`/`.plt` thunks, and x86-64/x86-32/ARM64 relocations.

**Crypto & GUID analysis** (new)
- Detect common crypto S-boxes, tables, and IVs (AES, DES, SHA-256/SHA-512, etc.) and crypto library structs (OpenSSL, mbedTLS, LibTomMath, wolfSSL, Crypto++), with a new **Crypto** pane, `find_crypto` tool, and crypto function xrefs.
- Detect Windows GUIDs (16-byte binary and string forms) with a new **GUIDs** pane, `find_guids` tool, and data xrefs.

**C++ RTTI, function discovery & Lean verification**
- Parallel function discovery, C++ RTTI parsing, typed `this` pointers, virtual call resolution, and vtable links in pseudo C.
- Lean verification of MBA/deobfuscation steps and VM handler behavior summaries.

**Pseudo C, PDB & Kraftwerk Studio improvements**
- Inline string literals, `strcpy`/`memcpy`/`memset` idioms, hidden stack canaries (`__security_check_cookie`), Win64 stack argument naming (`arg5..`), demangled C++ callee names, and `void` return inference across branches.
- Unicode strings and data xrefs in the Strings pane; PDB file open/drop dialog and Windows RSDS lookup; reduced peak memory during cold PDB/DWARF loads; x64 prolog frame-pointer recovery and EH funclet handling; content-addressed uploads.

## About Kraftwerk

**Lifting**: x86-64, i386, AArch64, ARMv7 and eBPF machine code (ELF, PE, Mach-O, COFF `.lib`) to the `mach` dialect, LLVM IR, pseudo C and recompiled assembly, differentially tested against Unicorn and real hardware; .NET / CIL assemblies to the `clr` dialect and pseudo-C#; Android DEX/APK and Java class files/JARs to typed Java SSA (`jir`) and Java; WebAssembly to the `wasm` dialect; JavaScript and inline HTML `<script>` blocks to the `js` dialect and deobfuscated JavaScript.

**ML model files**: static safety checks for pickle/PyTorch, TorchScript, GGUF, safetensors, ONNX and Keras files.

**Deobfuscation**: exact resolution of jump tables and computed jumps, opaque predicates, MBA simplification (SiMBA++), Lean verification, DEX string decryption and control-flow un-flattening, JavaScript deobfuscation (string arrays/base64/RC4, proxy objects, control-flow unflattening, `eval`/`Function`/JSFuck unpacking, anti-debug guards, int32 MBA and Z3 opaque predicates), native and JavaScript VM devirtualization (`vm` dialect), and CVE fix matching with Z3.

**Kraftwerk Studio**: a local web UI (`kraftwerk-server BINARY`, then http://127.0.0.1:8765) with disassembly, graph, hex, xrefs, synced output views, .NET, DEX/APK and JavaScript sessions, background lifts, a project database and a local LLM agent.

Packages: `linux-x64` (glibc 2.35+, Ubuntu 22.04 or later), `windows-x64` (Windows 10+), and `macos-arm64` (Apple Silicon, macOS 14+). See README.txt inside. Checksums in SHA256SUMS.txt.

Release builds leave out the CPU emulator (Unicorn, GPL-2.0-only): the emulate tool and PE loader emulation are not available; build from source with `--unicorn` for them.

Build it yourself: `scripts/build.sh --package` (Linux / macOS) or `scripts\build.ps1 -Package` (Windows).

This is a pre-release: expect rough edges.
