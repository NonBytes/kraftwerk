# Evaluation

Results of Kraftwerk on public obfuscator corpora. The samples are not
redistributed here; each section says where to get them.

## obfuscator-samples (2026-12-14)

Corpus: [SamuelTulach/obfuscator-samples](https://github.com/SamuelTulach/obfuscator-samples),
release `0fbbf31` (the Git LFS objects are no longer served; use the release
archive). The same set of small Windows x64 test programs, built once clean
and once per protector.

### Method

- For each protector's "selected functions" build, the function address is
  taken from the clean build's PDB. Selected builds keep the original
  layout, so the same address is lifted in the protected build.
- Per function:
  - `kraftwerk-lift --survey --resolve`: gaps (bytes that could not be
    decoded on a reachable path) and unresolved indirect jumps.
  - `kraftwerk-lift --resolve --mba --abi=win64 --emit=llvm`, then LLVM
    `opt -O2`: instruction count (without `insertvalue`/`extractvalue`),
    compared with the same function lifted from the clean build.
- "Size ~clean" counts functions within 1.2x of the clean function.

### Code-mutation protectors

| Protector (selected build) | Functions | Gap-free | No unresolved jump | Size ~clean (≤1.2x) | Median size vs clean |
|---|---|---|---|---|---|
| Alcatraz | 153 | 153 | 111 | 42 | 3.97x |
| Perses | 145 | 145 | 71 | 117 | 1.00x |
| es3n1n obfuscator | 137 | 82 | 127 | 112 | 1.00x |
| binprotect | 119 | 108 | 99 | 35 | 7.65x |

- **Alcatraz**: the mov obfuscation (`pushfw`, constant chain, `popfw`,
  opaque `cmp`/`jne` with an unbalanced dead side) is removed completely.
  What remains is its control-flow flattening (state value, compare-chain
  dispatcher, cases jump back), which `--resolve` does not undo yet. This
  accounts for the unresolved jumps and the larger size.
- **Perses**: the computed jump into each function (`call $+5;
  add [rsp], k; ret`) resolves. The rest are calls rewritten as
  `push target; ret` where the target is an API address found at run time.
- **es3n1n obfuscator**: removed; output matches the clean size. The
  reported gaps are junk `enter` instructions behind opaque predicates
  that Kraftwerk proves false; none reach the final output.
- **binprotect**: its own virtual machine; not devirtualized.

### Virtualizing protectors

None devirtualizes yet (`--devirtualize`, on the virtualized builds of the
arithmetic, constants and crackme programs). Where it stops:

| Protector | Where it stops |
|---|---|
| VMProtect 3.7.2, 3.12.0 | Runs 30–817 virtual instructions, then mostly an unresolved handler jump; also untracked VM-context loads/stores, branches on input data, traps |
| Code Virtualizer (Tiger, Fish, Dolphin) | "a stack address escapes into memory" (the VM context keeps stack pointers in memory) |
| Enigma Protector | VM is in packed sections. `--emulate-loader` runs the unpacker through 5910 Windows API calls, then stops where it opens its own executable (needs emulated file APIs serving the image) |

### Not evaluated

- OLLVM and xVMP builds: recompiled, and the protected builds ship no
  symbols, so the clean build's addresses do not apply.
- The "full" builds (layout differs from the clean build).

### Open work

1. Control-flow unflattening by threading the state value per edge.
2. `push target; ret` with a computed target lifted as an indirect call.
3. VM entries reached by `call`, where the return address is the bytecode
   key.
4. Emulated file APIs that serve the image's own bytes.
5. Function mapping for recompiled builds.
