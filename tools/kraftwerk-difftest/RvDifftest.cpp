//===- RvDifftest.cpp - Lifted RISC-V code vs. Unicorn RISCV64/32 ----------===//
//
// The RISC-V side of kraftwerk-difftest (with an LLVM that has the RISCV
// target):
//
//   kraftwerk-difftest RV64-BINARY --func=NAME[:ARGKINDS] [--abi=lp64d]
//   kraftwerk-difftest --forms --arch=riscv64 [--filter=OPCODE-REGEX]
//
// RV32 binaries and --arch=riscv32 run the same way (Unicorn RISCV32,
// qemu-riscv32): x registers are compared as 32-bit values zero-extended,
// and the stack and scratch buffer lie below 4 GiB.
// Functions: lifted (with the state wrapper), lowered to LLVM, JIT-compiled
// for this host, then run against the original bytes in Unicorn (RV64GC)
// from the same random state: x1-x31, f0-f31, frm, the stack and a scratch
// buffer must match. ARGKINDS apply to a0-a7 (`any`, `small` 0..63, `edge`
// mostly boundary values, `ptr` into the scratch buffer, `0xADDR`); `d`/`s`
// give the next of fa0-fa7 a double / a NaN-boxed float. Image segments,
// stack and scratch are mapped at the same addresses in this process and in
// Unicorn (uc_mem_map_ptr). Calls out of the function run in Unicorn until
// they return to ra (the call bridge); ecall runs a fake kernel on both
// sides.
//
// Forms: random 16- and 32-bit words are decoded with LLVM MC and grouped by
// opcode; every opcode with a semantic gets up to --variants encodings. Each
// runs as one instruction in a page of `c.jr ra` (so every branch target
// returns), followed by `c.addi a6, 1` (a fall-through differs from a taken
// branch), with registers that are random, boundary values, or pointers into
// the scratch buffer, and f registers that are NaN-boxed or not.
//
//===----------------------------------------------------------------------===//

#include "A64Difftest.h"

#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Target/Common/Convention.h"
#include "kraftwerk/Target/RISCV/Decoder.h"
#include "kraftwerk/Target/RISCV/Lifter.h"
#include "kraftwerk/Target/RISCV/MachineState.h"
#include "kraftwerk/Target/RISCV/SemBuilder.h"
#include "kraftwerk/Target/X86/Passes.h"
#include "kraftwerk/Target/X86/Resolve.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Program.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <unicorn/unicorn.h>

#include <cmath>
#include <csetjmp>
#include <csignal>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <sys/mman.h>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::rv;

namespace {

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kScratchSize = 1 << 18;
constexpr uint64_t kReturnAddr = 0xdead0000;
constexpr uint16_t kCRet = 0x8082;  // c.jr ra
constexpr uint16_t kCAddiA6 = 0x0805; // c.addi a6, 1

struct State {
  uint64_t x[kNumXRegs]; // x1-x31
  uint64_t f[kNumFRegs];
  uint64_t frm;
  uint8_t v[kNumVRegs][16];
  uint64_t vl, vtype;
};
static_assert(offsetof(State, f) == StateLayout::f(0), "layout");
static_assert(offsetof(State, frm) == StateLayout::frm, "layout");
static_assert(offsetof(State, v) == StateLayout::v(0), "layout");
static_assert(offsetof(State, vl) == StateLayout::vl, "layout");
static_assert(offsetof(State, vtype) == StateLayout::vtype, "layout");

int ucX(unsigned n) { return UC_RISCV_REG_X0 + n; }
int ucF(unsigned i) { return UC_RISCV_REG_F0 + i; }

const char *const kXNames[] = {
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0",
    "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5",
    "s6", "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"};

jmp_buf *unresolvedExit = nullptr;
uint64_t unresolvedTarget = 0;

extern "C" void kraftwerkRvJumpIndirect(uint64_t target) {
  if (unresolvedExit) {
    unresolvedTarget = target;
    longjmp(*unresolvedExit, 1);
  }
  errs() << "lifted code reached an unresolved jump to 0x"
         << utohexstr(target) << "\n";
  std::abort();
}

extern "C" void kraftwerkRvCallOut() {
  if (unresolvedExit) {
    unresolvedTarget = 0;
    longjmp(*unresolvedExit, 2);
  }
  errs() << "lifted code called out of the function\n";
  std::abort();
}

extern "C" uint64_t kraftwerkRvCounter() { return 0; }

sigjmp_buf liftedFault;
volatile sig_atomic_t liftedFaultArmed = 0;

void onLiftedFault(int sig) {
  if (liftedFaultArmed) {
    liftedFaultArmed = 0;
    siglongjmp(liftedFault, sig);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}

class Harness;
Harness *activeHarness = nullptr;
void kraftwerkRvCallState(uint64_t target, uint8_t *buf);

/// The fake kernel, the same for both runs: a0 = a mix of the number and
/// the arguments; `read` (63) also stores that value at a1 when a1 points
/// into the scratch buffer.
uint64_t fakeScratchLo = 0, fakeScratchHi = 0;
uint64_t fakeSyscall(uint64_t nr, const uint64_t a[6]) {
  uint64_t r = nr * 0x9e3779b97f4a7c15ull;
  for (unsigned i = 0; i < 6; ++i)
    r = (r ^ a[i]) * 0x100000001b3ull + i;
  if (nr == 63 && a[1] >= fakeScratchLo && a[1] <= fakeScratchHi - 8)
    std::memcpy(reinterpret_cast<void *>(a[1]), &r, 8);
  return r;
}
extern "C" uint64_t kraftwerkRvSyscall(uint64_t nr, uint64_t a0, uint64_t a1,
                                      uint64_t a2, uint64_t a3, uint64_t a4,
                                      uint64_t a5) {
  uint64_t a[6] = {a0, a1, a2, a3, a4, a5};
  return fakeSyscall(nr, a);
}

struct Jitted {
  std::unique_ptr<mlir::ExecutionEngine> engine;
  void (*fn)(void *) = nullptr;
};

Expected<Jitted> liftAndJit(mlir::MLIRContext &ctx, const BinaryImage &image,
                            uint64_t addr, StringRef name,
                            const A64Options &o) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
  LiftOptions opts;
  opts.emitStateWrapper = true;
  std::string diag;
  mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic &d) {
    if (diag.empty())
      diag = d.str();
    return mlir::success();
  });
  x86::ResolveOptions ro;
#ifdef KRAFTWERK_HAVE_SIMBA
  if (o.mba) {
    ro.proveCondition = kraftwerk::mba::proveConstantCondition;
    ro.proveConditionUnder = kraftwerk::mba::proveConditionUnderCode;
  }
#endif
  if (auto c = common::parseConvention(o.abi.empty() ? o.promoteStack : o.abi))
    ro.stack.convention = *c;
  if (failed(o.resolve
                 ? x86::liftFunctionResolved(*module, image, addr, name, opts, ro)
                 : rv::liftFunction(*module, image, addr, name, opts)))
    return createStringError("lift failed: " + diag);
  mlir::PassManager pm(&ctx);
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<mlir::func::FuncOp>(x86::createFoldImageLoadsPass(image));
  if (!o.noVectorize) {
    pm.addPass(kraftwerk::createMachVectorize());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
  }
  if (!o.abi.empty()) {
    auto conv = common::parseConvention(o.abi);
    if (!conv || common::conventionArch(*conv) != common::archOfImage(image.arch()))
      return createStringError("--abi needs lp64d or lp64 for RV64 code, "
                               "ilp32d or ilp32 for RV32");
    x86::PromoteStackOptions po;
    po.convention = *conv;
    x86::addAbiPipeline(pm, po);
  } else if (!o.promoteStack.empty()) {
    auto conv = common::parseConvention(o.promoteStack);
    if (!conv || (*conv != common::Convention::None &&
                  common::conventionArch(*conv) !=
                      common::archOfImage(image.arch())))
      return createStringError("--promote-stack needs none or the image's "
                               "convention (lp64d/lp64, ilp32d/ilp32)");
    x86::PromoteStackOptions po;
    po.convention = *conv;
    x86::addPromoteStackPipeline(pm, po);
  }
  if (const char *dump = getenv("KRAFTWERK_DIFFTEST_DUMP")) {
    if (failed(pm.run(*module)))
      return createStringError("lowering failed: " + diag);
    std::error_code ec;
    llvm::raw_fd_ostream os(dump, ec);
    module->print(os);
    pm.clear();
  }
  kraftwerk::ConvertMachToLLVMOptions lowerOpts;
  lowerOpts.callBridge = true;
  pm.addPass(kraftwerk::createConvertMachToLLVM(lowerOpts));
  if (failed(pm.run(*module)))
    return createStringError("lowering failed: " + diag);
  auto engine = mlir::ExecutionEngine::create(*module);
  if (!engine)
    return engine.takeError();
  std::vector<std::string> callStubs;
  module->walk([&](mlir::LLVM::LLVMFuncOp f) {
    if (f.isExternal() && f.getName().starts_with("__kraftwerk_call") &&
        f.getName() != "__kraftwerk_call_state")
      callStubs.push_back(f.getName().str());
  });
  (*engine)->registerSymbols([&](orc::MangleAndInterner interner) {
    orc::SymbolMap map;
    auto add = [&](StringRef n, auto *fn) {
      map[interner(n)] = {orc::ExecutorAddr::fromPtr(fn),
                          JITSymbolFlags::Exported};
    };
    add("__kraftwerk_call_state", &kraftwerkRvCallState);
    add("__kraftwerk_syscall", &kraftwerkRvSyscall);
    add("__kraftwerk_jump_indirect", &kraftwerkRvJumpIndirect);
    add("__kraftwerk_rv.cycle", &kraftwerkRvCounter);
    add("__kraftwerk_rv.time", &kraftwerkRvCounter);
    add("__kraftwerk_rv.instret", &kraftwerkRvCounter);
    for (const std::string &n : callStubs)
      add(n, &kraftwerkRvCallOut);
    return map;
  });
  auto fnAddr = (*engine)->lookup((name + ".state").str());
  if (!fnAddr)
    return fnAddr.takeError();
  Jitted j;
  j.fn = reinterpret_cast<void (*)(void *)>(*fnAddr);
  j.engine = std::move(*engine);
  return j;
}

struct Region {
  uint64_t addr, size;
  std::vector<uint8_t> initial;
  bool emulatorOnly = false; // below mmap_min_addr: Unicorn's own memory
};

class Harness {
public:
  Harness(const BinaryImage &img, const A64Options &o,
          uint64_t stackSize = 1 << 20)
      : image(img), opts(o), rng(o.seed), kStackSize(stackSize),
        rv32(img.arch() == BinaryImage::Arch::RISCV32) {}
  ~Harness() {
    if (uc)
      uc_close(uc);
  }

  bool setup() {
    if (uc_open(UC_ARCH_RISCV, rv32 ? UC_MODE_RISCV32 : UC_MODE_RISCV64,
                &uc) != UC_ERR_OK)
      return fail("unicorn init failed");
    for (const auto &seg : image.segments()) {
      uint64_t lo = seg.addr & ~(kPage - 1);
      uint64_t hi = (seg.addr + seg.bytes.size() + kPage - 1) & ~(kPage - 1);
      if (!regions.empty() && lo < regions.back().addr + regions.back().size)
        lo = regions.back().addr + regions.back().size;
      if (lo < hi && lo < minHostAddr()) {
        uint64_t top = std::min(hi, minHostAddr());
        if (uc_mem_map(uc, lo, top - lo, UC_PROT_ALL) != UC_ERR_OK)
          return fail("cannot map 0x" + utohexstr(lo) + " in unicorn");
        regions.push_back({lo, top - lo, std::vector<uint8_t>(top - lo), true});
        lo = top;
      }
      if (lo < hi) {
        if (!mapBoth(lo, hi - lo))
          return false;
        regions.push_back({lo, hi - lo, std::vector<uint8_t>(hi - lo)});
      }
    }
    for (const auto &seg : image.segments())
      for (auto &r : regions)
        for (uint64_t i = 0; i < seg.bytes.size(); ++i) {
          uint64_t a = seg.addr + i;
          if (a >= r.addr && a < r.addr + r.size)
            r.initial[a - r.addr] = seg.bytes[i];
        }
    // Unicorn RISC-V fetches at the stop address before it stops: a page
    // of ebreak there.
    if (uc_mem_map(uc, kReturnAddr, kPage, UC_PROT_ALL) != UC_ERR_OK)
      return fail("cannot map the return page in unicorn");
    {
      std::vector<uint8_t> brk(kPage);
      for (size_t i = 0; i < kPage; i += 4) {
        uint32_t e = 0x00100073;
        std::memcpy(&brk[i], &e, 4);
      }
      uc_mem_write(uc, kReturnAddr, brk.data(), kPage);
    }
    stack = allocBoth(kStackSize);
    scratch = allocBoth(kScratchSize);
    fakeScratchLo = scratch;
    fakeScratchHi = scratch + kScratchSize;
    // ecall runs the fake kernel (the lifted code calls the same one);
    // Unicorn continues after the instruction.
    uc_hook intr;
    uc_hook_add(
        uc, &intr, UC_HOOK_INTR,
        (void *)+[](uc_engine *u, uint32_t intno, void *user) {
          auto *h = static_cast<Harness *>(user);
          // Environment calls from U/S/M mode (causes 8, 9, 11).
          if (intno != 8 && intno != 9 && intno != 11) {
            h->trapped = true;
            uc_emu_stop(u);
            return;
          }
          // (RV32 reads write 32 bits.)
          uint64_t a[6] = {}, nr = 0;
          for (unsigned i = 0; i < 6; ++i)
            uc_reg_read(u, ucX(10 + i), &a[i]);
          uc_reg_read(u, ucX(17), &nr);
          uint64_t r = fakeSyscall(nr, a);
          uc_reg_write(u, ucX(10), &r); // the pc is already past the ecall
        },
        this, 1, 0);
    return stack && scratch;
  }

  enum Outcome { Ok, Mismatch, Skipped, Incomplete };

  std::mt19937_64 &random() { return rng; }

  void randomizeForForms(State &in) {
    static const uint64_t edges[] = {
        0, 1, 2, ~0ull, ~0ull - 1, 0x7fffffffffffffffull,
        0x8000000000000000ull, 0x8000000000000001ull, 0x7fffffff,
        0x80000000, 0x80000001, 0xffffffff, 0xfffffffe, 0x100000000ull,
        0xffffffff7fffffffull, 0xffffffff80000000ull, 0xffffffff80000001ull};
    for (unsigned n = 1; n <= kNumXRegs; ++n) {
      uint64_t &x = in.x[n - 1];
      unsigned k = rng() % 24;
      if (k >= 18)
        x = edges[rng() % std::size(edges)];
      else if (k < 5)
        x = rng();
      else if (k < 10)
        x = rng() % 64;
      else
        x = scratch + kScratchSize / 2 + (rng() % 1024) - 512;
    }
    // FP edge values: signed zeros, infinities, NaNs (canonical, quiet with
    // a payload, signalling), ties, integer boundaries; NaN-boxed singles,
    // halves and doubles, and some unboxed values.
    static const double dEdges[] = {
        0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 1e300, -1e300, INFINITY,
        -INFINITY, NAN, 2147483647.0, 2147483648.0, -2147483648.0,
        -2147483649.0, 4294967295.0, 4294967296.0, 9223372036854775807.0,
        -9223372036854775808.0, 18446744073709551616.0, 1e-310, 3.0e9, -0.75,
        1e-40, 65504.0, 65520.0, 6e-8};
    for (auto &f : in.f) {
      unsigned k = rng() % 10;
      double d = dEdges[rng() % std::size(dEdges)];
      if (k < 3) {
        std::memcpy(&f, &d, 8);
      } else if (k < 6) {
        float s = float(d);
        uint32_t bits;
        std::memcpy(&bits, &s, 4);
        f = 0xffffffff00000000ull | bits;
      } else if (k == 6) {
        // NaNs with payloads: double sNaN/qNaN, boxed single sNaN.
        static const uint64_t nans[] = {0x7ff0000000000001ull,
                                        0xfff8000000001234ull,
                                        0xffffffff7f800001ull,
                                        0xffffffffffc01234ull};
        f = nans[rng() % std::size(nans)];
      } else if (k == 7) {
        _Float16 h = _Float16(float(d));
        uint16_t bits;
        std::memcpy(&bits, &h, 2);
        f = 0xffffffffffff0000ull | bits;
      } else if (k == 8) {
        f = rng(); // mostly not NaN-boxed as a single
      } else {
        float s = float((double(int64_t(rng() % 2000000)) - 1e6) / 1000.0);
        uint32_t bits;
        std::memcpy(&bits, &s, 4);
        f = 0xffffffff00000000ull | bits;
      }
    }
  }

  /// One trial from a random state.
  Outcome trial(uint64_t entry, void (*lifted)(void *),
                ArrayRef<std::string> argKinds, unsigned n, bool formsMode,
                bool keepLr = true, bool frmZero = false) {
    State in{};
    for (auto &x : in.x)
      x = rng();
    for (auto &f : in.f)
      f = rng();
    for (auto &v : in.v)
      for (auto &byte : v)
        byte = uint8_t(rng());
    in.vl = rng() % 17;
    in.vtype = 0xd0; // e32, m1, ta, ma (Unicorn has no vector unit: the
                     // vector state only passes through)
    // Functions start with frm = RNE (as Linux starts processes): FP
    // arithmetic with the dynamic mode is modelled as RNE.
    in.frm = formsMode ? rng() % 5 : 0;
    if (formsMode)
      randomizeForForms(in);
    if (frmZero)
      in.frm = 0;
    unsigned xi = 0, fi = 0;
    for (StringRef k : argKinds) {
      if (k == "d" || k == "s") {
        if (fi >= 8)
          continue;
        static const double fedges[] = {0.0, -0.0, 0.5, -2.5, INFINITY,
                                        2147483648.0, 1e20, -1e-40, NAN};
        double d = rng() % 5 ? (double(int64_t(rng() % 2000000)) - 1e6) /
                                   1000.0
                             : fedges[rng() % std::size(fedges)];
        uint64_t &f = in.f[10 + fi++];
        if (k == "d") {
          std::memcpy(&f, &d, 8);
        } else {
          float s = float(d);
          uint32_t bits;
          std::memcpy(&bits, &s, 4);
          f = 0xffffffff00000000ull | bits;
        }
        continue;
      }
      if (xi >= 8)
        continue;
      static const uint64_t edgeArgs[] = {
          0, 1, ~0ull, 0x7fffffffffffffffull, 0x8000000000000000ull,
          0x7fffffff, 0x80000000, 0xffffffff, 0x100000000ull, 2,
          0xffffffff80000000ull};
      uint64_t &x = in.x[10 + xi++ - 1];
      if (k == "small")
        x = rng() % 64;
      else if (k.starts_with("0x"))
        k.drop_front(2).getAsInteger(16, x);
      else if (k == "edge")
        x = rng() % 4 ? edgeArgs[rng() % std::size(edgeArgs)] : rng();
      else if (k == "ptr")
        x = scratch + kScratchSize / 2 + 8 * (rng() % 64);
    }
    uint64_t sp = (stack + kStackSize / 2) & ~uint64_t(15);
    in.x[xIdx(2)] = sp;
    // The lift takes gp as the image's global pointer (a constant at
    // entry); the program runs with that value too.
    if (auto gp = image.riscvGlobalPointer(); gp && !formsMode)
      in.x[xIdx(3)] = *gp;
    if (!formsMode || keepLr)
      in.x[xIdx(1)] = kReturnAddr;
    if (rv32)
      for (auto &x : in.x)
        x = uint32_t(x);
    std::vector<uint8_t> scratchInit(kScratchSize);
    for (auto &b : scratchInit)
      b = rng();

    // Reference run.
    resetMemory(scratchInit);
    for (unsigned r = 1; r <= kNumXRegs; ++r)
      uc_reg_write(uc, ucX(r), &in.x[r - 1]);
    for (unsigned i = 0; i < kNumFRegs; ++i)
      uc_reg_write(uc, ucF(i), &in.f[i]);
    enableFP();
    uint64_t zero = 0;
    uc_reg_write(uc, UC_RISCV_REG_FFLAGS, &zero);
    uc_reg_write(uc, UC_RISCV_REG_FRM, &in.frm);
    trapped = false;
    uc_err e = formsMode ? uc_emu_start(uc, entry, kReturnAddr, 0, 2)
                         : uc_emu_start(uc, entry, kReturnAddr, 0, 50'000'000);
    uint64_t pc = 0;
    uc_reg_read(uc, UC_RISCV_REG_PC, &pc);
    if (trapped || e == UC_ERR_EXCEPTION || e == UC_ERR_INSN_INVALID)
      return Skipped; // ebreak, illegal instructions
    if (e != UC_ERR_OK) {
      if (formsMode && (e == UC_ERR_READ_UNMAPPED ||
                        e == UC_ERR_WRITE_UNMAPPED ||
                        e == UC_ERR_FETCH_UNMAPPED ||
                        e == UC_ERR_READ_UNALIGNED ||
                        e == UC_ERR_WRITE_UNALIGNED ||
                        e == UC_ERR_FETCH_UNALIGNED))
        return Skipped;
      return mismatch(formatv("trial {0}: unicorn: {1} at {2:x}", n,
                              uc_strerror(e), pc)
                          .str());
    }
    if (!formsMode && pc != kReturnAddr)
      return mismatch(
          formatv("trial {0}: unicorn stopped at {1:x}", n, pc).str());
    State hw{};
    for (unsigned r = 1; r <= kNumXRegs; ++r)
      uc_reg_read(uc, ucX(r), &hw.x[r - 1]);
    for (unsigned i = 0; i < kNumFRegs; ++i)
      uc_reg_read(uc, ucF(i), &hw.f[i]);
    uc_reg_read(uc, UC_RISCV_REG_FRM, &hw.frm);
    std::memcpy(hw.v, in.v, sizeof hw.v);
    hw.vl = in.vl;
    hw.vtype = in.vtype;
    std::vector<uint8_t> hwStack(kStackSize), hwScratch(kScratchSize);
    uc_mem_read(uc, stack, hwStack.data(), kStackSize);
    uc_mem_read(uc, scratch, hwScratch.data(), kScratchSize);

    // Lifted run from the same memory.
    resetMemory(scratchInit);
    State out = in;
    jmp_buf exit;
    if (int why = setjmp(exit)) {
      unresolvedExit = nullptr;
      err = why == 2 ? formatv("trial {0}: the lift called out", n).str()
                     : formatv("trial {0}: reached an unresolved jump to {1:x}",
                               n, unresolvedTarget)
                           .str();
      return Incomplete;
    }
    unresolvedExit = &exit;
    bridgeError.clear();
    activeHarness = this;
    if (int sig = sigsetjmp(liftedFault, 1)) {
      unresolvedExit = nullptr;
      return mismatch(
          formatv("trial {0}: the lifted code faulted (signal {1}); the "
                  "reference did not",
                  n, sig)
              .str());
    }
    struct sigaction sa {}, oldSegv{}, oldBus{};
    sa.sa_handler = onLiftedFault;
    sigaction(SIGSEGV, &sa, &oldSegv);
    sigaction(SIGBUS, &sa, &oldBus);
    liftedFaultArmed = 1;
    lifted(&out);
    liftedFaultArmed = 0;
    sigaction(SIGSEGV, &oldSegv, nullptr);
    sigaction(SIGBUS, &oldBus, nullptr);
    unresolvedExit = nullptr;
    if (!bridgeError.empty())
      return mismatch(formatv("trial {0}: {1} (the reference run passed)", n,
                              bridgeError)
                          .str());

    // With --abi, only what LP64D defines at a return: a0/a1, s0-s11, sp,
    // gp/tp, fa0/fa1, fs0-fs11, frm. Written out here, independently of the
    // lifter's ConventionInfo.
    BitVector liveX(32, true), liveF(32, true);
    bool abi = !opts.abi.empty();
    if (abi) {
      liveX.reset();
      liveF.reset();
      for (unsigned r : {2u, 3u, 4u, 8u, 9u, 10u, 11u, 18u, 19u, 20u, 21u,
                         22u, 23u, 24u, 25u, 26u, 27u})
        liveX.set(r);
      if (opts.abi == "lp64d" || opts.abi == "ilp32d")
        for (unsigned r : {8u, 9u, 10u, 11u, 18u, 19u, 20u, 21u, 22u, 23u,
                           24u, 25u, 26u, 27u})
          liveF.set(r);
    }
    for (unsigned r = 1; r <= kNumXRegs; ++r)
      if (liveX[r] && out.x[r - 1] != hw.x[r - 1])
        return mismatch(formatv("trial {0}: {1} lifted={2:x} hw={3:x} "
                                "(input {4:x})",
                                n, kXNames[r], out.x[r - 1], hw.x[r - 1],
                                in.x[r - 1])
                            .str());
    // Unicorn's QEMU 5 writes single-precision results without the NaN
    // box (upper half zero); the lifted code boxes them.
    auto sameF = [](uint64_t lifted, uint64_t ref) {
      return lifted == ref || ((lifted >> 32) == 0xffffffffu &&
                               (ref >> 32) == 0 &&
                               uint32_t(lifted) == uint32_t(ref));
    };
    for (unsigned i = 0; i < kNumFRegs; ++i)
      if (liveF[i] && !sameF(out.f[i], hw.f[i]))
        return mismatch(formatv("trial {0}: f{1} lifted={2:x} hw={3:x} "
                                "(input {4:x})",
                                n, i, out.f[i], hw.f[i], in.f[i])
                            .str());
    if ((out.frm & 7) != (hw.frm & 7))
      return mismatch(formatv("trial {0}: frm lifted={1} hw={2}", n, out.frm,
                              hw.frm)
                          .str());
    // Vector state (not used by code Unicorn runs: unchanged). Under --abi
    // it is caller-saved and not compared.
    if (!abi) {
      for (unsigned i = 0; i < kNumVRegs; ++i)
        if (std::memcmp(out.v[i], hw.v[i], 16))
          return mismatch(formatv("trial {0}: v{1} changed", n, i).str());
      if (out.vl != hw.vl || out.vtype != hw.vtype)
        return mismatch(formatv("trial {0}: vl/vtype changed", n).str());
    }
    size_t liveFrom = 0;
    uint64_t hsp = hw.x[xIdx(2)];
    if ((abi || !opts.promoteStack.empty()) && hsp > stack &&
        hsp <= stack + kStackSize)
      liveFrom = hsp - stack;
    if (auto d = firstDiff(stack, hwStack, liveFrom))
      return mismatch(formatv("trial {0}: stack differs at {1:x}", n, *d).str());
    if (auto d = firstDiff(scratch, hwScratch))
      return mismatch(
          formatv("trial {0}: memory differs at {1:x}", n, *d).str());
    return Ok;
  }

  const std::string &error() const { return err; }

  /// The call bridge: runs `target` in Unicorn from the state in `buf`
  /// (16-byte slots in state order) until it returns to ra, and writes the
  /// state back.
  void bridge(uint64_t target, uint8_t *buf) {
    auto slot = [&](unsigned i) { return buf + 16 * i; };
    for (unsigned r = 1; r <= kNumXRegs; ++r)
      uc_reg_write(uc, ucX(r), slot(xIdx(r)));
    for (unsigned i = 0; i < kNumFRegs; ++i)
      uc_reg_write(uc, ucF(i), slot(kFIdx0 + i));
    enableFP();
    uc_reg_write(uc, UC_RISCV_REG_FRM, slot(kFrmIdx));
    // With a return address in the image (the lifted call links the real
    // one), the callee runs until it comes back there at the caller's stack
    // depth: recursive calls return to the same pc deeper down, and a
    // callee that saves ra stores the real value, as in the reference run.
    // Otherwise (under a convention the lifted call may pass ra as
    // undefined: it is not an argument) it returns to a mapped stop
    // address, and ra is put back afterwards, as a returning callee leaves
    // it.
    uint64_t ra = 0, sp = 0;
    std::memcpy(&ra, slot(xIdx(1)), 8);
    std::memcpy(&sp, slot(xIdx(2)), 8);
    const bool realRa = !(ra & 1) && image.isExecutable(ra);
    uint64_t stop = realRa ? ra : kReturnAddr;
    uc_hook atRet = 0;
    if (realRa) {
      stopSp = sp;
      uc_hook_add(
          uc, &atRet, UC_HOOK_CODE,
          (void *)+[](uc_engine *u, uint64_t, uint32_t, void *user) {
            auto *h = static_cast<Harness *>(user);
            uint64_t s = 0;
            uc_reg_read(u, ucX(2), &s);
            if (s == h->stopSp)
              uc_emu_stop(u);
          },
          this, ra, ra);
    } else {
      uc_reg_write(uc, ucX(1), &stop);
    }
    trapped = false;
    uc_err e = uc_emu_start(uc, target, kReturnAddr, 0, 50'000'000);
    if (atRet)
      uc_hook_del(uc, atRet);
    uint64_t pc = 0;
    uc_reg_read(uc, UC_RISCV_REG_PC, &pc);
    if (bridgeError.empty() && (e != UC_ERR_OK || pc != stop || trapped))
      bridgeError = formatv("call to {0:x}: {1}", target,
                            e != UC_ERR_OK ? std::string(uc_strerror(e))
                                           : "did not return")
                        .str();
    for (unsigned r = 1; r <= kNumXRegs; ++r) {
      std::memset(slot(xIdx(r)), 0, 8); // RV32 reads write 32 bits
      uc_reg_read(uc, ucX(r), slot(xIdx(r)));
    }
    if (!realRa)
      std::memcpy(slot(xIdx(1)), &ra, 8);
    for (unsigned i = 0; i < kNumFRegs; ++i)
      uc_reg_read(uc, ucF(i), slot(kFIdx0 + i));
    uc_reg_read(uc, UC_RISCV_REG_FRM, slot(kFrmIdx));
  }
  std::string bridgeError;
  bool trapped = false;
  uint64_t stopSp = 0; // the bridge's stack pointer at the return address

  /// Forms mode: the first region becomes a page of `c.jr ra` with the
  /// instruction at `at` and `c.addi a6, 1` after it.
  void setCode(uint64_t at, ArrayRef<uint8_t> insn) {
    Region &r = regions[0];
    for (size_t i = 0; i + 2 <= r.size; i += 2)
      std::memcpy(&r.initial[i], &kCRet, 2);
    std::memcpy(&r.initial[at - r.addr], insn.data(), insn.size());
    std::memcpy(&r.initial[at - r.addr + insn.size()], &kCAddiA6, 2);
  }

private:
  /// FP instructions and frm writes need mstatus.FS != 0 (Unicorn starts
  /// with it off).
  void enableFP() {
    uint64_t ms = 0;
    uc_reg_read(uc, UC_RISCV_REG_MSTATUS, &ms);
    ms |= 3ull << 13;
    uc_reg_write(uc, UC_RISCV_REG_MSTATUS, &ms);
  }

  bool fail(const std::string &m) {
    err = m;
    return false;
  }
  Outcome mismatch(const std::string &m) {
    err = m;
    return Mismatch;
  }

  static uint64_t minHostAddr() {
    static uint64_t v = [] {
      uint64_t m = 0x10000;
      if (FILE *f = fopen("/proc/sys/vm/mmap_min_addr", "r")) {
        unsigned long long x;
        if (fscanf(f, "%llu", &x) == 1)
          m = (x + kPage - 1) & ~(kPage - 1);
        fclose(f);
      }
      return m;
    }();
    return v;
  }

  bool mapBoth(uint64_t addr, uint64_t size) {
    void *p = mmap(reinterpret_cast<void *>(addr), size,
                   PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED || p != reinterpret_cast<void *>(addr))
      return fail("cannot map 0x" + utohexstr(addr) + " in this process");
    if (uc_mem_map_ptr(uc, addr, size, UC_PROT_ALL, p) != UC_ERR_OK)
      return fail("cannot map 0x" + utohexstr(addr) + " in unicorn");
    return true;
  }

  uint64_t allocBoth(uint64_t size) {
    // RV32 addresses wrap at 32 bits: the memory must lie below 4 GiB.
    void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | (rv32 ? MAP_32BIT : 0), -1, 0);
    if (p == MAP_FAILED) {
      fail("mmap failed");
      return 0;
    }
    uint64_t a = reinterpret_cast<uint64_t>(p);
    if (uc_mem_map_ptr(uc, a, size, UC_PROT_ALL, p) != UC_ERR_OK) {
      fail("cannot map scratch in unicorn");
      return 0;
    }
    return a;
  }

  void resetMemory(const std::vector<uint8_t> &scratchInit) {
    for (const Region &r : regions) {
      if (r.emulatorOnly)
        uc_mem_write(uc, r.addr, r.initial.data(), r.size);
      else
        std::memcpy(reinterpret_cast<void *>(r.addr), r.initial.data(),
                    r.size);
      uc_ctl_remove_cache(uc, r.addr, r.addr + r.size);
    }
    std::memset(reinterpret_cast<void *>(stack), 0, kStackSize);
    std::memcpy(reinterpret_cast<void *>(scratch), scratchInit.data(),
                kScratchSize);
  }

  std::optional<uint64_t> firstDiff(uint64_t host,
                                    const std::vector<uint8_t> &hw,
                                    size_t from = 0) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(host);
    for (size_t i = from; i < hw.size(); ++i)
      if (p[i] != hw[i])
        return host + i;
    return std::nullopt;
  }

  const BinaryImage &image;
  const A64Options &opts;
  std::mt19937_64 rng;
  const uint64_t kStackSize;
  const bool rv32;
  uc_engine *uc = nullptr;
  std::vector<Region> regions;
  uint64_t stack = 0, scratch = 0;
  std::string err;
};

void kraftwerkRvCallState(uint64_t target, uint8_t *buf) {
  activeHarness->bridge(target, buf);
}

} // namespace

int kraftwerk::runRvFunctions(mlir::MLIRContext &ctx, const BinaryImage &image,
                              ArrayRef<std::string> funcs,
                              const A64Options &o) {
  Harness harness(image, o);
  if (!harness.setup()) {
    errs() << harness.error() << "\n";
    return 2;
  }
  unsigned failures = 0;
  for (const std::string &spec : funcs) {
    auto [name, kindStr] = StringRef(spec).split(':');
    SmallVector<StringRef> kindRefs;
    if (!kindStr.empty())
      kindStr.split(kindRefs, ',');
    std::vector<std::string> kinds;
    for (StringRef k : kindRefs)
      kinds.push_back(k.str());
    std::optional<uint64_t> addr = image.symbolAddress(name);
    uint64_t hexAddr = 0;
    if (!addr && name.starts_with("0x") &&
        !name.drop_front(2).getAsInteger(16, hexAddr))
      addr = hexAddr;
    if (!addr) {
      outs() << "FAIL " << name << ": unknown symbol\n";
      ++failures;
      continue;
    }
    auto j = liftAndJit(ctx, image, *addr, name, o);
    if (!j) {
      outs() << "FAIL " << name << ": " << toString(j.takeError()) << "\n";
      ++failures;
      continue;
    }
    bool ok = true;
    unsigned compared = 0, incomplete = 0;
    std::string incompleteWhy;
    for (unsigned t = 0; t < o.trials && ok; ++t) {
      auto r = harness.trial(*addr, j->fn, kinds, t, /*formsMode=*/false);
      ok = r != Harness::Mismatch;
      compared += r == Harness::Ok;
      if (r == Harness::Incomplete && !incomplete++)
        incompleteWhy = harness.error();
    }
    if (ok) {
      outs() << "PASS " << name << " (" << o.trials << " trials";
      if (compared != o.trials)
        outs() << ", " << compared << " compared";
      if (incomplete)
        outs() << ", " << incomplete << " incomplete: " << incompleteWhy;
      outs() << ")\n";
    } else {
      outs() << "FAIL " << name << ": " << harness.error() << "\n";
      ++failures;
    }
  }
  return failures ? 1 : 0;
}

//===----------------------------------------------------------------------===//
// qemu-riscv64 as the reference for forms
//===----------------------------------------------------------------------===//
//
// Unicorn's QEMU 5 RISC-V predates NaN boxing, the 2019 fmin/fmax rules and
// the extensions after RV64GC. With --reference=qemu every sampled encoding
// runs in one generated static ELF under `qemu-riscv64 -cpu max`: for each
// trial, a shared routine loads the input state from a record (t6 points at
// it, t5 is the link), the instruction and `c.addi a6, 1` run, and a second
// routine stores the state and a 512-byte scratch window after it. Encodings
// that use t5/t6, transfer control or fault are not sampled in this mode.
//
// Vector instructions (VLEN = 128, agnostic elements set to ones: the
// lifter's choice) run after a `vsetivli zero, AVL, VTYPE` with a random
// legal vtype that is part of the lifted code. A SIGILL handler skips
// instructions QEMU finds reserved for the vtype and marks a6: the lifter
// has to refuse those as illegal, and lift the others.

namespace qemuforms {

constexpr uint64_t kBase = 0x10000000;    // code, then records
constexpr uint64_t kScratch = 0x30000000; // the scratch window (both runs)
constexpr unsigned kWin = 512;
// Record: input [scratch 512][frm 8][x1..x29 232][f0..f31 256] = 1008,
// output [x1..x29 232][f0..f31 256][frm 8][scratch 512] = 1008, output
// [vl 8][vtype 8], input [v0..v31 512], output [v0..v31 512].
constexpr unsigned kInFrm = 512, kInX = 520, kInF = kInX + 29 * 8;
constexpr unsigned kOut = 1008, kOutF = kOut + 29 * 8, kOutFrm = kOutF + 256,
                   kOutWin = kOutFrm + 8, kOutVl = kOutWin + kWin,
                   kOutVtype = kOutVl + 8, kInV = kOutVtype + 8,
                   kOutV = kInV + 512, kRec = kOutV + 512 + 16;
static_assert(kOutVtype <= 2047 && kInV <= 2047, "12-bit offsets");
/// a6 after an instruction QEMU raised SIGILL for (the handler's mark + the
/// c.addi after the instruction).
constexpr uint64_t kIllegalMark = 0x5eed1110;

struct Asm {
  bool rv32 = false; // lw/sw for x registers and the scratch copy
  std::vector<uint8_t> code;
  uint64_t pc() const { return kBase + code.size(); }
  void w32(uint32_t v) {
    for (unsigned k = 0; k < 4; ++k)
      code.push_back(uint8_t(v >> (8 * k)));
  }
  void w16(uint16_t v) {
    code.push_back(uint8_t(v));
    code.push_back(uint8_t(v >> 8));
  }
  void itype(unsigned op, unsigned f3, unsigned rd, unsigned rs1, int imm) {
    w32((uint32_t(imm & 0xfff) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) |
        op);
  }
  void stype(unsigned op, unsigned f3, unsigned rs2, unsigned rs1, int imm) {
    uint32_t i = uint32_t(imm) & 0xfff;
    w32(((i >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
        ((i & 31) << 7) | op);
  }
  /// An x register's load / store (ld/sd, lw/sw on RV32).
  void ld(unsigned rd, unsigned rs1, int off) {
    itype(0x03, rv32 ? 2 : 3, rd, rs1, off);
  }
  void sd(unsigned rs2, unsigned rs1, int off) {
    stype(0x23, rv32 ? 2 : 3, rs2, rs1, off);
  }
  void fld(unsigned rd, unsigned rs1, int off) { itype(0x07, 3, rd, rs1, off); }
  void fsd(unsigned rs2, unsigned rs1, int off) {
    stype(0x27, 3, rs2, rs1, off);
  }
  void addi(unsigned rd, unsigned rs1, int imm) { itype(0x13, 0, rd, rs1, imm); }
  void lui(unsigned rd, uint32_t imm20) {
    w32((imm20 << 12) | (rd << 7) | 0x37);
  }
  void li32(unsigned rd, uint32_t v) {
    uint32_t hi = (v + 0x800) >> 12;
    lui(rd, hi & 0xfffff);
    addi(rd, rd, int(int32_t(v << 20) >> 20));
  }
  void jalr(unsigned rd, unsigned rs1, int off) { itype(0x67, 0, rd, rs1, off); }
  void jal(unsigned rd, uint64_t target) {
    int64_t o = int64_t(target) - int64_t(pc());
    uint32_t i = uint32_t(o);
    w32((((i >> 20) & 1) << 31) | (((i >> 1) & 0x3ff) << 21) |
        (((i >> 11) & 1) << 20) | (((i >> 12) & 0xff) << 12) | (rd << 7) |
        0x6f);
  }
  /// A call anywhere within +-2 GiB, linking in rd (auipc rd; jalr rd).
  void call(unsigned rd, uint64_t target) {
    int64_t o = int64_t(target) - int64_t(pc());
    uint32_t hi = uint32_t((o + 0x800) >> 12) & 0xfffff;
    w32((hi << 12) | (rd << 7) | 0x17);
    jalr(rd, rd, int(int32_t(uint32_t(o) << 20) >> 20));
  }
  void bne(unsigned rs1, unsigned rs2, uint64_t target) {
    int64_t o = int64_t(target) - int64_t(pc());
    uint32_t i = uint32_t(o);
    w32((((i >> 12) & 1) << 31) | (((i >> 5) & 0x3f) << 25) | (rs2 << 20) |
        (rs1 << 15) | (1 << 12) | (((i >> 1) & 0xf) << 8) |
        (((i >> 11) & 1) << 7) | 0x63);
  }
  void csrrw(unsigned rd, unsigned csr, unsigned rs1) {
    itype(0x73, 1, rd, rs1, int(csr));
  }
  void csrrs(unsigned rd, unsigned csr, unsigned rs1) {
    itype(0x73, 2, rd, rs1, int(csr));
  }
  void ecall() { w32(0x73); }
  /// rd = rs1 + imm for any imm (two addi when it does not fit 12 bits).
  void addiL(unsigned rd, unsigned rs1, int imm) {
    if (imm >= -2048 && imm < 2048)
      return addi(rd, rs1, imm);
    addi(rd, rs1, 2000);
    addi(rd, rd, imm - 2000);
  }
  /// vl8re8.v / vs8r.v v`v`, (rs1).
  void vl8r(unsigned v, unsigned rs1) {
    w32(0xe2800007u | (rs1 << 15) | (v << 7));
  }
  void vs8r(unsigned v, unsigned rs1) {
    w32(0xe2800027u | (rs1 << 15) | (v << 7));
  }
  void vsetivli(unsigned rd, unsigned avl, unsigned vtype) {
    w32(0xc0007057u | ((vtype & 0x3ff) << 20) | ((avl & 31) << 15) |
        (rd << 7));
  }
  /// Copies kWin bytes from [src] to [dst] with x5 (dst), x6 (src), x7, x28.
  void copy64(unsigned src, int srcOff, bool toScratch) {
    if (toScratch) {
      lui(5, uint32_t(kScratch >> 12));
      addi(6, src, srcOff);
    } else {
      lui(6, uint32_t(kScratch >> 12));
      addi(5, src, srcOff);
    }
    const int step = rv32 ? 4 : 8;
    addi(7, 0, int(kWin) / step);
    uint64_t loop = pc();
    ld(28, 6, 0);
    sd(28, 5, 0);
    addi(6, 6, step);
    addi(5, 5, step);
    addi(7, 7, -1);
    bne(7, 0, loop);
  }
};

/// Writes a static RV64GC (RV32GC) ELF with one RWX segment at kBase and
/// the scratch window at kScratch.
std::vector<uint8_t> elf(const std::vector<uint8_t> &image, uint64_t entry,
                         bool rv32) {
  std::vector<uint8_t> f(0x1000, 0);
  auto put = [&](size_t off, uint64_t v, unsigned n) {
    for (unsigned k = 0; k < n; ++k)
      f[off + k] = uint8_t(v >> (8 * k));
  };
  if (rv32) {
    const uint8_t ident[] = {0x7f, 'E', 'L', 'F', 1, 1, 1, 0};
    std::memcpy(f.data(), ident, sizeof ident);
    put(16, 2, 2);   // ET_EXEC
    put(18, 243, 2); // EM_RISCV
    put(20, 1, 4);
    put(24, entry, 4);
    put(28, 52, 4); // phoff
    put(36, 0x5, 4); // RVC, double-float ABI
    put(40, 52, 2);
    put(42, 32, 2);
    put(44, 2, 2);
    auto phdr = [&](size_t at, uint64_t off, uint64_t va, uint64_t filesz,
                    uint64_t memsz) {
      put(at, 1, 4); // PT_LOAD
      put(at + 4, off, 4);
      put(at + 8, va, 4);
      put(at + 12, va, 4);
      put(at + 16, filesz, 4);
      put(at + 20, memsz, 4);
      put(at + 24, 7, 4); // RWX
      put(at + 28, 0x1000, 4);
    };
    phdr(52, 0x1000, kBase, image.size(), image.size());
    phdr(52 + 32, 0, kScratch, 0, 0x1000);
    f.insert(f.end(), image.begin(), image.end());
    return f;
  }
  const uint8_t ident[] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0};
  std::memcpy(f.data(), ident, sizeof ident);
  put(16, 2, 2);      // ET_EXEC
  put(18, 243, 2);    // EM_RISCV
  put(20, 1, 4);
  put(24, entry, 8);
  put(32, 64, 8);     // phoff
  put(48, 0x5, 4);    // RVC, double-float ABI
  put(52, 64, 2);
  put(54, 56, 2);
  put(56, 2, 2);      // two program headers
  auto phdr = [&](size_t at, uint64_t off, uint64_t va, uint64_t filesz,
                  uint64_t memsz) {
    put(at, 1, 4);    // PT_LOAD
    put(at + 4, 7, 4); // RWX
    put(at + 8, off, 8);
    put(at + 16, va, 8);
    put(at + 24, va, 8);
    put(at + 32, filesz, 8);
    put(at + 40, memsz, 8);
    put(at + 48, 0x1000, 8);
  };
  phdr(64, 0x1000, kBase, image.size(), image.size());
  phdr(64 + 56, 0, kScratch, 0, 0x1000);
  f.insert(f.end(), image.begin(), image.end());
  return f;
}

} // namespace qemuforms

/// Forms against qemu-riscv64 (qemu-riscv32). `samples`: opcode name ->
/// encodings.
static int runQemuForms(mlir::MLIRContext &ctx, const A64Options &o,
                        const std::map<std::string, std::vector<uint32_t>> &samples,
                        unsigned noSample, bool rv32) {
  using namespace qemuforms;
  const char *qemuName = rv32 ? "qemu-riscv32" : "qemu-riscv64";
  auto qemu = sys::findProgramByName(qemuName);
  if (!qemu) {
    errs() << qemuName << " not found\n";
    return 2;
  }
  const BinaryImage::Arch imgArch =
      rv32 ? BinaryImage::Arch::RISCV32 : BinaryImage::Arch::RISCV64;
  Decoder &dec = Decoder::get(rv32);
  std::mt19937_64 rng(o.seed);
  // Whether the lifter accepts `bytes` (with its vsetivli prefix).
  auto lifts = [&](const std::vector<uint8_t> &bytes) {
    constexpr uint64_t kAt0 = 0x40000000;
    std::vector<uint8_t> code(bytes);
    code.push_back(uint8_t(kCRet));
    code.push_back(uint8_t(kCRet >> 8));
    BinaryImage img = BinaryImage::fromBytes(kAt0, code, imgArch);
    mlir::OwningOpRef<mlir::ModuleOp> m =
        mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
    mlir::ScopedDiagnosticHandler quiet(&ctx, [](mlir::Diagnostic &) {
      return mlir::success();
    });
    return succeeded(kraftwerk::rv::liftFunction(*m, img, kAt0, "probe"));
  };
  struct Case {
    bool mem = false; // loads or stores: every x register points into the
                      // scratch window
    bool vec = false; // vector: v registers random, bytes has a vsetivli
    int smallX = -1;  // an x register with a small value (a stride)
    int idxReg = -1;  // index vector group: small elements of idxEew bits
    unsigned idxEew = 8;
    std::string name, text, enc;
    std::vector<uint8_t> bytes;
    std::vector<State> inputs;
    std::vector<std::array<uint8_t, kWin>> windows;
  };
  std::vector<Case> cases;
  static const uint64_t edges[] = {
      0, 1, 2, ~0ull, ~0ull - 1, 0x7fffffffffffffffull,
      0x8000000000000000ull, 0x8000000000000001ull, 0x7fffffff, 0x80000000,
      0x80000001, 0xffffffff, 0xfffffffe, 0x100000000ull,
      0xffffffff7fffffffull, 0xffffffff80000000ull, 0x8000ull, 0xffff,
      0x80ull, 0xffffffffffff8000ull};
  static const double dEdges[] = {
      0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 1e300, -1e300, INFINITY,
      -INFINITY, NAN, 2147483647.0, 2147483648.0, -2147483648.0,
      -2147483649.0, 4294967295.0, 4294967296.0, 9223372036854775807.0,
      -9223372036854775808.0, 18446744073709551616.0, 1e-310, 3.0e9, -0.75,
      1e-40, 65504.0, 65520.0, 6e-8, 0.1, 1.0 / 3};
  for (const auto &[name, words] : samples)
    for (uint32_t w : words) {
      Case c;
      c.name = name;
      uint8_t bytes[4];
      std::memcpy(bytes, &w, 4);
      unsigned size = Decoder::lengthOf(bytes[0]);
      c.bytes.assign(bytes, bytes + size);
      MCInst inst;
      unsigned got = 0;
      dec.decode(c.bytes, kBase, inst, got);
      c.text = dec.print(inst, kBase);
      const MCInstrDesc &d = dec.desc(inst.getOpcode());
      c.mem = d.mayLoad() || d.mayStore();
      c.enc = size == 2 ? formatv("{0:x-4}", w).str()
                        : formatv("{0:x-8}", w).str();
      c.vec = StringRef(name).starts_with("V");
      if (c.vec) {
        auto vregOf = [&](unsigned i) {
          return int(dec.reg(inst.getOperand(i).getReg()).idx);
        };
        static const Regex strided("^V[LS]S(SEG[2-8])?E[0-9]+_V$"),
            indexed("^V[LS][UO]X(SEG[2-8])?EI([0-9]+)_V$");
        SmallVector<StringRef, 2> mm;
        if (strided.match(name))
          c.smallX = int(dec.reg(inst.getOperand(2).getReg()).idx);
        if (indexed.match(name, &mm)) {
          c.idxReg = vregOf(2);
          mm[2].getAsInteger(10, c.idxEew);
        }
        if (name != "VSETVLI" && name != "VSETIVLI") {
          // A random vtype and AVL the lifter accepts the instruction
          // under (after 16 tries, whatever came last: both sides must
          // then find it reserved).
          std::vector<uint8_t> withPrefix;
          for (unsigned k = 0; k < 16; ++k) {
            unsigned vsew = rng() % 4, vlmul = rng() % 8;
            if (vlmul == 4)
              vlmul = 0;
            unsigned vt = (vsew << 3) | vlmul | unsigned(rng() % 4) << 6;
            auto ty = decodeVType(vt);
            if (!ty)
              continue;
            unsigned avl = rng() % std::min(32u, ty->vlmax() + 3);
            Asm p;
            p.vsetivli(0, avl, vt);
            withPrefix = p.code;
            withPrefix.insert(withPrefix.end(), c.bytes.begin(),
                              c.bytes.end());
            if (lifts(withPrefix))
              break;
          }
          if (withPrefix.empty())
            continue;
          MCInst pi;
          unsigned pn = 0;
          dec.decode(ArrayRef<uint8_t>(withPrefix.data(), 4), kBase, pi, pn);
          c.text = dec.print(pi, kBase) + "; " + c.text;
          c.bytes = withPrefix;
        }
      }
      bool fpArith = Regex("^F(ADD|SUB|MUL|DIV|SQRT|N?M(ADD|SUB))_|"
                           "^FCVT_[SDH]_|^VFW?(ADD|SUB|RSUB|MUL|DIV|RDIV|"
                           "SQRT|N?M(ACC|SAC|ADD|SUB))_|^VFW?RED[OU]SUM|"
                           "^VF[WN]?CVT_F_X|^VFNCVT_F_F")
                         .match(name);
      bool vecFP = c.vec && (StringRef(name).starts_with("VF") ||
                             StringRef(name).starts_with("VMF"));
      for (unsigned t = 0; t < o.trials; ++t) {
        State in{};
        for (unsigned n = 1; n <= kNumXRegs; ++n) {
          uint64_t &x = in.x[n - 1];
          unsigned k = rng() % 10;
          if (c.mem || k >= 6)
            x = kScratch + kWin / 2 - 64 + 8 * (rng() % 16);
          else if (k < 3)
            x = rng();
          else
            x = edges[rng() % std::size(edges)];
          if (rv32)
            x = uint32_t(x);
        }
        for (auto &f : in.f) {
          unsigned k = rng() % 10;
          double d = dEdges[rng() % std::size(dEdges)];
          if (k < 3) {
            std::memcpy(&f, &d, 8);
          } else if (k < 6) {
            float sv = float(d);
            uint32_t bits;
            std::memcpy(&bits, &sv, 4);
            f = 0xffffffff00000000ull | bits;
          } else if (k == 6) {
            static const uint64_t nans[] = {
                0x7ff0000000000001ull, 0xfff8000000001234ull,
                0xffffffff7f800001ull, 0xffffffffffc01234ull,
                0xffffffffffff7c01ull, 0xffffffffffff7e00ull};
            f = nans[rng() % std::size(nans)];
          } else if (k < 9) {
            _Float16 h = _Float16(float(d));
            uint16_t bits;
            std::memcpy(&bits, &h, 2);
            f = 0xffffffffffff0000ull | bits;
          } else {
            f = rng();
          }
        }
        in.frm = fpArith ? 0 : rng() % 5;
        for (auto &v : in.v)
          for (auto &byte : v)
            byte = uint8_t(rng());
        // FP vector opcodes: half of the 64-bit chunks hold edge values as
        // one double, two floats or four halves (zeros, infinities, NaNs,
        // subnormals, values that overflow when narrowed).
        if (vecFP)
          for (auto &v : in.v)
            for (unsigned c8 = 0; c8 < sizeof(v); c8 += 8) {
              if (rng() % 2)
                continue;
              uint64_t chunk = 0;
              unsigned k = rng() % 3;
              for (unsigned part = 0; part < (1u << k); ++part) {
                double d = dEdges[rng() % std::size(dEdges)];
                if (rng() % 4 == 0)
                  d *= 1.0 + double(rng() % 1000) / 1024.0;
                uint64_t bits;
                if (k == 0) {
                  std::memcpy(&bits, &d, 8);
                } else if (k == 1) {
                  float f32 = float(d);
                  uint32_t b32;
                  std::memcpy(&b32, &f32, 4);
                  bits = b32;
                } else {
                  _Float16 h = _Float16(float(d));
                  uint16_t b16;
                  std::memcpy(&b16, &h, 2);
                  bits = b16;
                }
                chunk |= bits << (part * (64 >> k));
              }
              std::memcpy(&v[c8], &chunk, 8);
            }
        in.vl = 0; // as the load routine's vsetivli leaves them
        in.vtype = 0;
        if (c.smallX > 0)
          in.x[c.smallX - 1] = uint64_t(int64_t(rng() % 17) - 6) &
                               (rv32 ? 0xffffffffull : ~0ull);
        if (c.idxReg >= 0)
          for (unsigned r = unsigned(c.idxReg);
               r < std::min(32u, unsigned(c.idxReg) + 8); ++r)
            for (unsigned b = 0; b < 16; ++b)
              in.v[r][b] = b % (c.idxEew / 8) ? 0 : uint8_t(rng() % 64);
        std::array<uint8_t, kWin> win;
        for (auto &b : win)
          b = uint8_t(rng());
        c.inputs.push_back(in);
        c.windows.push_back(win);
      }
      cases.push_back(std::move(c));
    }

  // The program.
  Asm a;
  a.rv32 = rv32;
  uint64_t entry = a.pc();
  a.jal(0, 0); // patched below: jump over the routines
  // SIGILL handler (a2 = ucontext): skip the 4-byte instruction, mark a6.
  // uc_mcontext.sc_regs is at 176 (RV64) / 160 (RV32): pc, then x1..x31.
  uint64_t handler = a.pc();
  {
    const int regs = rv32 ? 160 : 176, xw = rv32 ? 4 : 8;
    a.ld(5, 12, regs);
    a.addi(5, 5, 4);
    a.sd(5, 12, regs);
    a.li32(5, uint32_t(kIllegalMark - 1));
    a.sd(5, 12, regs + 16 * xw);
    a.jalr(0, 1, 0);
  }
  // struct sigaction {handler, flags = SA_SIGINFO | SA_NODEFER |
  // SA_ONSTACK, mask}; the alternate stack's stack_t {sp, flags, size}
  // (sp patched below): sp is a random input when the instruction runs.
  while (a.code.size() % 8)
    a.w16(0x0001); // c.nop
  const unsigned xw = rv32 ? 4 : 8;
  constexpr uint64_t kAltStack = 0x10000;
  uint64_t sigact = a.pc();
  {
    std::vector<uint8_t> sa(3 * xw + 8, 0);
    std::memcpy(sa.data(), &handler, xw);
    uint32_t flags = 4 | 0x40000000 | 0x08000000;
    std::memcpy(sa.data() + xw, &flags, 4);
    a.code.insert(a.code.end(), sa.begin(), sa.end());
  }
  uint64_t stackT = a.pc();
  a.code.resize(a.code.size() + 3 * xw, 0);
  std::memcpy(&a.code[stackT - kBase + 2 * xw], &kAltStack, xw);
  uint64_t loadState = a.pc();
  a.copy64(31, 0, /*toScratch=*/true);
  a.ld(5, 31, kInFrm); // fcsr = frm << 5: the flags start clear
  a.itype(0x13, 1, 5, 5, 5);
  a.csrrw(0, 3, 5);
  for (unsigned i = 0; i < 32; ++i)
    a.fld(i, 31, int(kInF + 8 * i));
  a.vsetivli(0, 0, 0); // vl = 0, vtype = e8, m1, tu, mu
  a.addiL(7, 31, int(kInV));
  for (unsigned v = 0; v < 32; v += 8) {
    a.vl8r(v, 7);
    a.addi(7, 7, 128);
  }
  for (unsigned n = 1; n <= 29; ++n)
    a.ld(n, 31, int(kInX + 8 * (n - 1)));
  a.jalr(0, 30, 0);
  uint64_t saveState = a.pc();
  for (unsigned n = 1; n <= 29; ++n)
    a.sd(n, 31, int(kOut + 8 * (n - 1)));
  for (unsigned i = 0; i < 32; ++i)
    a.fsd(i, 31, int(kOutF + 8 * i));
  a.csrrs(5, 2, 0);
  a.sd(5, 31, kOutFrm);
  a.csrrs(5, 0xC20, 0);
  a.sd(5, 31, kOutVl);
  a.csrrs(5, 0xC21, 0);
  a.sd(5, 31, kOutVtype);
  a.addiL(7, 31, int(kOutV));
  for (unsigned v = 0; v < 32; v += 8) {
    a.vs8r(v, 7);
    a.addi(7, 7, 128);
  }
  a.copy64(31, kOutWin, /*toScratch=*/false);
  a.addiL(31, 31, int(kRec));
  a.jalr(0, 30, 0);
  uint64_t body = a.pc();
  {
    int64_t off = int64_t(body - entry);
    uint32_t i = uint32_t(off);
    uint32_t insn = (((i >> 20) & 1) << 31) | (((i >> 1) & 0x3ff) << 21) |
                    (((i >> 11) & 1) << 20) | (((i >> 12) & 0xff) << 12) |
                    0x6f;
    std::memcpy(&a.code[entry - kBase], &insn, 4);
  }
  // sigaltstack(&stackT, 0); rt_sigaction(SIGILL, &sigact, 0, 8)
  a.li32(10, uint32_t(stackT));
  a.addi(11, 0, 0);
  a.addi(17, 0, 132);
  a.ecall();
  a.addi(10, 0, 4);
  a.li32(11, uint32_t(sigact));
  a.addi(12, 0, 0);
  a.addi(13, 0, 8);
  a.addi(17, 0, 134);
  a.ecall();
  uint64_t dataAt = 0; // patched below (li32 t6)
  size_t liPos = a.code.size();
  a.li32(31, 0);
  size_t total = 0;
  for (const Case &c : cases)
    total += c.inputs.size();
  for (const Case &c : cases)
    for (size_t t = 0; t < c.inputs.size(); ++t) {
      a.call(30, loadState);
      a.code.insert(a.code.end(), c.bytes.begin(), c.bytes.end());
      a.w16(kCAddiA6);
      a.call(30, saveState);
    }
  // write(1, data, size); exit(0)
  size_t li2 = a.code.size();
  a.li32(11, 0);
  a.li32(12, uint32_t(total * kRec));
  a.addi(10, 0, 1);
  a.addi(17, 0, 64);
  a.ecall();
  a.addi(10, 0, 0);
  a.addi(17, 0, 93);
  a.ecall();
  while (a.code.size() % 16)
    a.code.push_back(0);
  dataAt = a.pc();
  if (dataAt + total * kRec >= kScratch) {
    errs() << "too many forms for one qemu run\n";
    return 2;
  }
  {
    Asm p1, p2;
    p1.li32(31, uint32_t(dataAt));
    std::memcpy(&a.code[liPos], p1.code.data(), 8);
    p2.li32(11, uint32_t(dataAt));
    std::memcpy(&a.code[li2], p2.code.data(), 8);
  }
  uint64_t altAt = dataAt + total * kRec;
  if (altAt + kAltStack >= kScratch) {
    errs() << "too many forms for one qemu run\n";
    return 2;
  }
  std::memcpy(&a.code[stackT - kBase], &altAt, xw);
  std::vector<uint8_t> image = a.code;
  image.resize(image.size() + total * kRec + kAltStack, 0);
  {
    uint8_t *rec = image.data() + (dataAt - kBase);
    for (const Case &c : cases)
      for (size_t t = 0; t < c.inputs.size(); ++t, rec += kRec) {
        const State &in = c.inputs[t];
        std::memcpy(rec, c.windows[t].data(), kWin);
        std::memcpy(rec + kInFrm, &in.frm, 8);
        std::memcpy(rec + kInX, in.x, 29 * 8);
        std::memcpy(rec + kInF, in.f, 256);
        std::memcpy(rec + kInV, in.v, 512);
      }
  }
  std::vector<uint8_t> file = elf(image, entry, rv32);
  SmallString<128> elfPath, outPath;
  int fd;
  if (sys::fs::createTemporaryFile("kraftwerk-rvforms", "elf", fd, elfPath) ||
      sys::fs::createTemporaryFile("kraftwerk-rvforms", "out", outPath)) {
    errs() << "cannot create temporary files\n";
    return 2;
  }
  {
    raw_fd_ostream os(fd, /*shouldClose=*/true);
    os.write(reinterpret_cast<const char *>(file.data()), file.size());
  }
  sys::fs::setPermissions(elfPath, sys::fs::all_exe | sys::fs::owner_all);
  std::string errMsg;
  std::optional<StringRef> redirects[] = {std::nullopt, StringRef(outPath),
                                          std::nullopt};
  int rc = sys::ExecuteAndWait(
      *qemu,
      {*qemu, "-cpu", "max,vlen=128,rvv_ta_all_1s=true,rvv_ma_all_1s=true",
       elfPath},
      {}, redirects, 600, 0, &errMsg);
  auto outBuf = MemoryBuffer::getFile(outPath);
  if (!getenv("KRAFTWERK_RV_KEEP")) {
    sys::fs::remove(elfPath);
    sys::fs::remove(outPath);
  } else {
    errs() << "kept " << elfPath << " and " << outPath << "\n";
  }
  if (rc != 0 || !outBuf || (*outBuf)->getBufferSize() != total * kRec) {
    errs() << qemuName << " run failed (exit " << rc << ") " << errMsg << "\n";
    return 2;
  }
  const uint8_t *ref =
      reinterpret_cast<const uint8_t *>((*outBuf)->getBufferStart());

  // The scratch window at the same address in this process.
  void *winMem = mmap(reinterpret_cast<void *>(kScratch), 0x1000,
                      PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
  if (winMem != reinterpret_cast<void *>(kScratch)) {
    errs() << "cannot map the scratch window\n";
    return 2;
  }
  constexpr uint64_t kCode = 0x40000000, kCodeSize = 1 << 16;
  constexpr uint64_t kAt = kCode + kCodeSize / 2;
  unsigned failed = 0, forms = 0, skipped = 0, illegal = 0;
  size_t recIdx = 0;
  std::set<std::string> opcodes;
  for (const Case &c : cases) {
    ++forms;
    opcodes.insert(c.name);
    std::vector<uint8_t> code(kCodeSize);
    for (size_t i = 0; i < kCodeSize; i += 2)
      std::memcpy(&code[i], &kCRet, 2);
    std::memcpy(&code[kAt - kCode], c.bytes.data(), c.bytes.size());
    std::memcpy(&code[kAt - kCode + c.bytes.size()], &kCAddiA6, 2);
    BinaryImage img = BinaryImage::fromBytes(kCode, code, imgArch);
    auto j = liftAndJit(ctx, img, kAt, "form", o);
    // QEMU found the instruction reserved (the trials agree: the vtype is
    // fixed per case).
    uint64_t a6hw;
    std::memcpy(&a6hw, ref + recIdx * kRec + kOut + 8 * 15, 8);
    bool hwIllegal = c.vec && a6hw == (rv32 ? uint32_t(kIllegalMark)
                                            : kIllegalMark);
    if (!j) {
      std::string why = toString(j.takeError());
      recIdx += c.inputs.size();
      if (hwIllegal && StringRef(why).contains("illegal instruction")) {
        ++illegal;
        continue;
      }
      if (StringRef(why).contains("not modelled")) {
        ++skipped; // e.g. directed rounding in arithmetic
        if (getenv("KRAFTWERK_SHOW_SKIPS"))
          errs() << "SKIP " << c.name << ": " << why << "\n";
        continue;
      }
      outs() << "FAIL " << c.name << " [" << c.text << "] " << c.enc << ": "
             << why << "\n";
      ++failed;
      continue;
    }
    if (hwIllegal) {
      outs() << "FAIL " << c.name << " [" << c.text << "] " << c.enc
             << ": reserved in QEMU, lifted\n";
      ++failed;
      recIdx += c.inputs.size();
      continue;
    }
    for (size_t t = 0; t < c.inputs.size(); ++t, ++recIdx) {
      const uint8_t *r = ref + recIdx * kRec + kOut;
      State out = c.inputs[t];
      std::memcpy(winMem, c.windows[t].data(), kWin);
      j->fn(&out);
      std::string why;
      for (unsigned n = 1; n <= 29 && why.empty(); ++n) {
        uint64_t hw;
        std::memcpy(&hw, r + 8 * (n - 1), 8);
        if (hw != out.x[n - 1])
          why = formatv("{0} lifted={1:x} hw={2:x} (input {3:x})", kXNames[n],
                        out.x[n - 1], hw, c.inputs[t].x[n - 1]);
      }
      for (unsigned i = 0; i < 32 && why.empty(); ++i) {
        uint64_t hw;
        std::memcpy(&hw, r + (kOutF - kOut) + 8 * i, 8);
        if (hw != out.f[i])
          why = formatv("f{0} lifted={1:x} hw={2:x} (input {3:x})", i,
                        out.f[i], hw, c.inputs[t].f[i]);
      }
      uint64_t hwFrm;
      std::memcpy(&hwFrm, r + (kOutFrm - kOut), 8);
      if (why.empty() && (hwFrm & 7) != (out.frm & 7))
        why = formatv("frm lifted={0} hw={1}", out.frm, hwFrm);
      if (why.empty() && std::memcmp(winMem, r + (kOutWin - kOut), kWin))
        why = "memory differs";
      for (unsigned i = 0; i < 32 && why.empty(); ++i)
        if (std::memcmp(out.v[i], r + (kOutV - kOut) + 16 * i, 16)) {
          uint64_t l[2], h[2];
          std::memcpy(l, out.v[i], 16);
          std::memcpy(h, r + (kOutV - kOut) + 16 * i, 16);
          why = formatv("v{0} lifted={1:x-16}{2:x-16} hw={3:x-16}{4:x-16}", i,
                        l[1], l[0], h[1], h[0]);
        }
      uint64_t hwVl, hwVtype;
      std::memcpy(&hwVl, r + (kOutVl - kOut), 8);
      std::memcpy(&hwVtype, r + (kOutVtype - kOut), 8);
      if (rv32) {
        hwVl = uint32_t(hwVl);
        hwVtype = uint32_t(hwVtype);
      }
      if (why.empty() && (hwVl != out.vl || hwVtype != out.vtype))
        why = formatv("vl/vtype lifted={0}/{1:x} hw={2}/{3:x}", out.vl,
                      out.vtype, hwVl, hwVtype);
      if (!why.empty()) {
        outs() << "FAIL " << c.name << " [" << c.text << "] " << c.enc
               << ": trial " << t << ": " << why << "\n";
        ++failed;
        recIdx += c.inputs.size() - t;
        break;
      }
    }
    if (o.verbose)
      outs() << "ok   " << c.name << " [" << c.text << "]\n";
  }
  munmap(winMem, 0x1000);
  outs() << forms << " encodings of " << opcodes.size()
         << " opcodes against " << qemuName << ", " << failed << " failed, "
         << skipped << " not modelled, " << illegal
         << " reserved for their vtype (both); " << noSample
         << " opcodes with a semantic got no sample\n";
  return failed ? 1 : 0;
}

int kraftwerk::runRvForms(mlir::MLIRContext &ctx, const A64Options &o,
                          bool rv32) {
  const BinaryImage::Arch imgArch =
      rv32 ? BinaryImage::Arch::RISCV32 : BinaryImage::Arch::RISCV64;
  Decoder &dec = Decoder::get(rv32);
  std::set<unsigned> supported;
  for (const char *const *n = kSupportedOpcodes; *n; ++n)
    if (auto opc = dec.opcodeNamed(*n))
      supported.insert(*opc);
  std::optional<Regex> re;
  if (!o.filter.empty())
    re.emplace("^(" + o.filter + ")$");
  // Opcodes left out against Unicorn: its QEMU 5 RISC-V predates them
  // (Zb*, Zicond, Zfa, Zfh, Zacas, Zabha, Zcb) or they are not
  // deterministic (counters). KRAFTWERK_RV_ALL=1 tries them anyway.
  static const char *const kNotInUnicorn =
      "^(SH[123]ADD.*|ADD_UW|SLLI_UW|ANDN|ORN|XNOR|CLZW?|CTZW?|CPOPW?|"
      "MAXU?|MINU?|SEXT_[BH]|ZEXT_H_RV(64|32)|ROLW?|RORI?W?|ORC_B|REV8_RV(64|32)|"
      "B(CLR|SET|INV|EXT)I?|CLMULH?R?|CZERO_.*|F(LI|MINM|MAXM|ROUND|ROUNDNX|"
      "LTQ|LEQ)_.*|FCVTMOD_W_D|.*_H|FCVT_H_.*|FCVT_.*_H|FLH|FSH|FMV_H_X|"
      "FMV_X_H|AMOCAS_.*|AMO[A-Z]*_[BH](_.*)?|C_(LBU|LHU?|SB|SH|ZEXT_[BHW]|"
      "SEXT_[BH]|NOT|MUL)|"
      // Single precision: QEMU 5 does not NaN-box; fmin/fmax.d follow the
      // 2008 sNaN rules there.
      ".*_S|FCVT_S_.*|FMV_X_W|FMV_W_X|FLW|FSW|FMIN_D|FMAX_D|"
      // QEMU 5 has no V (RVV 1.0).
      "V[A-Z0-9_]*)$";
  const bool qemu = o.reference == "qemu";
  std::optional<Regex> notInUnicorn;
  if (!getenv("KRAFTWERK_RV_ALL") && !qemu)
    notInUnicorn.emplace(kNotInUnicorn);

  constexpr uint64_t kCode = 0x40000000, kCodeSize = 1 << 21;
  constexpr uint64_t kAt = kCode + kCodeSize / 2;
  std::mt19937_64 rng(o.seed);
  std::map<std::string, std::vector<uint32_t>> samples;
  std::vector<uint32_t> pool;
  unsigned leftOut = 0;
  std::set<std::string> leftOutNames;
  auto consider = [&](uint32_t w) {
    uint8_t bytes[4];
    std::memcpy(bytes, &w, 4);
    unsigned size = Decoder::lengthOf(bytes[0]);
    if (size == 2)
      w &= 0xffff;
    MCInst inst;
    unsigned got = 0;
    if (!dec.decode(ArrayRef<uint8_t>(bytes, size), kAt, inst, got) ||
        !supported.count(inst.getOpcode()))
      return;
    if (pool.size() < 1'000'000)
      pool.push_back(w);
    std::string name = dec.opcodeName(inst.getOpcode()).str();
    if (re && !re->match(name))
      return;
    if (notInUnicorn && notInUnicorn->match(name)) {
      leftOutNames.insert(name);
      return;
    }
    // Calls and indirect jumps leave the page; returns through other
    // registers than ra continue at random addresses. sc without a
    // reservation fails on the hardware (tested in function mode).
    auto xreg = [&](unsigned i) -> int {
      if (i >= inst.getNumOperands() || !inst.getOperand(i).isReg())
        return -1;
      RegRef r = dec.reg(inst.getOperand(i).getReg());
      return r.kind == RegRef::ZR ? 0 : r.kind == RegRef::X ? int(r.idx) : -1;
    };
    if (name == "JALR" || name == "C_JALR" || name == "C_JAL" ||
        (qemu && name == "ECALL"))
      return;
    if (qemu && name == "AUIPC") // the program runs at another pc
      return;
    if (qemu) {
      // One program runs every form: no control transfer, no use of t5/t6
      // (the driver's link and record pointer), no faults (memory offsets
      // stay in the scratch window, rounding modes are valid).
      const MCInstrDesc &d = dec.desc(inst.getOpcode());
      if (d.isBranch() || d.isCall() || d.isReturn() || d.isTerminator() ||
          name == "JAL" || name == "C_J" || name == "C_JR" ||
          StringRef(name).contains("EBREAK") || StringRef(name).contains("UNIMP"))
        return;
      bool memOp = d.mayLoad() || d.mayStore();
      for (unsigned i = 0; i < inst.getNumOperands(); ++i) {
        const MCOperand &op = inst.getOperand(i);
        if (op.isReg()) {
          RegRef r = dec.reg(op.getReg());
          if (r.kind == RegRef::X && r.idx >= 30)
            return;
          // An x0 base addresses page zero.
          if (memOp && r.kind == RegRef::ZR)
            return;
        }
      }
      // A strided access whose base is its stride (that one is small).
      if (Regex("^V[LS]S(SEG[2-8])?E[0-9]+_V$").match(name) &&
          inst.getOperand(1).getReg() == inst.getOperand(2).getReg())
        return;
      if ((d.mayLoad() || d.mayStore()) && inst.getNumOperands() == 3 &&
          inst.getOperand(2).isImm() &&
          std::abs(inst.getOperand(2).getImm()) > 128)
        return;
      if (StringRef(name).starts_with("F") && inst.getNumOperands() &&
          inst.getOperand(inst.getNumOperands() - 1).isImm()) {
        int64_t rmv = inst.getOperand(inst.getNumOperands() - 1).getImm();
        if (rmv == 5 || rmv == 6)
          return;
      }
    }
    if (name == "C_JR" && xreg(0) != 1)
      return;
    if (name == "JAL" && xreg(0) == 1)
      return;
    if (StringRef(name).starts_with("SC_"))
      return;
    // Counters (cycle/time/instret) are environment queries; other CSRs
    // than fflags/frm/fcsr are not modelled.
    if (StringRef(name).starts_with("CSRR")) {
      int64_t csr = inst.getOperand(1).getImm();
      if (csr < 1 || csr > 3)
        return;
    }
    if (auto t = dec.branchTarget(inst, kAt, size))
      if (*t < kCode || *t >= kCode + kCodeSize)
        return;
    auto &v = samples[name];
    if (v.size() < o.variants && !llvm::is_contained(v, w))
      v.push_back(w);
  };
  // Fixed encodings random words rarely reach: fences, ret, csr accesses
  // of fflags/frm/fcsr, c.nop.
  for (uint32_t w : {0x00000073u, 0x0ff0000fu, 0x0000100fu, 0x8330000fu, 0x00008067u,
                     0x00102573u, 0x00202573u, 0x00302573u, 0x00259573u,
                     0x00351573u, 0x0020f573u, 0x00215573u, 0x00001u,
                     0x00008082u}) {
    consider(w);
    for (unsigned k = 0; k < 64; ++k) // with other rd/rs1
      consider((w & ~0xf8f80u) | (uint32_t(rng()) & 0xf8f80u));
  }
  // Unary forms (a fixed rs2 field) and lr: random words never reach them.
  // rd/rs1 random; for FP ones also the rm field; for lr/amo the aq/rl bits.
  static const std::pair<uint32_t, uint32_t> kUnary[] = {
      {0x60001013, 0xf8f80}, {0x60101013, 0xf8f80}, {0x60201013, 0xf8f80},
      {0x6000101b, 0xf8f80}, {0x6010101b, 0xf8f80}, {0x6020101b, 0xf8f80},
      {0x60401013, 0xf8f80}, {0x60501013, 0xf8f80}, {0x0800403b, 0xf8f80},
      {0x28705013, 0xf8f80}, {0x6b805013, 0xf8f80}, {0xe2001053, 0xf8f80},
      {0xe0001053, 0xf8f80}, {0xe4001053, 0xf8f80},
      {0xc2000053, 0xfff80}, {0xc2100053, 0xfff80}, {0xc2200053, 0xfff80},
      {0xc2300053, 0xfff80}, {0xc0000053, 0xfff80}, {0xc0200053, 0xfff80},
      {0xc4000053, 0xfff80}, {0xc4200053, 0xfff80}, {0x44100053, 0xfff80},
      {0x44000053, 0xfff80}, {0x42200053, 0xfff80}, {0x40200053, 0xfff80},
      {0xc2801053, 0xf8f80}, {0xe0000053, 0xf8f80}, {0xf0000053, 0xf8f80},
      {0xe4000053, 0xf8f80}, {0xf4000053, 0xf8f80}, {0xe2000053, 0xf8f80},
      {0xf2000053, 0xf8f80}, {0xf0100053, 0xf8f80}, {0xf2100053, 0xf8f80},
      {0xf4100053, 0xf8f80}, {0x40400053, 0xfff80}, {0x40500053, 0xfff80},
      {0x42400053, 0xfff80}, {0x42500053, 0xfff80}, {0x44400053, 0xfff80},
      {0x44500053, 0xfff80}, {0x5800f053, 0xfff80}, {0x5a000053, 0xfff80},
      {0x5c000053, 0xfff80}, {0x1000202f, 0x60f8f80},
      {0x1000302f, 0x60f8f80}};
  for (auto [w, mask] : kUnary)
    for (unsigned k = 0; k < 96; ++k)
      consider((w & ~mask) | (uint32_t(rng()) & mask));
  // Vector forms with fixed fields (whole-register moves, loads and
  // stores, scalar moves, vid, extensions, mask counts): registers (and
  // vm, the extension kind) random.
  static const std::pair<uint32_t, uint32_t> kVecFixed[] = {
      {0x02b50427, 0xf8f80},   {0x03050407, 0x20f8f80}, {0x22850407, 0xf8f80},
      {0x62850407, 0xf8f80},   {0xe2850407, 0xf8f80},   {0x22855407, 0xf8f80},
      {0x62855407, 0xf8f80},   {0xe2855407, 0xf8f80},   {0x62856407, 0xf8f80},
      {0xe2856407, 0xf8f80},   {0x62857407, 0xf8f80},   {0xe2857407, 0xf8f80},
      {0x62850427, 0xf8f80},   {0xe2850427, 0xf8f80},   {0x9e903457, 0x1f00f80},
      {0x9ea0b457, 0x1f00f80}, {0x9ec1b457, 0x1f00f80}, {0x9f03b457, 0x1f00f80},
      {0x5e048457, 0xf8f80},   {0x5e02b457, 0xf8f80},   {0x42802557, 0x1f00f80},
      {0x42056457, 0xf8f80},   {0x5208a457, 0x2000f80}, {0x4a912457, 0x3f38f80},
      {0x42801557, 0x1f00f80}, {0x42882557, 0x3f00f80}, {0x4288a557, 0x3f00f80},
      {0x02b50407, 0xf8f80},   {0x42055457, 0xf8f80},   {0x5e055457, 0xf8f80},
      {0x5e054457, 0xf8f80}};
  for (auto [w, mask] : kVecFixed)
    for (unsigned k = 0; k < 96; ++k)
      consider((w & ~mask) | (uint32_t(rng()) & mask));
  for (unsigned i = 0; i < o.samples / 2; ++i)
    consider(uint32_t(rng()));
  for (unsigned i = 0; i < o.samples / 2 && !pool.empty(); ++i) {
    uint32_t w = pool[rng() % pool.size()];
    bool c = (w & 3) != 3;
    unsigned flips = 1 + rng() % 3;
    for (unsigned k = 0; k < flips; ++k)
      w ^= 1u << (2 + rng() % (c ? 14 : 30));
    consider(w);
  }

  if (qemu) {
    unsigned noSample = 0;
    for (const char *const *n = kSupportedOpcodes; *n; ++n)
      if ((!re || re->match(*n)) && !samples.count(*n)) {
        ++noSample;
        if (o.verbose)
          outs() << "no sample: " << *n << "\n";
      }
    return runQemuForms(ctx, o, samples, noSample, rv32);
  }

  BinaryImage::Segment seg;
  seg.addr = kCode;
  seg.bytes.assign(kCodeSize, 0);
  for (size_t i = 0; i < kCodeSize; i += 2)
    std::memcpy(&seg.bytes[i], &kCRet, 2);
  BinaryImage image = BinaryImage::fromBytes(kCode, seg.bytes, imgArch);
  Harness harness(image, o, /*stackSize=*/1 << 16);
  if (!harness.setup()) {
    errs() << harness.error() << "\n";
    return 2;
  }
  unsigned forms = 0, failed = 0, skippedForms = 0;
  for (auto &[name, words] : samples) {
    for (uint32_t w : words) {
      ++forms;
      uint8_t bytes[4];
      std::memcpy(bytes, &w, 4);
      unsigned size = Decoder::lengthOf(bytes[0]);
      std::vector<uint8_t> code(seg.bytes);
      std::memcpy(&code[kAt - kCode], bytes, size);
      std::memcpy(&code[kAt - kCode + size], &kCAddiA6, 2);
      BinaryImage formImage = BinaryImage::fromBytes(kCode, code, imgArch);
      MCInst inst;
      unsigned got = 0;
      dec.decode(ArrayRef<uint8_t>(bytes, size), kAt, inst, got);
      std::string text = dec.print(inst, kAt);
      std::string enc = size == 2 ? formatv("{0:x-4}", w).str()
                                  : formatv("{0:x-8}", w).str();
      auto j = liftAndJit(ctx, formImage, kAt, "form", o);
      if (!j) {
        std::string why = toString(j.takeError());
        if (StringRef(why).contains("not modelled")) {
          ++skippedForms;
          continue;
        }
        outs() << "FAIL " << name << " [" << text << "] " << enc << ": "
               << why << "\n";
        ++failed;
        continue;
      }
      harness.setCode(kAt, ArrayRef<uint8_t>(bytes, size));
      unsigned compared = 0;
      bool ok = true;
      bool keepLr = name == "C_JR" || name == "JAL" || name == "C_J" ||
                    StringRef(name).starts_with("B") ||
                    StringRef(name).starts_with("C_B");
      bool frmZero = Regex("^F(ADD|SUB|MUL|DIV|SQRT|N?M(ADD|SUB))_|"
                           "^FCVT_[SDH]_|^VFW?(ADD|SUB|RSUB|MUL|DIV|RDIV|"
                           "SQRT|N?M(ACC|SAC|ADD|SUB))_|^VFW?RED[OU]SUM|"
                           "^VF[WN]?CVT_F_X|^VFNCVT_F_F")
                         .match(name);
      for (unsigned t = 0; t < o.trials && ok; ++t) {
        auto r = harness.trial(kAt, j->fn, {}, t, /*formsMode=*/true, keepLr,
                               frmZero);
        if (r == Harness::Mismatch || r == Harness::Incomplete) {
          ok = false;
          outs() << "FAIL " << name << " [" << text << "] " << enc << ": "
                 << harness.error() << "\n";
        }
        compared += r == Harness::Ok;
      }
      if (!ok) {
        ++failed;
        continue;
      }
      if (!compared)
        ++skippedForms;
      if (o.verbose)
        outs() << "ok   " << name << " [" << text << "] (" << compared
               << " compared)\n";
    }
  }
  unsigned noSample = 0;
  for (const char *const *n = kSupportedOpcodes; *n; ++n)
    if ((!re || re->match(*n)) && !samples.count(*n) &&
        !leftOutNames.count(*n)) {
      ++noSample;
      if (o.verbose)
        outs() << "no sample: " << *n << "\n";
    }
  leftOut = leftOutNames.size();
  outs() << forms << " encodings of " << samples.size() << " opcodes, "
         << failed << " failed, " << skippedForms
         << " never compared (every trial faulted); " << leftOut
         << " opcodes left out (not in Unicorn); " << noSample
         << " opcodes with a semantic got no sample\n";
  return failed ? 1 : 0;
}
