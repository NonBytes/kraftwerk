//===- ArchState.cpp - Machine-state layout descriptors -------------------===//
//
// The layouts must match the front ends' MachineState structs
// (Target/X86/MachineState.h, Target/AArch64/MachineState.h); both check it
// with static_asserts.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/Common/ArchState.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::common;

namespace {

// x86-64: 16 GPRs, 6 flags (mach::FlagKind order), 16 xmm, fs/gs bases,
// 16 upper ymm halves, memory.
namespace x86l {
constexpr unsigned kGPRs = 16, kFlags = 6, kXmm = 16, kSegs = 2, kYmmh = 16;
constexpr unsigned kFlag0 = kGPRs, kXmm0 = kFlag0 + kFlags,
                   kSeg0 = kXmm0 + kXmm, kYmmh0 = kSeg0 + kSegs,
                   kMem = kYmmh0 + kYmmh;
const char *const kGprNames[] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp",
                                 "rsi", "rdi", "r8",  "r9",  "r10", "r11",
                                 "r12", "r13", "r14", "r15"};
// i386 keeps the x87 control word and C0-C3 in r8-r12 (X87.cpp).
const char *const kGprNames32[] = {"eax", "ecx", "edx", "ebx", "esp", "ebp",
                                   "esi", "edi", "fpcw", "c0", "c1", "c2",
                                   "c3", "r13d", "r14d", "r15d"};
const char *const kFlagNames[] = {"cf", "pf", "af", "zf", "sf", "of"};
const char *const kSegNames[] = {"fsbase", "gsbase"};
} // namespace x86l

// AArch64: x0-x30, sp, the flags n z c v, v0-v31 (128 bits), tpidr_el0,
// memory.
namespace a64l {
constexpr unsigned kX = 31, kFlags = 4, kV = 32;
constexpr unsigned kSp = kX, kFlag0 = kSp + 1, kV0 = kFlag0 + kFlags,
                   kTpidr = kV0 + kV, kMem = kTpidr + 1;
const char *const kFlagNames[] = {"n", "z", "c", "v"};
} // namespace a64l

const ArchInfo kX86 = {Arch::X86_64,
                       "x86_64",
                       x86l::kMem + 1,
                       x86l::kMem,
                       /*spIdx=*/4,
                       /*linkReg=*/std::nullopt,
                       /*callPushBytes=*/8,
                       x86l::kGPRs,
                       x86l::kFlag0,
                       x86l::kFlags};

const ArchInfo kX86_32 = {Arch::X86_32,
                          "i386",
                          x86l::kMem + 1,
                          x86l::kMem,
                          /*spIdx=*/4,
                          /*linkReg=*/std::nullopt,
                          /*callPushBytes=*/4,
                          x86l::kGPRs,
                          x86l::kFlag0,
                          x86l::kFlags,
                          /*pointerBytes=*/4};

// ARMv7: r0-r12, sp, lr (pc is not state), the flags n z c v q and
// ge0-ge3 (parallel add/subtract, sel), FPSCR's n z c v (fpn..fpv) and
// qc, d0-d31
// (64 bits; s and q registers are views of them), tpidruro, memory.
namespace arml {
constexpr unsigned kGPRs = 15, kFlags = 14, kD = 32;
constexpr unsigned kSp = 13, kLr = 14, kFlag0 = kGPRs, kD0 = kFlag0 + kFlags,
                   kTpidr = kD0 + kD, kMem = kTpidr + 1;
const char *const kFlagNames[] = {"n", "z", "c", "v", "q",
                                  "ge0", "ge1", "ge2", "ge3", "fpn", "fpz",
                                  "fpc", "fpv", "qc"};
} // namespace arml

const ArchInfo kArm = {Arch::ARM,
                       "arm",
                       arml::kMem + 1,
                       arml::kMem,
                       arml::kSp,
                       /*linkReg=*/arml::kLr,
                       /*callPushBytes=*/0,
                       arml::kGPRs,
                       arml::kFlag0,
                       arml::kFlags,
                       /*pointerBytes=*/4};

const ArchInfo kA64 = {Arch::AArch64,
                       "aarch64",
                       a64l::kMem + 1,
                       a64l::kMem,
                       a64l::kSp,
                       /*linkReg=*/30,
                       /*callPushBytes=*/0,
                       /*numGPRs=*/a64l::kSp + 1,
                       a64l::kFlag0,
                       a64l::kFlags};

// eBPF: r0-r10 (r10 is the read-only 512-byte frame pointer), no flags, memory.
namespace bpfl {
constexpr unsigned kGPRs = 11, kSp = 10, kMem = kGPRs;
} // namespace bpfl

const ArchInfo kBpf = {Arch::BPF,
                       "bpf",
                       bpfl::kMem + 1,
                       bpfl::kMem,
                       bpfl::kSp,
                       /*linkReg=*/std::nullopt,
                       /*callPushBytes=*/0,
                       bpfl::kGPRs,
                       /*flagIdx0=*/bpfl::kMem,
                       /*numFlags=*/0,
                       /*pointerBytes=*/8};

// RISC-V (RV64): x1-x31 (x0 is the zero register, not state), f0-f31 as
// 64-bit values (NaN-boxed singles), frm, v0-v31 (VLEN = 128 bits), vl,
// vtype, memory. Index i < 31 is x(i+1).
namespace rvl {
constexpr unsigned kX = 31, kF = 32, kV = 32;
constexpr unsigned kRa = 0, kSp = 1, kF0 = kX, kFrm = kF0 + kF,
                   kV0 = kFrm + 1, kVl = kV0 + kV, kVtype = kVl + 1,
                   kMem = kVtype + 1;
const char *const kXNames[] = {
    "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1",
    "a2", "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6",
    "s7", "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6"};
const char *const kFNames[] = {
    "ft0", "ft1", "ft2", "ft3", "ft4", "ft5", "ft6", "ft7",
    "fs0", "fs1", "fa0", "fa1", "fa2", "fa3", "fa4", "fa5",
    "fa6", "fa7", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7",
    "fs8", "fs9", "fs10", "fs11", "ft8", "ft9", "ft10", "ft11"};
} // namespace rvl

const ArchInfo kRv64 = {Arch::RISCV64,
                        "riscv64",
                        rvl::kMem + 1,
                        rvl::kMem,
                        rvl::kSp,
                        /*linkReg=*/rvl::kRa,
                        /*callPushBytes=*/0,
                        rvl::kX,
                        /*flagIdx0=*/rvl::kMem,
                        /*numFlags=*/0,
                        /*pointerBytes=*/8};

const ArchInfo kRv32 = {Arch::RISCV32,
                        "riscv32",
                        rvl::kMem + 1,
                        rvl::kMem,
                        rvl::kSp,
                        /*linkReg=*/rvl::kRa,
                        /*callPushBytes=*/0,
                        rvl::kX,
                        /*flagIdx0=*/rvl::kMem,
                        /*numFlags=*/0,
                        /*pointerBytes=*/4};

} // namespace

const ArchInfo &common::archInfo(Arch a) {
  switch (a) {
  case Arch::AArch64: return kA64;
  case Arch::X86_32: return kX86_32;
  case Arch::ARM: return kArm;
  case Arch::BPF: return kBpf;
  case Arch::RISCV64: return kRv64;
  case Arch::RISCV32: return kRv32;
  case Arch::X86_64: break;
  }
  return kX86;
}

StateRole ArchInfo::role(unsigned i) const {
  if (i == memIdx)
    return StateRole::Memory;
  if (i == spIdx)
    return StateRole::StackPointer;
  if (i < numGPRs)
    return StateRole::GPR;
  if (i >= flagIdx0 && i < flagIdx0 + numFlags)
    return StateRole::Flag;
  if (isX86())
    return i >= x86l::kSeg0 && i < x86l::kYmmh0 ? StateRole::Special
                                                : StateRole::Vector;
  if (arch == Arch::ARM)
    return i == arml::kTpidr ? StateRole::Special : StateRole::Vector;
  if (isRiscv())
    return i == rvl::kFrm || i == rvl::kVl || i == rvl::kVtype
               ? StateRole::Special
               : StateRole::Vector;
  return i == a64l::kTpidr ? StateRole::Special : StateRole::Vector;
}

std::string ArchInfo::valueName(unsigned i) const {
  if (i == memIdx)
    return "mem";
  if (isX86()) {
    using namespace x86l;
    if (i < kGPRs)
      return arch == Arch::X86_32 ? kGprNames32[i] : kGprNames[i];
    if (i < kXmm0)
      return kFlagNames[i - kFlag0];
    if (i < kSeg0) {
      if (arch == Arch::X86_32 && i - kXmm0 >= 8) // x87 stack (X87.cpp)
        return "st" + std::to_string(i - kXmm0 - 8);
      return "xmm" + std::to_string(i - kXmm0);
    }
    if (i < kYmmh0)
      return kSegNames[i - kSeg0];
    return "ymmh" + std::to_string(i - kYmmh0);
  }
  if (arch == Arch::ARM) {
    using namespace arml;
    if (i < kSp)
      return "r" + std::to_string(i);
    if (i == kSp)
      return "sp";
    if (i == kLr)
      return "lr";
    if (i < kD0)
      return kFlagNames[i - kFlag0];
    if (i < kTpidr)
      return "d" + std::to_string(i - kD0);
    return "tpidruro";
  }
  if (arch == Arch::BPF)
    return "r" + std::to_string(i);
  if (isRiscv()) {
    using namespace rvl;
    if (i < kF0)
      return kXNames[i];
    if (i < kFrm)
      return kFNames[i - kF0];
    if (i == kFrm)
      return "frm";
    if (i < kVl)
      return "v" + std::to_string(i - kV0);
    return i == kVl ? "vl" : "vtype";
  }
  using namespace a64l;
  if (i < kX)
    return "x" + std::to_string(i);
  if (i == kSp)
    return "sp";
  if (i < kV0)
    return kFlagNames[i - kFlag0];
  if (i < kTpidr)
    return "v" + std::to_string(i - kV0);
  return "tpidr_el0";
}

SmallVector<Type> ArchInfo::types(MLIRContext *ctx) const {
  SmallVector<Type> out;
  for (unsigned i = 0; i < numValues; ++i) {
    switch (role(i)) {
    case StateRole::Memory:
      out.push_back(mach::MemType::get(ctx));
      break;
    case StateRole::Flag:
      out.push_back(IntegerType::get(ctx, 1));
      break;
    case StateRole::Vector:
      out.push_back(IntegerType::get(
          ctx, arch == Arch::ARM || (isRiscv() && i < rvl::kV0) ? 64 : 128));
      break;
    default:
      out.push_back(IntegerType::get(ctx, 64));
    }
  }
  return out;
}

const ArchInfo *common::archOf(func::FuncOp fn) {
  const ArchInfo *a = &kX86;
  if (auto s = fn->getAttrOfType<StringAttr>(kArchAttr)) {
    auto arch = parseArch(s.getValue());
    if (!arch)
      return nullptr;
    a = &archInfo(*arch);
  }
  if (fn.getNumArguments() != a->numValues ||
      !isa<mach::MemType>(fn.getArgument(a->memIdx).getType()))
    return nullptr;
  return a;
}

namespace {
struct ArchRow {
  Arch arch;
  BinaryImage::Arch image;
};
const ArchRow kArchRows[] = {
    {Arch::X86_64, BinaryImage::Arch::X86_64},
    {Arch::AArch64, BinaryImage::Arch::AArch64},
    {Arch::X86_32, BinaryImage::Arch::X86_32},
    {Arch::ARM, BinaryImage::Arch::ARM},
    {Arch::BPF, BinaryImage::Arch::BPF},
    {Arch::RISCV64, BinaryImage::Arch::RISCV64},
    {Arch::RISCV32, BinaryImage::Arch::RISCV32},
};
} // namespace

std::optional<Arch> common::archOfImage(BinaryImage::Arch a) {
  for (const ArchRow &r : kArchRows)
    if (r.image == a)
      return r.arch;
  return std::nullopt;
}

BinaryImage::Arch common::imageArch(Arch a) {
  for (const ArchRow &r : kArchRows)
    if (r.arch == a)
      return r.image;
  return BinaryImage::Arch::Unknown;
}

bool common::archSupported(Arch a) {
#ifndef KRAFTWERK_HAVE_RISCV
  if (a == Arch::RISCV64 || a == Arch::RISCV32)
    return false;
#endif
  return true;
}

std::optional<Arch> common::parseArch(StringRef name) {
  if (name == "x86_64" || name == "x86-64")
    return Arch::X86_64;
  if (name == "aarch64" || name == "arm64")
    return Arch::AArch64;
  if (name == "i386" || name == "x86" || name == "i686")
    return Arch::X86_32;
  if (name == "arm" || name == "armv7" || name == "thumb")
    return Arch::ARM;
  if (name == "bpf" || name == "ebpf" || name == "bpfel" || name == "bpfeb")
    return Arch::BPF;
  if (name == "riscv64" || name == "rv64")
    return Arch::RISCV64;
  if (name == "riscv32" || name == "rv32")
    return Arch::RISCV32;
  return std::nullopt;
}
