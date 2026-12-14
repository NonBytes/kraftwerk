//===- Decoder.cpp - RISC-V decoding through LLVM MC ----------------------===//

#include "kraftwerk/Target/RISCV/Decoder.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCDisassembler/MCDisassembler.h"
#include "llvm/MC/MCInstPrinter.h"
#include "llvm/MC/MCInstrAnalysis.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

#include <mutex>
#include <vector>

extern "C" void LLVMInitializeRISCVTargetInfo();
extern "C" void LLVMInitializeRISCVTargetMC();
extern "C" void LLVMInitializeRISCVDisassembler();

using namespace llvm;
using namespace kraftwerk::rv;

/// RVA23U64 (with the vector extension) plus C and the compressed and
/// bit-manipulation extensions compilers emit for it.
static const char *const kFeatures =
    "+m,+a,+f,+d,+c,+zicsr,+zifencei,+zba,+zbb,+zbs,+zbc,+zicond,+zfa,+zfh,"
    "+zcb,+zihintpause,+zihintntl,+zawrs,+zacas,+zabha,+zkt,+v";

struct Decoder::Impl {
  bool rv32 = false;
  Triple triple;
  const Target *target = nullptr;
  std::unique_ptr<MCRegisterInfo> mri;
  std::unique_ptr<MCAsmInfo> mai;
  std::unique_ptr<MCSubtargetInfo> sti;
  std::unique_ptr<MCInstrInfo> mii;
  std::unique_ptr<MCContext> ctx;
  std::unique_ptr<MCDisassembler> dis;
  std::unique_ptr<MCInstPrinter> printer;
  std::unique_ptr<MCInstrAnalysis> mia;
  std::vector<RegRef> regs; // by MC register number
  unsigned xRegs[32] = {};
  StringMap<unsigned> opcodes;
};

static RegRef classify(StringRef name) {
  RegRef r;
  unsigned n;
  if (name.consume_front("X") && !name.getAsInteger(10, n) && n < 32) {
    r.kind = n ? RegRef::X : RegRef::ZR;
    r.idx = n;
    r.width = 64;
    return r;
  }
  // Vector registers: V8, groups V8M2, segment tuples V8_V9 / V8M2_V10M2.
  if (name.starts_with("V") && name.size() > 1 && isDigit(name[1])) {
    SmallVector<StringRef, 8> parts;
    name.split(parts, '_');
    unsigned first = 0, per = 1;
    for (size_t k = 0; k < parts.size(); ++k) {
      StringRef p = parts[k].drop_front(); // the digits after V
      auto [num, m] = p.split('M');
      unsigned v = 0, g = 1;
      if (num.getAsInteger(10, v) || v >= 32 ||
          (!m.empty() && m.getAsInteger(10, g)))
        return r;
      if (k == 0) {
        first = v;
        per = g;
      }
    }
    r.kind = RegRef::V;
    r.idx = first;
    r.regs = per * unsigned(parts.size());
    r.width = 128 * r.regs;
    return r;
  }
  if (name.consume_front("F")) {
    auto [num, sfx] = name.split('_');
    if (!num.getAsInteger(10, n) && n < 32) {
      unsigned w = sfx == "D" ? 64 : sfx == "F" ? 32 : sfx == "H" ? 16 : 0;
      if (w) {
        r.kind = RegRef::F;
        r.idx = n;
        r.width = w;
      }
    }
  }
  return r;
}

Decoder::Decoder(bool rv32) : impl(std::make_unique<Impl>()) {
  impl->rv32 = rv32;
  impl->triple = Triple(rv32 ? "riscv32-unknown-linux-gnu"
                             : "riscv64-unknown-linux-gnu");
  static std::once_flag once;
  std::call_once(once, [] {
    LLVMInitializeRISCVTargetInfo();
    LLVMInitializeRISCVTargetMC();
    LLVMInitializeRISCVDisassembler();
  });
  Impl &m = *impl;
  std::string err;
  m.target = TargetRegistry::lookupTarget(m.triple, err);
  if (!m.target)
    report_fatal_error(Twine("RISCV target not available: ") + err);
  MCTargetOptions opts;
  m.mri.reset(m.target->createMCRegInfo(m.triple));
  m.mai.reset(m.target->createMCAsmInfo(*m.mri, m.triple, opts));
  m.sti.reset(
      m.target->createMCSubtargetInfo(
          m.triple, m.rv32 ? "generic-rv32" : "generic-rv64", kFeatures));
  m.mii.reset(m.target->createMCInstrInfo());
  m.ctx = std::make_unique<MCContext>(m.triple, *m.mai, *m.mri, *m.sti);
  m.dis.reset(m.target->createMCDisassembler(*m.sti, *m.ctx));
  m.printer.reset(
      m.target->createMCInstPrinter(m.triple, 0, *m.mai, *m.mii, *m.mri));
  m.printer->setPrintBranchImmAsAddress(true);
  m.mia.reset(m.target->createMCInstrAnalysis(m.mii.get()));
  m.regs.resize(m.mri->getNumRegs());
  for (unsigned r = 1; r < m.mri->getNumRegs(); ++r) {
    m.regs[r] = classify(m.mri->getName(r));
    if (m.regs[r].kind == RegRef::X || m.regs[r].kind == RegRef::ZR)
      m.xRegs[m.regs[r].idx] = r;
  }
  for (unsigned o = 0; o < m.mii->getNumOpcodes(); ++o)
    m.opcodes[m.mii->getName(o)] = o;
}

Decoder::~Decoder() = default;

Decoder &Decoder::get(bool rv32) {
  thread_local Decoder d64(false), d32(true);
  return rv32 ? d32 : d64;
}

bool Decoder::isRV32() const { return impl->rv32; }

bool Decoder::decode(ArrayRef<uint8_t> bytes, uint64_t addr, MCInst &inst,
                     unsigned &size) {
  if (bytes.size() < 2)
    return false;
  unsigned want = lengthOf(bytes[0]);
  if (bytes.size() < want)
    return false;
  uint64_t got = 0;
  inst.clear();
  auto st = impl->dis->getInstruction(inst, got, bytes.take_front(want), addr,
                                      nulls());
  if (st != MCDisassembler::Success || got != want)
    return false;
  size = want;
  return true;
}

std::string Decoder::print(const MCInst &inst, uint64_t addr) {
  std::string s;
  raw_string_ostream os(s);
  impl->printer->printInst(&inst, addr, "", *impl->sti, os);
  StringRef t = StringRef(s).trim();
  std::string out;
  bool space = false;
  for (char c : t) {
    if (c == '\t') {
      space = true;
      continue;
    }
    if (space && !out.empty())
      out += ' ';
    space = false;
    out += c;
  }
  return out;
}

StringRef Decoder::opcodeName(unsigned opcode) const {
  return impl->mii->getName(opcode);
}

std::optional<unsigned> Decoder::opcodeNamed(StringRef name) const {
  auto it = impl->opcodes.find(name);
  if (it == impl->opcodes.end())
    return std::nullopt;
  return it->second;
}

unsigned Decoder::numOpcodes() const { return impl->mii->getNumOpcodes(); }

const MCInstrDesc &Decoder::desc(unsigned opcode) const {
  return impl->mii->get(opcode);
}

std::optional<uint64_t> Decoder::branchTarget(const MCInst &inst,
                                              uint64_t addr,
                                              unsigned size) const {
  uint64_t t;
  if (impl->mia->evaluateBranch(inst, addr, size, t))
    return t;
  return std::nullopt;
}

RegRef Decoder::reg(unsigned mcReg) const {
  if (mcReg >= impl->regs.size())
    return {};
  return impl->regs[mcReg];
}

StringRef Decoder::regName(unsigned mcReg) const {
  return impl->mri->getName(mcReg);
}

unsigned Decoder::xReg(unsigned n) const { return impl->xRegs[n & 31]; }
