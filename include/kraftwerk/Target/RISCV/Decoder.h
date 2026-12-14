//===- Decoder.h - RISC-V decoding through LLVM MC -------------*- C++ -*-===//
//
// LLVM's RISCV MC disassembler for riscv64 with the extensions of the
// RVA23U64 profile plus C, the instruction printer for listings (ABI
// register names), and register/opcode metadata. Semantics are keyed on MC
// opcode names (MCInstrInfo::getName), never on numeric opcodes.
//
// Built only with an LLVM that has the RISCV target (KRAFTWERK_HAVE_RISCV).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_RISCV_DECODER_H
#define KRAFTWERK_TARGET_RISCV_DECODER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/MCInst.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace llvm {
class MCInstrDesc;
}

namespace kraftwerk::rv {

/// What an MC register is in the machine state.
struct RegRef {
  enum Kind {
    X,  // x1-x31 (idx = register number), 64 bits
    ZR, // x0: reads 0, writes are dropped
    F,  // f0-f31 (idx): h/s/d views of 16/32/64 bits (`width`)
    V,  // v0-v31 (idx: the first register; `regs`: a group of 2/4/8 or a
        // segment tuple, as V8M2 or V8_V9_V10)
    Unsupported
  } kind = Unsupported;
  unsigned idx = 0, width = 0;
  unsigned regs = 1;
};

class Decoder {
public:
  /// A decoder for the calling thread (MC objects are created once per
  /// thread), for RV64 or RV32 (XLEN-specific encodings: c.jal, c.flw on
  /// RV32; the W forms, c.ld on RV64).
  static Decoder &get(bool rv32 = false);
  bool isRV32() const;
  ~Decoder();

  /// Bytes of the instruction starting with `lo` (the low byte): 2 for
  /// compressed encodings (low bits != 0b11), else 4.
  static unsigned lengthOf(uint8_t lo) { return (lo & 3) == 3 ? 4 : 2; }

  /// Decodes one instruction (2 or 4 bytes); `size` receives its length.
  /// False if the bytes are not a valid instruction.
  bool decode(llvm::ArrayRef<uint8_t> bytes, uint64_t addr, llvm::MCInst &inst,
              unsigned &size);
  /// Assembly text as llvm-objdump prints it (ABI register names), branch
  /// targets absolute.
  std::string print(const llvm::MCInst &inst, uint64_t addr);
  llvm::StringRef opcodeName(unsigned opcode) const;
  std::optional<unsigned> opcodeNamed(llvm::StringRef name) const;
  unsigned numOpcodes() const;
  const llvm::MCInstrDesc &desc(unsigned opcode) const;
  /// Direct target of a branch or jal (pc-relative immediate).
  std::optional<uint64_t> branchTarget(const llvm::MCInst &inst, uint64_t addr,
                                       unsigned size) const;
  RegRef reg(unsigned mcReg) const;
  llvm::StringRef regName(unsigned mcReg) const;
  /// MC register numbers of x0..x31 (encodings for the forms test).
  unsigned xReg(unsigned n) const;

private:
  explicit Decoder(bool rv32);
  struct Impl;
  std::unique_ptr<Impl> impl;
};

} // namespace kraftwerk::rv

#endif
