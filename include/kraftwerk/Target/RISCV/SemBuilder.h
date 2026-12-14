//===- SemBuilder.h - Builder API for generated RISC-V semantics -*- C++ -*-===//
//
// The TableGen-generated semantic functions (RISCVSemantics.inc) are written
// against this API. Operands are those of the MC instruction, in MC order:
// registers, and immediates as MC decodes them (already sign-extended; lui/
// auipc immediates are the 20-bit field, branch and jal offsets in bytes).
// Compressed opcodes (C_*) share the operand layout of their base
// instruction (tied operands included), so they use the same records.
//
// Reads see the state at instruction start; writes become visible to the
// next instruction.
//
// RV32 (a decoder for RV32): x registers hold 32-bit values zero-extended
// to 64 bits; writes of 32- or 64-bit values keep the low 32 bits, and
// addresses and jump targets wrap at 32 bits. Immediates stay sign-extended
// to 64 bits (x - 16, not x + 0xfffffff0: the 32-bit stack unwrap in
// PromoteStack relies on it). Operations whose result depends on bits above
// XLEN (signed compares, right shifts, shift amounts, high products,
// signed division, counts, rotates, bit indices) read `(xop N)`: the
// operand at XLEN width (the same value as `op` on RV64).
//
// Floating point: results that are NaN are the canonical NaN (RISC-V does
// not propagate payloads); a 32-bit (16-bit) read of an f register that is
// not NaN-boxed gives the canonical NaN; 32/16-bit writes NaN-box. Rounding
// modes from the encoding are exact for conversions and rounding; for the
// arithmetic operations (add..sqrt, fma) only round-to-nearest-even is
// modelled: the dynamic mode is assumed to be RNE there, and any other static
// mode is refused.
//
// Vector (RVV 1.0): every vector opcode's record is `(vec)`, lifted in
// Vector.cpp for the vtype the front end's dataflow finds (setVType).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_RISCV_SEMBUILDER_H
#define KRAFTWERK_TARGET_RISCV_SEMBUILDER_H

#include "kraftwerk/Target/Common/Lifter.h"
#include "kraftwerk/Target/Common/SemCore.h"
#include "kraftwerk/Target/RISCV/Decoder.h"
#include "kraftwerk/Target/RISCV/MachineState.h"

#include "llvm/MC/MCInst.h"

namespace kraftwerk::rv {

using common::Terminator;

/// The fields of a vtype value (VLEN = kVlen).
struct VType {
  unsigned sew = 8; // 8..64
  int lmul = 0;     // log2(LMUL): -3..3
  bool ta = false, ma = false;
  /// Elements per register group: VLEN * LMUL / SEW.
  unsigned vlmax() const {
    return lmul >= 0 ? (kVlen << lmul) / sew : (kVlen >> -lmul) / sew;
  }
};
/// `vt` as vsetvli sets it, or none if it sets vill (reserved bits, SEW >
/// 64, LMUL encoding 4, a fractional LMUL with SEW > 64 * LMUL: QEMU's
/// rules with ELEN = 64).
std::optional<VType> decodeVType(uint64_t vt);

class SemBuilder : public common::SemCore {
public:
  SemBuilder(mlir::OpBuilder &b, MachineState &state, Decoder &dec)
      : SemCore(b), state(state), dec(dec), xlen32(dec.isRV32()) {
    mem = &next.mem;
  }
  bool rv32() const { return xlen32; }

  /// Starts lifting `inst` (`size` bytes) at `pc`.
  void begin(uint64_t pc, unsigned size, const llvm::MCInst &inst,
             mlir::Location loc);
  mlir::LogicalResult finish();
  const Terminator &terminator() const { return term; }
  uint64_t pc() const { return curPc; }

  //===--- Operands ----------------------------------------------------===//
  /// Register operand (x0 reads 0; f registers at their view's width,
  /// unboxed: a 32/16-bit view of a value that is not NaN-boxed reads as
  /// the canonical NaN), or an immediate as an i64 constant.
  Value op(unsigned i);
  /// The f register's low bits at its view's width without the NaN-box
  /// check (fsw, fmv.x.w).
  Value raw(unsigned i);
  /// Writes a register operand: x0 drops the write, x registers take 64
  /// bits, 32/16-bit f views NaN-box.
  void setOp(unsigned i, Value v);
  /// Operand i at XLEN width (op on RV64, its low 32 bits on RV32).
  Value xop(unsigned i);
  /// Immediate i as an i64 constant.
  Value imm(unsigned i);
  /// An address or jump target: wraps at 32 bits on RV32.
  Value addr(Value a);
  /// Memory at a wrapped address.
  Value load(unsigned w, Value a) { return SemCore::load(w, addr(a)); }
  void store(Value a, Value v) { SemCore::store(addr(a), v); }
  /// lui/c.lui: sext(imm20 << 12); auipc: pc + sext(imm20 << 12).
  Value lui(unsigned i);
  Value auipc(unsigned i);
  /// pc + immediate i (branch targets).
  Value pcrel(unsigned i);
  /// The low 32 bits of `v` sign-extended to 64 (the W forms).
  Value sw(Value v) { return sext(64, trunc(32, v)); }
  /// zext/sext to 64 bits.
  Value zx(Value v) { return zext(64, v); }
  Value sx(Value v) { return sext(64, v); }
  /// An i1 as 0/1 at 64 bits.
  Value b64(Value c) { return zext(64, c); }
  /// Shift count: the low log2(w) bits of `c`, at w bits (w = width of `like`).
  Value shamt(Value like, Value c);
  Value id(Value v) { return v; }

  //===--- Registers ---------------------------------------------------===//
  Value gpr(Reg r) { return state.xr(unsigned(r)); }
  void setGpr(Reg r, Value v);

  //===--- RISC-V arithmetic -------------------------------------------===//
  /// Divisions as RISC-V defines them: x / 0 = all ones, x % 0 = x,
  /// INT_MIN / -1 = INT_MIN with remainder 0 (no traps), at the operands'
  /// width.
  Value divR(Value a, Value b2);
  Value divuR(Value a, Value b2);
  Value remR(Value a, Value b2);
  Value remuR(Value a, Value b2);
  /// mulhsu: high half of signed a times unsigned b.
  Value mulhsu(Value a, Value b2);
  /// Zbb: orc.b (each byte all ones if nonzero), Zbc carry-less products.
  Value orcb(Value a);
  Value clmul(Value a, Value b2, unsigned kind); // 0 low, 1 high, 2 reversed

  //===--- Control -----------------------------------------------------===//
  Value nextPc() { return cst(int64_t(curPc + curSize), 64); }
  void jump(Value target);
  void branch(Value c, Value target);
  void ret();
  void trap();
  /// jal rd (operand 0), offset (operand 1): x0 jumps, ra calls, any other
  /// link register is written and the jump taken (millicode calls).
  void jal(unsigned rd, unsigned off);
  /// c.jal offset (RV32): a call, ra linked.
  void cjal(unsigned off);
  /// jalr rd, rs1, imm: target (rs1 + imm) & ~1; `jalr x0, 0(ra)` returns,
  /// ra links a call, x0 jumps.
  void jalr(unsigned rd, unsigned rs, unsigned off);
  /// c.jr rs (a return for ra), c.jalr rs (a call).
  void cjr(unsigned rs);
  void cjalr(unsigned rs);
  /// ecall: the Linux system call ABI: a0 = syscall(a7; a0-a5), memory may
  /// change, other registers kept.
  void ecall();
  /// Zicsr: rd (operand 0) = csr (immediate 1); the csr becomes `src` (rw),
  /// csr | src (rs), csr & ~src (rc). `write` is false for rs/rc with x0 or
  /// a zero immediate (no write side effect).
  void csr(unsigned kind, Value src, bool write);
  /// Operand i is x0 (or a zero immediate).
  bool isZero(unsigned i);

  //===--- Floating point ----------------------------------------------===//
  /// Rounding mode of immediate i (the rm field), or Dyn. The pseudo
  /// operand indices kRmDyn and kRmRtz stand for the dynamic mode and
  /// round-toward-zero (vector instructions have no rm field).
  static constexpr unsigned kRmDyn = ~0u, kRmRtz = ~0u - 1;
  unsigned rm(unsigned i);
  /// The canonical NaN at width w, and `v` with NaN replaced by it.
  Value canonNaN(unsigned w);
  Value canon(Value v);
  Value isNaN(Value v);
  /// Arithmetic with rounding mode in immediate `rmi` (RNE or dynamic only;
  /// see the file comment), results canonical.
  Value viaDouble(Value a, llvm::function_ref<Value(Value)> fn);
  Value fbin(llvm::StringRef kind, Value a, Value b2, unsigned rmi);
  Value fsqrtR(Value a, unsigned rmi);
  /// fmadd family: (negP ? -(a*b) : a*b) + (negC ? -c : c), one rounding.
  Value fmaR(Value a, Value b2, Value c, unsigned negP, unsigned negC,
             unsigned rmi);
  /// fmin/fmax (IEEE 754-2019 minimumNumber/maximumNumber: -0 < +0, a NaN
  /// loses against a number, both NaN gives the canonical NaN); Zfa fminm/
  /// fmaxm (minimum/maximum: NaN if either is NaN).
  Value fminR(Value a, Value b2);
  Value fmaxR(Value a, Value b2);
  Value fminmR(Value a, Value b2);
  Value fmaxmR(Value a, Value b2);
  /// fsgnj (0), fsgnjn (1), fsgnjx (2): a's magnitude, the sign from b.
  Value fsgnj(unsigned kind, Value a, Value b2);
  /// feq/flt/fle as 0/1 at 64 bits (false if either is NaN).
  Value fcmpR(llvm::StringRef pred, Value a, Value b2);
  /// fclass: the 10-bit class mask at 64 bits.
  Value fclass(Value a);
  /// Float -> `w`-bit integer, rounded as immediate `rmi` says, saturated,
  /// NaN -> the maximum; W results are sign-extended to 64 bits by the
  /// caller.
  Value fcvtI(unsigned w, unsigned isSigned, Value a, unsigned rmi);
  /// Integer -> float of width fw, rounded as immediate `rmi` says.
  Value fcvtF(unsigned fw, unsigned isSigned, Value a, unsigned rmi);
  /// Float width conversion (canonical NaN), rounded as `rmi` says.
  Value fcvtFF(unsigned fw, Value a, unsigned rmi);
  /// Zfa: fround (inexact ignored) and froundnx to an integral value in
  /// the mode of `rmi`, fli (immediate i: the 32-entry table), fcvtmod.w.d.
  Value froundR(Value a, unsigned rmi);
  Value fli(unsigned i, unsigned w);
  Value fcvtmod(Value a);

  //===--- Vector (RVV 1.0, Vector.cpp) ----------------------------------===//
  /// The vtype the instruction executes under, from the front end's
  /// dataflow (vsetvli/vsetivli with an immediate reaching it on every
  /// path), or none.
  void setVType(std::optional<uint64_t> vt) { knownVType = vt; }
  /// Lifts the vector instruction (dispatch on the opcode name).
  void vec();

private:
  friend class VecLifter;
  std::optional<uint64_t> knownVType;

  const llvm::MCOperand &mcop(unsigned i);
  int64_t rawImm(unsigned i);
  RegRef regOf(unsigned i);
  /// The static rounding mode of `rmi` for arithmetic (fails on non-RNE).
  bool arithRM(unsigned rmi);
  /// Applies `fn(mode)` for the mode of `rmi` (exact for dynamic: a select
  /// over the five modes by frm).
  Value byMode(unsigned rmi, llvm::function_ref<Value(unsigned)> fn);

  MachineState &state;
  MachineState next;
  Decoder &dec;
  const llvm::MCInst *inst = nullptr;
  uint64_t curPc = 0;
  unsigned curSize = 4;
  Terminator term;
  Value pendingCall;
  bool xlen32 = false;
};

/// Generated from RISCVSemantics.td: lifts `sb`'s instruction with the
/// semantic for MC opcode `opcode`. False if there is none.
bool liftSemantics(SemBuilder &sb, Decoder &dec, unsigned opcode);

/// MC opcode names with a semantic, null-terminated (generated).
extern const char *const kSupportedOpcodes[];

} // namespace kraftwerk::rv

#endif
