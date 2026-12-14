//===- SemBuilder.cpp - Builder API for generated RISC-V semantics --------===//
//
// Reference: The RISC-V Instruction Set Manual, Volume I (unprivileged,
// 20240411 and later), and the Sail RISC-V model for edge cases.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/RISCV/SemBuilder.h"

#include "kraftwerk/Target/Common/ArchState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"

#include <cmath>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::rv;

//===----------------------------------------------------------------------===//
// Instruction lifecycle
//===----------------------------------------------------------------------===//

void SemBuilder::begin(uint64_t pc, unsigned size, const llvm::MCInst &i,
                       Location l) {
  curPc = pc;
  curSize = size;
  inst = &i;
  loc = l;
  next = state;
  term = Terminator();
  err.clear();
  pendingCall = Value();
}

LogicalResult SemBuilder::finish() {
  if (!err.empty())
    return failure();
  state = next;
  if (pendingCall) {
    auto types = common::archInfo(xlen32 ? common::Arch::RISCV32
                                         : common::Arch::RISCV64)
                     .types(b.getContext());
    auto call =
        mach::CallOp::create(b, loc, types, pendingCall, state.flatten());
    state = MachineState::fromRange(call.getResults());
  }
  return success();
}

const llvm::MCOperand &SemBuilder::mcop(unsigned i) {
  static const llvm::MCOperand invalid;
  if (i >= inst->getNumOperands()) {
    fail("operand index out of range");
    return invalid;
  }
  return inst->getOperand(i);
}

int64_t SemBuilder::rawImm(unsigned i) {
  const llvm::MCOperand &o = mcop(i);
  if (!o.isImm()) {
    if (o.isValid())
      fail("operand is not an immediate");
    return 0;
  }
  return o.getImm();
}

RegRef SemBuilder::regOf(unsigned i) {
  const llvm::MCOperand &o = mcop(i);
  if (!o.isReg()) {
    if (o.isValid())
      fail("operand is not a register");
    return {};
  }
  RegRef r = dec.reg(o.getReg());
  if (r.kind == RegRef::Unsupported)
    fail(llvm::Twine("unsupported register ") + dec.regName(o.getReg()));
  return r;
}

//===----------------------------------------------------------------------===//
// Operands
//===----------------------------------------------------------------------===//

Value SemBuilder::canonNaN(unsigned w) {
  uint64_t bits = w == 64 ? 0x7ff8000000000000ull
                  : w == 32 ? 0x7fc00000ull
                            : 0x7e00ull;
  return cst(llvm::APInt(w, bits));
}

Value SemBuilder::raw(unsigned i) {
  const llvm::MCOperand &o = mcop(i);
  if (o.isImm())
    return cst(o.getImm(), 64);
  RegRef r = regOf(i);
  switch (r.kind) {
  case RegRef::X:
    return state.xr(r.idx);
  case RegRef::ZR:
    return cst(0, 64);
  case RegRef::F:
    return slice(state.f[r.idx], 0, r.width);
  case RegRef::Unsupported:
    break;
  }
  return cst(0, 64);
}

Value SemBuilder::op(unsigned i) {
  const llvm::MCOperand &o = mcop(i);
  if (o.isReg()) {
    RegRef r = regOf(i);
    if (r.kind == RegRef::F && r.width < 64) {
      Value full = state.f[r.idx];
      Value boxed = eq(slice(full, r.width, 64 - r.width),
                       cst(-1, 64 - r.width));
      return select(boxed, slice(full, 0, r.width), canonNaN(r.width));
    }
    return raw(i);
  }
  if (o.isImm())
    return imm(i);
  fail("unsupported operand kind");
  return cst(0, 64);
}

Value SemBuilder::xop(unsigned i) {
  Value v = op(i);
  return xlen32 && widthOf(v) == 64 ? trunc(32, v) : v;
}

Value SemBuilder::addr(Value a) {
  if (!xlen32)
    return a;
  return and_(a, cst(0xffffffffll, 64));
}

void SemBuilder::setOp(unsigned i, Value v) {
  RegRef r = regOf(i);
  if (r.kind == RegRef::Unsupported)
    return;
  if (xlen32 && (r.kind == RegRef::X || r.kind == RegRef::ZR) &&
      (widthOf(v) == 32 || widthOf(v) == 64))
    v = zext(64, trunc(32, v));
  if (widthOf(v) != r.width)
    return fail("write width does not match register width");
  switch (r.kind) {
  case RegRef::X:
    next.xr(r.idx) = v;
    return;
  case RegRef::ZR:
    return;
  case RegRef::F:
    if (r.width < 64)
      v = concat(cst(-1, 64 - r.width), v);
    next.f[r.idx] = v;
    return;
  case RegRef::Unsupported:
    return;
  }
}

void SemBuilder::setGpr(Reg r, Value v) {
  if (xlen32)
    v = zext(64, trunc(32, v));
  next.xr(unsigned(r)) = v;
}

Value SemBuilder::imm(unsigned i) { return cst(rawImm(i), 64); }

Value SemBuilder::lui(unsigned i) {
  return cst(int64_t(int32_t(uint32_t(rawImm(i)) << 12)), 64);
}

Value SemBuilder::auipc(unsigned i) {
  uint64_t v = curPc + uint64_t(int64_t(int32_t(uint32_t(rawImm(i)) << 12)));
  return cst(int64_t(xlen32 ? uint32_t(v) : v), 64);
}

Value SemBuilder::pcrel(unsigned i) {
  uint64_t v = curPc + uint64_t(rawImm(i));
  return cst(int64_t(xlen32 ? uint32_t(v) : v), 64);
}

Value SemBuilder::shamt(Value like, Value c) {
  unsigned w = widthOf(like);
  return and_(zext(w, trunc(std::min(widthOf(c), w), c)), cst(w - 1, w));
}

bool SemBuilder::isZero(unsigned i) {
  const llvm::MCOperand &o = mcop(i);
  if (o.isImm())
    return o.getImm() == 0;
  return o.isReg() && dec.reg(o.getReg()).kind == RegRef::ZR;
}

//===----------------------------------------------------------------------===//
// RISC-V arithmetic
//===----------------------------------------------------------------------===//

Value SemBuilder::divR(Value a, Value b2) {
  unsigned w = widthOf(a);
  Value ovf = and_(eq(a, cst(llvm::APInt::getSignedMinValue(w))),
                   eq(b2, cst(-1, w)));
  Value q = sdiv(a, select(ovf, cst(1, w), b2)); // INT_MIN / 1 = INT_MIN
  return select(eq(b2, cst(0, w)), cst(-1, w), q);
}

Value SemBuilder::divuR(Value a, Value b2) {
  unsigned w = widthOf(a);
  return select(eq(b2, cst(0, w)), cst(-1, w), udiv(a, b2));
}

Value SemBuilder::remR(Value a, Value b2) {
  unsigned w = widthOf(a);
  Value ovf = and_(eq(a, cst(llvm::APInt::getSignedMinValue(w))),
                   eq(b2, cst(-1, w)));
  Value r = srem(a, select(ovf, cst(1, w), b2)); // INT_MIN % 1 = 0
  return select(eq(b2, cst(0, w)), a, r);
}

Value SemBuilder::remuR(Value a, Value b2) {
  unsigned w = widthOf(a);
  return select(eq(b2, cst(0, w)), a, urem(a, b2));
}

Value SemBuilder::mulhsu(Value a, Value b2) {
  unsigned w = widthOf(a);
  Value p = mul(sext(2 * w, a), zext(2 * w, b2));
  return slice(p, w, w);
}

Value SemBuilder::orcb(Value a) {
  unsigned w = widthOf(a);
  SmallVector<Value> bytes;
  for (unsigned k = 0; k < w / 8; ++k)
    bytes.push_back(sext(8, ne(slice(a, 8 * k, 8), cst(0, 8))));
  return concatParts(bytes);
}

Value SemBuilder::clmul(Value a, Value b2, unsigned kind) {
  // clmul: bits 0..w-1 of the carry-less product; clmulh: bits w..2w-1;
  // clmulr: bits w-1..2w-2.
  unsigned w = widthOf(a);
  Value wa = zext(2 * w, a), acc = cst(0, 2 * w);
  for (unsigned k = 0; k < w; ++k) {
    Value bitK = slice(b2, k, 1);
    Value term = shl(wa, cst(k, 2 * w));
    acc = xor_(acc, select(bitK, term, cst(0, 2 * w)));
  }
  unsigned off = kind == 0 ? 0 : kind == 1 ? w : w - 1;
  return slice(acc, off, w);
}

//===----------------------------------------------------------------------===//
// Control
//===----------------------------------------------------------------------===//

void SemBuilder::jump(Value target) {
  term.kind = Terminator::Jump;
  term.target = target;
}
void SemBuilder::branch(Value c, Value target) {
  term.kind = Terminator::Branch;
  term.cond = c;
  term.target = target;
}
void SemBuilder::ret() { term.kind = Terminator::Return; }
void SemBuilder::trap() { term.kind = Terminator::Trap; }

void SemBuilder::jal(unsigned rd, unsigned off) {
  RegRef r = regOf(rd);
  Value target = pcrel(off);
  if (r.kind == RegRef::X && r.idx == 1) {
    next.xr(1) = nextPc();
    pendingCall = target;
    return;
  }
  setOp(rd, nextPc());
  jump(target);
}

void SemBuilder::cjal(unsigned off) {
  next.xr(1) = nextPc();
  pendingCall = pcrel(off);
}

void SemBuilder::jalr(unsigned rd, unsigned rs, unsigned off) {
  RegRef d = regOf(rd), s = regOf(rs);
  int64_t o = rawImm(off);
  if (d.kind == RegRef::ZR && s.kind == RegRef::X && s.idx == 1 && o == 0)
    return ret();
  Value target = addr(and_(add(op(rs), cst(o, 64)), cst(~int64_t(1), 64)));
  if (d.kind == RegRef::X && d.idx == 1) {
    next.xr(1) = nextPc();
    pendingCall = target;
    return;
  }
  setOp(rd, nextPc());
  jump(target);
}

void SemBuilder::cjr(unsigned rs) {
  RegRef s = regOf(rs);
  if (s.kind == RegRef::X && s.idx == 1)
    return ret();
  jump(addr(and_(op(rs), cst(~int64_t(1), 64))));
}

void SemBuilder::cjalr(unsigned rs) {
  Value target = addr(and_(op(rs), cst(~int64_t(1), 64)));
  next.xr(1) = nextPc();
  pendingCall = target;
}

void SemBuilder::ecall() {
  SmallVector<Value> args;
  for (unsigned n = 10; n <= 15; ++n) // a0-a5
    args.push_back(state.xr(n));
  auto sc = mach::SyscallOp::create(b, loc, b.getI64Type(),
                                    next.mem.getType(), state.xr(17), args,
                                    next.mem);
  next.xr(10) = xlen32 ? zext(64, trunc(32, sc.getResult())) : sc.getResult();
  next.mem = sc.getMemOut();
}

void SemBuilder::csr(unsigned kind, Value src, bool write) {
  unsigned n = unsigned(rawImm(1));
  Value old;
  switch (n) {
  case 0x001: // fflags: not modelled (reads 0, writes dropped)
    old = cst(0, 64);
    break;
  case 0x002: // frm
    old = state.frm;
    break;
  case 0x003: // fcsr = frm << 5 | fflags
    old = shl(state.frm, cst(5, 64));
    break;
  case 0xC00: // cycle, time, instret: environment queries
  case 0xC01:
  case 0xC02:
    if (write)
      return fail("write to a read-only CSR");
    old = mach::OpaqueOp::create(b, loc, b.getI64Type(),
                                 n == 0xC00   ? "rv.cycle"
                                 : n == 0xC01 ? "rv.time"
                                              : "rv.instret",
                                 ValueRange{});
    break;
  case 0x008: // vstart: 0 (see Vector.cpp)
    if (write)
      return fail("CSR not modelled");
    old = cst(0, 64);
    break;
  case 0xC20: // vl, vtype, vlenb
  case 0xC21:
  case 0xC22:
    if (write)
      return fail("write to a read-only CSR");
    old = n == 0xC20 ? state.vl : n == 0xC21 ? state.vtype : cst(kVlen / 8, 64);
    break;
  case 0xC80: // RV32: cycleh, timeh, instreth
  case 0xC81:
  case 0xC82:
    if (!xlen32)
      return fail("CSR not modelled");
    if (write)
      return fail("write to a read-only CSR");
    old = mach::OpaqueOp::create(b, loc, b.getI64Type(),
                                 n == 0xC80   ? "rv.cycleh"
                                 : n == 0xC81 ? "rv.timeh"
                                              : "rv.instreth",
                                 ValueRange{});
    break;
  default:
    return fail("CSR not modelled");
  }
  setOp(0, old);
  if (!write)
    return;
  Value v = kind == 0   ? src
            : kind == 1 ? or_(old, src)
                        : and_(old, not_(src));
  if (n == 0x002)
    next.frm = and_(v, cst(7, 64));
  else if (n == 0x003)
    next.frm = and_(lshr(v, cst(5, 64)), cst(7, 64));
}

//===----------------------------------------------------------------------===//
// Floating point
//===----------------------------------------------------------------------===//

namespace {
bool isFloatWidth(unsigned w) { return w == 16 || w == 32 || w == 64; }
/// RISC-V rm encoding -> SemCore rounding mode (0 N, 1 M, 2 P, 3 Z, 4 A).
unsigned coreMode(unsigned rm) {
  static const unsigned map[] = {0, 3, 1, 2, 4};
  return rm < 5 ? map[rm] : 0;
}
} // namespace

unsigned SemBuilder::rm(unsigned i) {
  if (i == kRmDyn)
    return unsigned(RoundingMode::Dyn);
  if (i == kRmRtz)
    return unsigned(RoundingMode::RTZ);
  return unsigned(rawImm(i));
}

Value SemBuilder::isNaN(Value v) {
  unsigned w = widthOf(v);
  Type ft = common::floatTypeOf(b.getContext(), w);
  Value f = arith::BitcastOp::create(b, loc, ft, v);
  return arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, f, f);
}

Value SemBuilder::canon(Value v) {
  return select(isNaN(v), canonNaN(widthOf(v)), v);
}

bool SemBuilder::arithRM(unsigned rmi) {
  unsigned m = rm(rmi);
  if (m == unsigned(RoundingMode::RNE) || m == unsigned(RoundingMode::Dyn))
    return true;
  fail("static rounding mode other than RNE in FP arithmetic is not modelled");
  return false;
}

Value SemBuilder::byMode(unsigned rmi, llvm::function_ref<Value(unsigned)> fn) {
  unsigned m = rm(rmi);
  if (m < 5)
    return fn(m);
  if (m != unsigned(RoundingMode::Dyn)) {
    fail("reserved rounding mode");
    return fn(0);
  }
  // Dynamic: frm selects; reserved frm values (5, 6) behave as RNE here
  // (the hardware raises an illegal instruction).
  Value r = fn(0);
  for (unsigned k = 1; k < 5; ++k)
    r = select(eq(state.frm, cst(k, 64)), fn(k), r);
  return r;
}

/// Half-precision arithmetic: add/sub/mul/div/sqrt computed in double and
/// rounded once to half are exact (53 >= 2*11 + 2 bits).
Value SemBuilder::viaDouble(Value a, llvm::function_ref<Value(Value)> fn) {
  if (widthOf(a) != 16)
    return fn(a);
  return fpconv(16, fn(fpconv(64, a)));
}

Value SemBuilder::fbin(llvm::StringRef kind, Value a, Value b2, unsigned rmi) {
  if (!arithRM(rmi))
    return a;
  if (widthOf(a) == 16 && widthOf(b2) == 16) {
    Value y = fpconv(64, b2);
    return canon(viaDouble(a, [&](Value x) {
      return kind == "add"   ? fadd(x, y)
             : kind == "sub" ? fsub(x, y)
             : kind == "mul" ? fmul(x, y)
                             : fdiv(x, y);
    }));
  }
  Value r = kind == "add"   ? fadd(a, b2)
            : kind == "sub" ? fsub(a, b2)
            : kind == "mul" ? fmul(a, b2)
                            : fdiv(a, b2);
  return canon(r);
}

Value SemBuilder::fsqrtR(Value a, unsigned rmi) {
  if (!arithRM(rmi))
    return a;
  return canon(viaDouble(a, [&](Value x) { return fsqrt(x); }));
}

Value SemBuilder::fmaR(Value a, Value b2, Value c, unsigned negP,
                       unsigned negC, unsigned rmi) {
  if (!arithRM(rmi))
    return a;
  a = negP ? fneg(a) : a;
  c = negC ? fneg(c) : c;
  if (widthOf(a) != 16)
    return canon(fma(a, b2, c));
  // Half: the product of two halves is exact in double; the sum is made
  // exact with TwoSum and rounded to odd, which then rounds correctly to
  // half (53 >= 11 + 2).
  Value p = fmul(fpconv(64, a), fpconv(64, b2));
  Value z = fpconv(64, c);
  Value s = fadd(p, z);
  Value bb = fsub(s, p);
  Value err = fadd(fsub(p, fsub(s, bb)), fsub(z, bb));
  Type f64 = b.getF64Type();
  Value errF = arith::BitcastOp::create(b, loc, f64, err);
  Value zero = arith::ConstantOp::create(b, loc, b.getF64FloatAttr(0.0));
  Value inexact = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::ONE,
                                        errF, zero);
  Value even = eq(slice(s, 0, 1), cst(0, 1));
  Value sameSign = eq(slice(s, 63, 1), slice(err, 63, 1));
  Value odd = select(sameSign, add(s, cst(1, 64)), sub(s, cst(1, 64)));
  Value r = select(and_(inexact, even), odd, s);
  return canon(fpconv(16, r));
}

/// minimumNumber/maximumNumber with -0 < +0.
static Value minMaxNum(SemBuilder &sb, OpBuilder &b, Location loc, Value a,
                       Value b2, bool isMax) {
  unsigned w = cast<IntegerType>(a.getType()).getWidth();
  Type ft = common::floatTypeOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  Value na = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, x, x);
  Value nb = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNO, y, y);
  // Ordered: a < b, or equal with a = -0 (min) / a = +0 (max).
  Value lt = arith::CmpFOp::create(b, loc,
                                   isMax ? arith::CmpFPredicate::OGT
                                         : arith::CmpFPredicate::OLT,
                                   x, y);
  Value eqv = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OEQ, x, y);
  Value signA = sb.slice(a, w - 1, 1);
  Value pickA = sb.or_(lt, sb.and_(eqv, isMax ? sb.not_(signA) : signA));
  Value r = sb.select(pickA, a, b2);
  r = sb.select(nb, a, r);
  r = sb.select(na, b2, r);
  return sb.select(sb.and_(na, nb), sb.canonNaN(w), r);
}

Value SemBuilder::fminR(Value a, Value b2) {
  if (!isFloatWidth(widthOf(a)) || widthOf(b2) != widthOf(a)) {
    fail("float operands must be 16, 32 or 64 bits");
    return a;
  }
  return minMaxNum(*this, b, loc, a, b2, false);
}
Value SemBuilder::fmaxR(Value a, Value b2) {
  if (!isFloatWidth(widthOf(a)) || widthOf(b2) != widthOf(a)) {
    fail("float operands must be 16, 32 or 64 bits");
    return a;
  }
  return minMaxNum(*this, b, loc, a, b2, true);
}
Value SemBuilder::fminmR(Value a, Value b2) {
  Value r = fminR(a, b2);
  return select(or_(isNaN(a), isNaN(b2)), canonNaN(widthOf(a)), r);
}
Value SemBuilder::fmaxmR(Value a, Value b2) {
  Value r = fmaxR(a, b2);
  return select(or_(isNaN(a), isNaN(b2)), canonNaN(widthOf(a)), r);
}

Value SemBuilder::fsgnj(unsigned kind, Value a, Value b2) {
  unsigned w = widthOf(a);
  Value sa = slice(a, w - 1, 1), sb2 = slice(b2, w - 1, 1);
  Value s = kind == 0 ? sb2 : kind == 1 ? not_(sb2) : xor_(sa, sb2);
  return concat(s, slice(a, 0, w - 1));
}

Value SemBuilder::fcmpR(llvm::StringRef pred, Value a, Value b2) {
  return b64(fcmp(pred, a, b2));
}

Value SemBuilder::fclass(Value a) {
  unsigned w = widthOf(a);
  unsigned e = w == 64 ? 11 : w == 32 ? 8 : 5;
  unsigned f = w - e - 1;
  Value sign = slice(a, w - 1, 1);
  Value exp = slice(a, f, e), frac = slice(a, 0, f);
  Value expZero = eq(exp, cst(0, e)), expOnes = eq(exp, cst(-1, e));
  Value fracZero = eq(frac, cst(0, f));
  Value quiet = slice(a, f - 1, 1);
  Value pos = not_(sign);
  Value isInf = and_(expOnes, fracZero);
  Value isNan = and_(expOnes, not_(fracZero));
  Value isZero = and_(expZero, fracZero);
  Value isSub = and_(expZero, not_(fracZero));
  Value isNorm = and_(not_(expZero), not_(expOnes));
  Value bits[10] = {and_(sign, isInf),  and_(sign, isNorm), and_(sign, isSub),
                    and_(sign, isZero), and_(pos, isZero),  and_(pos, isSub),
                    and_(pos, isNorm),  and_(pos, isInf),
                    and_(isNan, not_(quiet)), and_(isNan, quiet)};
  Value r = cst(0, 64);
  for (unsigned k = 0; k < 10; ++k)
    r = or_(r, shl(zext(64, bits[k]), cst(k, 64)));
  return r;
}

Value SemBuilder::fcvtI(unsigned w, unsigned isSigned, Value a, unsigned rmi) {
  if (widthOf(a) == 16)
    a = fpconv(32, a); // exact
  Value r = byMode(rmi, [&](unsigned m) {
    return fcvtInt(w, isSigned, coreMode(m), a);
  });
  llvm::APInt maxV = isSigned ? llvm::APInt::getSignedMaxValue(w)
                              : llvm::APInt::getMaxValue(w);
  return select(isNaN(a), cst(maxV), r);
}

Value SemBuilder::fcvtF(unsigned fw, unsigned isSigned, Value a,
                        unsigned rmi) {
  // Conversions that are always exact ignore the mode.
  unsigned iw = widthOf(a);
  unsigned mant = fw == 64 ? 53 : fw == 32 ? 24 : 11;
  bool exact = iw <= mant;
  if (!exact && rm(rmi) != unsigned(RoundingMode::RNE) &&
      rm(rmi) != unsigned(RoundingMode::Dyn)) {
    fail("integer to float conversion with a directed rounding mode is not "
         "modelled");
    return cst(0, fw);
  }
  if (fw == 16) {
    // Through double: a 32-bit integer is exact there, a 64-bit one may
    // round twice; refuse those.
    if (iw > 32) {
      fail("64-bit integer to half conversion is not modelled");
      return cst(0, 16);
    }
    return fpconv(16, itofp(64, isSigned, a));
  }
  return itofp(fw, isSigned, a);
}

Value SemBuilder::fcvtFF(unsigned fw, Value a, unsigned rmi) {
  unsigned w = widthOf(a);
  if (fw < w && rm(rmi) != unsigned(RoundingMode::RNE) &&
      rm(rmi) != unsigned(RoundingMode::Dyn)) {
    fail("narrowing FP conversion with a directed rounding mode is not "
         "modelled");
    return cst(0, fw);
  }
  return canon(fpconv(fw, a));
}

Value SemBuilder::froundR(Value a, unsigned rmi) {
  Value r = byMode(rmi, [&](unsigned m) { return frint(coreMode(m), a); });
  return canon(r);
}

Value SemBuilder::fli(unsigned i, unsigned w) {
  // The Zfa fli table (rs1 field): -1.0, min normal, 2^-16, 2^-15, 2^-8,
  // 2^-7, 0.0625, 0.125, 0.25, 0.3125, 0.375, 0.4375, 0.5, 0.625, 0.75,
  // 0.875, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3, 4, 8, 16, 128, 256, 2^15,
  // 2^16, inf, canonical NaN. MC gives the value index.
  unsigned k = unsigned(rawImm(i)) & 31;
  if (k == 1) { // the minimum normal of the format
    unsigned e = w == 64 ? 11 : w == 32 ? 8 : 5;
    return cst(llvm::APInt(w, 1ull << (w - e - 1)));
  }
  if (k == 30)
    return cst(llvm::APFloat::getInf(w == 64   ? llvm::APFloat::IEEEdouble()
                                     : w == 32 ? llvm::APFloat::IEEEsingle()
                                               : llvm::APFloat::IEEEhalf())
                   .bitcastToAPInt());
  if (k == 31)
    return canonNaN(w);
  static const double vals[] = {
      -1.0,   0, std::ldexp(1.0, -16), std::ldexp(1.0, -15),
      std::ldexp(1.0, -8), std::ldexp(1.0, -7), 0.0625, 0.125, 0.25, 0.3125,
      0.375,  0.4375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5, 1.75, 2.0,
      2.5,    3.0, 4.0, 8.0, 16.0, 128.0, 256.0, 32768.0, 65536.0};
  llvm::APFloat v(vals[k]);
  bool lost;
  v.convert(w == 64   ? llvm::APFloat::IEEEdouble()
            : w == 32 ? llvm::APFloat::IEEEsingle()
                      : llvm::APFloat::IEEEhalf(),
            llvm::APFloat::rmNearestTiesToEven, &lost);
  return cst(v.bitcastToAPInt());
}

Value SemBuilder::fcvtmod(Value a) {
  // fcvtmod.w.d: double -> int32 rounding toward zero, modulo 2^32;
  // NaN and infinities give 0. Computed exactly on the bit pattern.
  Value sign = slice(a, 63, 1);
  Value exp = zext(64, slice(a, 52, 11));
  Value mant = or_(zext(64, slice(a, 0, 52)), cst(int64_t(1) << 52, 64));
  // value = mant * 2^(exp - 1075)
  Value e = sub(exp, cst(1075, 64));
  Value negExp = slt(e, cst(0, 64));
  Value right = lshr(mant, neg(e));
  Value left = shl(mant, e); // counts >= 64 give 0
  Value mag = select(negExp, right, left);
  Value special = eq(exp, cst(2047, 64));
  Value v = select(sign, neg(mag), mag);
  v = select(special, cst(0, 64), v);
  return sext(64, trunc(32, v));
}
