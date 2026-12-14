//===- Vector.cpp - RVV 1.0 semantics --------------------------------------===//
//
// Vector instructions are lifted for the vtype the front end's dataflow
// finds at the instruction (SemBuilder::setVType: a vsetvli/vsetivli with
// an immediate vtype reaches it on every path). SEW and LMUL are then
// constants; vl stays the dynamic state value. VLEN is 128 (kVlen).
//
// - Agnostic elements are overwritten with ones (an allowed choice, and
//   QEMU's with rvv_ta_all_1s / rvv_ma_all_1s): the tail (elements past vl,
//   up to the end of the register group) when vtype.vta is set, masked-off
//   elements when vtype.vma is set, and the tail of a mask destination
//   always. Undisturbed elements keep the old value; vstart is assumed 0.
//   With vl = 0 (vstart >= vl) no destination element changes, tail
//   included.
// - Encodings that are reserved for the vtype (misaligned register groups,
//   a masked destination v0, forbidden overlaps, EEW/EMUL out of range)
//   fail as "illegal instruction", with the checks QEMU applies.
// - Loads read every element below VLMAX and select the active ones: like
//   x86 masked loads, fault suppression for inactive elements is not
//   modelled. Fault-only-first loads are lifted as plain loads (exact when
//   no element faults).
// - Not modelled: vsetvl (a vtype in a register), fixed-point and saturating arithmetic, FP arithmetic, vcompress, viota,
//   vmsbf/vmsif/vmsof, add-with-carry.
//
// Reference: The RISC-V Vector Extension 1.0; QEMU target/riscv
// (trans_rvv.c.inc) for the reserved-encoding checks.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/RISCV/SemBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Regex.h"

#include <functional>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::rv;
using llvm::StringRef;

std::optional<VType> kraftwerk::rv::decodeVType(uint64_t vt) {
  if (vt >> 8) // reserved bits, vill
    return std::nullopt;
  unsigned vlmul = vt & 7, vsew = (vt >> 3) & 7;
  if (vsew > 3 || vlmul == 4)
    return std::nullopt;
  VType t;
  t.sew = 8u << vsew;
  t.lmul = vlmul < 4 ? int(vlmul) : int(vlmul) - 8;
  t.ta = (vt >> 6) & 1;
  t.ma = (vt >> 7) & 1;
  // Fractional LMUL: SEW <= ELEN * LMUL (ELEN = 64).
  if (t.lmul < 0 && t.sew > (64u >> -t.lmul))
    return std::nullopt;
  return t;
}

namespace kraftwerk::rv {

class VecLifter {
public:
  explicit VecLifter(SemBuilder &s) : s(s) {}
  void run();

private:
  using Value = mlir::Value;
  using ElemFn = llvm::function_ref<Value(unsigned)>;

  SemBuilder &s;
  VType t;
  unsigned vlmax = 0;

  //===--- Operands ----------------------------------------------------===//
  unsigned numOps() const { return s.inst->getNumOperands(); }
  int vreg(unsigned i) {
    RegRef r = s.regOf(i);
    if (r.kind != RegRef::V) {
      s.fail("operand is not a vector register");
      return 0;
    }
    return int(r.idx);
  }
  /// Operand i is the mask v0 (v0.t); NoRegister or absent: unmasked.
  bool masked(unsigned i) {
    if (i >= numOps() || !s.inst->getOperand(i).isReg())
      return false;
    return s.inst->getOperand(i).getReg() != 0;
  }
  bool isImm(unsigned i) { return s.mcop(i).isImm(); }
  /// A scalar operand (x register, immediate, f register) at `w` bits:
  /// x registers truncated or sign-extended from XLEN, immediates as
  /// decoded (sign-extended), f registers NaN-unboxed.
  Value scalar(unsigned i, unsigned w) {
    const llvm::MCOperand &o = s.mcop(i);
    if (o.isImm())
      return s.cst(o.getImm(), w);
    RegRef r = s.regOf(i);
    if (r.kind == RegRef::F)
      return unbox(s.state.f[r.idx], w);
    Value v = s.xop(i);
    return s.widthOf(v) >= w ? s.trunc(w, v) : s.sext(w, v);
  }
  /// The unsigned scalar at 64 bits (offsets, indices).
  Value uscalar(unsigned i) {
    if (isImm(i))
      return s.cst(s.rawImm(i), 64);
    return s.zext(64, s.xop(i));
  }
  Value unbox(Value f, unsigned w) {
    if (w == 64)
      return f;
    Value hi = s.slice(f, w, 64 - w);
    return s.select(s.eq(hi, s.cst(-1, 64 - w)), s.trunc(w, f),
                    s.canonNaN(w));
  }
  Value box(Value v) {
    unsigned w = s.widthOf(v);
    if (w == 64)
      return v;
    return s.concat(s.cst(-1, 64 - w), v);
  }

  //===--- Registers and elements --------------------------------------===//
  static unsigned regsOf(int emul) { return emul <= 0 ? 1u : 1u << emul; }
  /// Element i of the group at v`reg` (input state), `eew` bits.
  Value elem(int reg, unsigned eew, unsigned i) {
    unsigned bit = i * eew;
    unsigned r = unsigned(reg) + bit / kVlen;
    if (r >= kNumVRegs) {
      s.fail("vector register group out of range");
      return s.cst(0, eew);
    }
    return s.slice(s.state.v[r], bit % kVlen, eew);
  }
  /// Bits [off, off + w) of `v` when the slices and concats that build `v`
  /// have them as one value, else null.
  Value partOf(Value v, unsigned off, unsigned w) {
    for (unsigned depth = 0; depth < 16; ++depth) {
      if (off == 0 && s.widthOf(v) == w)
        return v;
      Operation *op = v.getDefiningOp();
      if (auto sl = dyn_cast_or_null<mach::SliceOp>(op)) {
        off += sl.getOffset();
        v = sl.getInput();
        continue;
      }
      auto cc = dyn_cast_or_null<mach::ConcatOp>(op);
      if (!cc)
        return {};
      unsigned at = 0;
      Value in;
      for (Value p : cc.getParts()) {
        unsigned pw = s.widthOf(p);
        if (off >= at && off + w <= at + pw) {
          in = p;
          off -= at;
          break;
        }
        at += pw;
      }
      if (!in)
        return {};
      v = in;
    }
    return {};
  }
  /// Element i for a consumer that uses it only while i < vl: an element
  /// an earlier instruction wrote as `select(i < vl, x, tail)` (same vl)
  /// is x. Keeps the old register contents (the tail when vl = 0) out of
  /// the body's data flow.
  Value bodyElem(int reg, unsigned eew, unsigned i) {
    Value e = elem(reg, eew, i);
    unsigned bit = i * eew, r = unsigned(reg) + bit / kVlen;
    if (r >= kNumVRegs)
      return e;
    if (Value p = partOf(s.state.v[r], bit % kVlen, eew))
      if (auto sel = p.getDefiningOp<arith::SelectOp>())
        if (auto c = sel.getCondition().getDefiningOp<arith::CmpIOp>())
          if (c.getPredicate() == arith::CmpIPredicate::ult &&
              c.getRhs() == vl() && common::constValue(c.getLhs()) == i)
            return sel.getTrueValue();
    return e;
  }
  /// The first `n` elements of a group as one integer (element 0 low).
  Value group(int reg, unsigned eew, unsigned n) {
    llvm::SmallVector<Value> parts;
    unsigned bits = n * eew;
    for (unsigned r = 0; bits; ++r) {
      unsigned w = std::min(bits, kVlen);
      parts.push_back(w == kVlen ? s.state.v[reg + r]
                                 : s.trunc(w, s.state.v[reg + r]));
      bits -= w;
    }
    return s.concatParts(parts);
  }
  /// Writes `regs` registers from `v` (regs * VLEN bits).
  void setRegs(int reg, unsigned regs, Value v) {
    for (unsigned r = 0; r < regs; ++r)
      s.next.v[reg + r] = s.slice(v, r * kVlen, kVlen);
  }
  Value vl() { return s.state.vl; }
  /// Bit i of v0 for a consumer that uses it only while i < vl (peeled
  /// like bodyElem).
  Value maskBit(unsigned i) { return bodyElem(0, 1, i); }
  Value active(unsigned i, bool m) {
    Value c = s.ult(s.cst(i, 64), vl());
    return m ? s.and_(c, maskBit(i)) : c;
  }
  /// Bits [0, n) set, at 128 bits (n dynamic, any value).
  Value lowMask(Value n) {
    Value one = s.cst(1, 128);
    return s.sub(s.shl(one, s.zext(128, n)), one);
  }

  /// Writes the destination group v`vd` of `eew`-bit elements (EMUL `emul`):
  /// element i < vl is `fn(i)` if active, masked-off elements and the tail
  /// as the policies say. `keep(i)` (i1): body elements the instruction
  /// leaves alone whatever the mask (vslideup below the offset).
  void write(int vd, unsigned eew, int emul, bool m, ElemFn fn,
             ElemFn keep = nullptr) {
    unsigned regs = regsOf(emul);
    unsigned total = regs * kVlen / eew;
    if (unsigned(vd) + regs > kNumVRegs)
      return s.fail("vector register group out of range");
    llvm::SmallVector<Value> parts;
    Value ones = s.cst(-1, eew);
    for (unsigned i = 0; i < total; ++i) {
      // (vl = 0 changes nothing: only the tail needs the test, body
      // elements imply vl > 0.)
      Value old = elem(vd, eew, i);
      Value tail = t.ta ? s.select(vlZero(), old, ones) : old;
      if (i >= vlmax) {
        parts.push_back(tail);
        continue;
      }
      Value v = fn(i);
      if (m)
        v = s.select(maskBit(i), v, t.ma ? ones : bodyElem(vd, eew, i));
      if (keep)
        v = s.select(keep(i), bodyElem(vd, eew, i), v);
      parts.push_back(s.select(s.ult(s.cst(i, 64), vl()), v, tail));
    }
    if (!s.err.empty())
      return;
    setRegs(vd, regs, s.concatParts(parts));
  }
  Value vlZero() { return s.eq(vl(), s.cst(0, 64)); }
  /// Writes mask register v`vd`: bit i < vl is `fn(i)` (i1) if active,
  /// masked-off bits stay (or are ones under vma), the tail (bits from vl
  /// on) is ones. Bit by bit, as `select(i < vl, ...)` (see bodyElem).
  void writeMask(int vd, bool m, ElemFn fn) {
    llvm::SmallVector<Value> bits;
    Value one = s.cst(1, 1);
    for (unsigned i = 0; i < vlmax; ++i) {
      Value old = s.slice(s.state.v[vd], i, 1);
      Value v = fn(i);
      if (m)
        v = s.select(maskBit(i), v, t.ma ? one : bodyElem(vd, 1, i));
      bits.push_back(s.select(s.ult(s.cst(i, 64), vl()), v,
                              s.select(vlZero(), old, one)));
    }
    if (vlmax < kVlen) {
      unsigned rest = kVlen - vlmax;
      bits.push_back(s.select(vlZero(), s.slice(s.state.v[vd], vlmax, rest),
                              s.cst(-1, rest)));
    }
    if (!s.err.empty())
      return;
    s.next.v[vd] = s.concatParts(bits);
  }

  //===--- Reserved-encoding checks (QEMU's) ---------------------------===//
  bool ok = true;
  void need(bool c, const char *why) {
    if (!c && ok) {
      ok = false;
      s.fail(llvm::Twine("illegal instruction: ") + why);
    }
  }
  static bool aligned(int v, int lmul) {
    return lmul <= 0 || v % (1 << lmul) == 0;
  }
  static bool overlapped(int a, int asz, int b, int bsz) {
    return std::max(a, b) < std::min(a + asz, b + bsz);
  }
  static bool noOverlap(int dst, int dl, int src, int sl) {
    int dsz = dl <= 0 ? 1 : 1 << dl, ssz = sl <= 0 ? 1 : 1 << sl;
    if (dsz > ssz && dst < src && sl >= 0 &&
        overlapped(dst, dsz, src, ssz) &&
        !overlapped(dst, dsz, src + ssz, ssz))
      return true;
    return !overlapped(dst, dsz, src, ssz);
  }
  void align(int v, int lmul) { need(aligned(v, lmul), "misaligned group"); }
  /// The instruction reads v0 as a mask (EEW 1): no other source may
  /// overlap v0 (one register, one EEW per instruction).
  bool mk = false;
  void src(int v, int lmul) {
    align(v, lmul);
    if (mk)
      need(!overlapped(v, int(regsOf(lmul)), 0, 1), "source overlaps v0.t");
  }
  void vmOk(bool m, int vd) { need(!m || vd != 0, "masked destination v0"); }
  void noOver(int dst, int dl, int src, int sl) {
    need(noOverlap(dst, dl, src, sl), "overlapping groups");
  }
  /// Two sources of different EEW (EMULs `al`, `bl`) must not overlap.
  void diffEew(int a, int al, int b, int bl) {
    need(!overlapped(a, int(regsOf(al)), b, int(regsOf(bl))),
         "sources of different EEW overlap");
  }
  void checkSS(int vd, int vs, bool m) {
    vmOk(m, vd);
    align(vd, t.lmul);
    src(vs, t.lmul);
  }
  void checkMS(int vd, int vs) {
    src(vs, t.lmul);
    if (vd != vs)
      noOver(vd, 0, vs, t.lmul);
  }
  void wideCommon(int vd, bool m) {
    need(t.lmul <= 2 && t.sew < 64, "widening needs SEW < 64, LMUL < 8");
    align(vd, t.lmul + 1);
    vmOk(m, vd);
  }
  void checkDS(int vd, int vs, bool m) {
    wideCommon(vd, m);
    src(vs, t.lmul);
    noOver(vd, t.lmul + 1, vs, t.lmul);
  }
  void checkSD(int vd, int vs, bool m) {
    need(t.lmul <= 2 && t.sew < 64, "narrowing needs SEW < 64, LMUL < 8");
    src(vs, t.lmul + 1);
    align(vd, t.lmul);
    vmOk(m, vd);
    if (vd != vs)
      noOver(vd, t.lmul, vs, t.lmul + 1);
  }
  void fpSew() { need(t.sew >= 16, "no FP at SEW 8"); }

  //===--- Families ----------------------------------------------------===//
  void vset();
  bool wholeRegister(StringRef name);
  void intBinary(StringRef base, StringRef form);
  void widening(StringRef base, StringRef form);
  void narrowing(StringRef base, StringRef form);
  void compare(StringRef base, StringRef form);
  void fcompare(StringRef base, StringRef form);
  void macc(StringRef base, StringRef form);
  void wmacc(StringRef base, StringRef form);
  void slide(StringRef base, StringRef form);
  void gather(StringRef form);
  void reduction(StringRef base);
  void extend(StringRef base, unsigned log2div);
  void maskLogical(StringRef base);
  void fpBinary(StringRef base, StringRef form);
  void fpMacc(StringRef base, StringRef form);
  void fpUnary(StringRef base);
  void fpWidening(StringRef base, StringRef form);
  void fpConvert(StringRef name);
  /// 2*SEW float -> SEW float rounded to odd (vfncvt.rod).
  Value roundToOdd(unsigned w, Value a);
  void memory(StringRef name);
};

} // namespace kraftwerk::rv

void SemBuilder::vec() { VecLifter(*this).run(); }

void VecLifter::vset() {
  bool immAvl = s.dec.opcodeName(s.inst->getOpcode()) == "VSETIVLI";
  uint64_t vt = uint64_t(s.rawImm(2));
  if ((vt >> 8) == 1) // Zvfbfa/Zvfofp8min's altfmt: not RVV 1.0
    return s.fail("vtype altfmt not modelled");
  auto ty = decodeVType(vt);
  if (!ty) {
    s.next.vtype = s.cst(int64_t(1ull << (s.xlen32 ? 31 : 63)), 64);
    s.next.vl = s.cst(0, 64);
    s.setOp(0, s.cst(0, 64));
    return;
  }
  Value max = s.cst(ty->vlmax(), 64);
  Value nvl;
  if (immAvl)
    nvl = s.cst(std::min<uint64_t>(uint64_t(s.rawImm(1)), ty->vlmax()), 64);
  else if (!s.isZero(1))
    nvl = s.umin(s.zext(64, s.xop(1)), max);
  else if (!s.isZero(0))
    nvl = max;
  else if (auto in = s.knownVType ? decodeVType(*s.knownVType)
                                   : std::optional<VType>();
           in && in->vlmax() <= ty->vlmax())
    nvl = s.state.vl; // keep vl (vl <= the old VLMAX <= the new one)
  else
    nvl = s.umin(s.state.vl, max); // keep vl
  s.next.vl = nvl;
  s.next.vtype = s.cst(int64_t(vt), 64);
  s.setOp(0, nvl);
}

/// Whole-register loads, stores and moves: independent of vtype.
bool VecLifter::wholeRegister(StringRef name) {
  unsigned n = 0;
  if (name.starts_with("VMV") && name.ends_with("R_V") &&
      !name.substr(3, 1).getAsInteger(10, n)) {
    RegRef d = s.regOf(0), src = s.regOf(1);
    if (d.kind != RegRef::V || src.kind != RegRef::V)
      return true;
    for (unsigned r = 0; r < d.regs; ++r)
      s.next.v[d.idx + r] = s.state.v[src.idx + r];
    return true;
  }
  bool load = name.starts_with("VL") && name.contains("RE") &&
              name.ends_with("_V") && name.size() > 2 && isdigit(name[2]);
  bool store = name.starts_with("VS") && name.ends_with("R_V") &&
               name.size() == 6 && isdigit(name[2]);
  if (!load && !store)
    return false;
  RegRef d = s.regOf(0);
  if (d.kind != RegRef::V)
    return true;
  Value a = s.op(1);
  if (load) {
    Value v = s.load(kVlen * d.regs, a);
    setRegs(int(d.idx), d.regs, v);
  } else {
    llvm::SmallVector<Value> parts;
    for (unsigned r = 0; r < d.regs; ++r)
      parts.push_back(s.state.v[d.idx + r]);
    s.store(a, s.concatParts(parts));
  }
  return true;
}

void VecLifter::run() {
  StringRef name = s.dec.opcodeName(s.inst->getOpcode());
  if (name == "VSETVLI" || name == "VSETIVLI")
    return vset();
  if (wholeRegister(name))
    return;
  if (!s.knownVType)
    return s.fail("vtype unknown here (no vsetvli with an immediate "
                  "reaches the instruction on every path)");
  auto ty = decodeVType(*s.knownVType);
  if (!ty)
    return s.fail("illegal instruction: vill is set");
  t = *ty;
  vlmax = t.vlmax();

  auto [base, form] = name.rsplit('_');
  // Scalar moves.
  if (name == "VMV_X_S") {
    Value e = elem(vreg(1), t.sew, 0);
    unsigned xl = s.xlen32 ? 32 : 64;
    s.setOp(0, s.sext(64, t.sew > xl ? s.trunc(xl, e) : e));
    return;
  }
  if (name == "VMV_S_X" || name == "VFMV_S_F") {
    if (name == "VFMV_S_F")
      fpSew();
    int vd = vreg(0);
    if (!ok)
      return;
    Value x = scalar(2, t.sew);
    Value old = s.state.v[vd];
    Value nv = s.insertBits(x, t.ta ? s.cst(-1, 128) : old, 0);
    s.next.v[vd] = s.select(s.ne(vl(), s.cst(0, 64)), nv, old);
    return;
  }
  if (name == "VFMV_F_S") {
    fpSew();
    if (!ok)
      return;
    RegRef f = s.regOf(0);
    s.next.f[f.idx] = box(elem(vreg(1), t.sew, 0));
    return;
  }
  // Moves and merges (vmerge always reads v0).
  if (base == "VMV_V" || base == "VFMV_V") {
    if (base == "VFMV_V")
      fpSew();
    int vd = vreg(0);
    align(vd, t.lmul);
    bool vv = form == "V";
    int vs = vv ? vreg(1) : 0;
    if (vv)
      src(vs, t.lmul);
    if (!ok)
      return;
    Value x = vv ? Value() : scalar(1, t.sew);
    return write(vd, t.sew, t.lmul, false, [&](unsigned i) {
      return vv ? bodyElem(vs, t.sew, i) : x;
    });
  }
  if (base == "VMERGE" || base == "VFMERGE") {
    if (base == "VFMERGE")
      fpSew();
    int vd = vreg(0), vs2 = vreg(1);
    bool vv = form == "VVM";
    int vs1 = vv ? vreg(2) : 0;
    mk = true;
    vmOk(true, vd);
    align(vd, t.lmul);
    src(vs2, t.lmul);
    if (vv)
      src(vs1, t.lmul);
    if (!ok)
      return;
    Value x = vv ? Value() : scalar(2, t.sew);
    return write(vd, t.sew, t.lmul, false, [&](unsigned i) {
      return s.select(maskBit(i), vv ? bodyElem(vs1, t.sew, i) : x,
                      bodyElem(vs2, t.sew, i));
    });
  }
  if (name == "VID_V") {
    int vd = vreg(0);
    bool m = masked(1);
    mk = m;
    align(vd, t.lmul);
    vmOk(m, vd);
    if (!ok)
      return;
    return write(vd, t.sew, t.lmul, m,
                 [&](unsigned i) { return s.cst(i, t.sew); });
  }
  if (name == "VCPOP_M" || name == "VFIRST_M") {
    Value bits = s.and_(s.state.v[vreg(1)], lowMask(vl()));
    if (masked(2))
      bits = s.and_(bits, s.state.v[0]);
    Value r;
    if (name == "VCPOP_M") {
      r = s.trunc(64, s.ctpop(bits));
    } else {
      r = s.select(s.eq(bits, s.cst(0, 128)), s.cst(-1, 64),
                   s.trunc(64, s.cttz(bits)));
    }
    s.setOp(0, r);
    return;
  }
  if (form == "MM")
    return maskLogical(base);
  if (form == "VS")
    return reduction(base);
  if (form == "VF2" || form == "VF4" || form == "VF8")
    return extend(base, form == "VF2" ? 1 : form == "VF4" ? 2 : 3);
  static const llvm::Regex memRe(
      "^V(LM|SM|[LS](E|SE|UXEI|OXEI|SEG[2-8]E|SSEG[2-8]E|[UO]XSEG[2-8]EI)"
      "(8|16|32|64)(FF)?)_V$");
  if (memRe.match(name))
    return memory(name);
  if (base.starts_with("VMF"))
    return fcompare(base, form);
  if (name.starts_with("VFCVT_") || name.starts_with("VFWCVT_") ||
      name.starts_with("VFNCVT_"))
    return fpConvert(name);
  if (base == "VFSQRT" || base == "VFCLASS")
    return fpUnary(base);
  if (base == "VFMACC" || base == "VFNMACC" || base == "VFMSAC" ||
      base == "VFNMSAC" || base == "VFMADD" || base == "VFNMADD" ||
      base == "VFMSUB" || base == "VFNMSUB" || base.starts_with("VFWMACC") ||
      base.starts_with("VFWNMACC") || base.starts_with("VFWMSAC") ||
      base.starts_with("VFWNMSAC"))
    return fpMacc(base, form);
  if (base.starts_with("VFW"))
    return fpWidening(base, form);
  if (base.starts_with("VF") && !base.starts_with("VFSLIDE"))
    return fpBinary(base, form);
  if (base.starts_with("VMS"))
    return compare(base, form);
  if (base == "VMACC" || base == "VNMSAC" || base == "VMADD" ||
      base == "VNMSUB")
    return macc(base, form);
  if (base.starts_with("VWMACC"))
    return wmacc(base, form);
  if (base.starts_with("VW"))
    return widening(base, form);
  if (base == "VNSRL" || base == "VNSRA")
    return narrowing(base, form);
  if (base.starts_with("VSLIDE") || base.starts_with("VFSLIDE"))
    return slide(base, form);
  if (base == "VRGATHER")
    return gather(form);
  return intBinary(base, form);
}

void VecLifter::intBinary(StringRef base, StringRef form) {
  unsigned w = t.sew;
  using Fn = std::function<Value(Value, Value)>;
  auto sh = [&](Value c) { return s.and_(c, s.cst(w - 1, w)); };
  Fn fn = llvm::StringSwitch<Fn>(base)
              .Case("VADD", [&](Value a, Value b) { return s.add(a, b); })
              .Case("VSUB", [&](Value a, Value b) { return s.sub(a, b); })
              .Case("VRSUB", [&](Value a, Value b) { return s.sub(b, a); })
              .Case("VAND", [&](Value a, Value b) { return s.and_(a, b); })
              .Case("VOR", [&](Value a, Value b) { return s.or_(a, b); })
              .Case("VXOR", [&](Value a, Value b) { return s.xor_(a, b); })
              .Case("VSLL", [&](Value a, Value b) { return s.shl(a, sh(b)); })
              .Case("VSRL", [&](Value a, Value b) { return s.lshr(a, sh(b)); })
              .Case("VSRA", [&](Value a, Value b) { return s.ashr(a, sh(b)); })
              .Case("VMINU", [&](Value a, Value b) { return s.umin(a, b); })
              .Case("VMIN", [&](Value a, Value b) { return s.smin(a, b); })
              .Case("VMAXU", [&](Value a, Value b) { return s.umax(a, b); })
              .Case("VMAX", [&](Value a, Value b) { return s.smax(a, b); })
              .Case("VMUL", [&](Value a, Value b) { return s.mul(a, b); })
              .Case("VMULH", [&](Value a, Value b) { return s.smulhi(a, b); })
              .Case("VMULHU", [&](Value a, Value b) { return s.umulhi(a, b); })
              .Case("VMULHSU",
                    [&](Value a, Value b) { return s.mulhsu(a, b); })
              .Case("VDIVU", [&](Value a, Value b) { return s.divuR(a, b); })
              .Case("VDIV", [&](Value a, Value b) { return s.divR(a, b); })
              .Case("VREMU", [&](Value a, Value b) { return s.remuR(a, b); })
              .Case("VREM", [&](Value a, Value b) { return s.remR(a, b); })
              .Default(nullptr);
  if (!fn)
    return s.fail("vector instruction not modelled");
  int vd = vreg(0), vs2 = vreg(1);
  bool vv = form == "VV";
  int vs1 = vv ? vreg(2) : 0;
  bool m = masked(3);
  mk = m;
  checkSS(vd, vs2, m);
  if (vv)
    src(vs1, t.lmul);
  if (!ok)
    return;
  Value x = vv ? Value() : scalar(2, w);
  write(vd, w, t.lmul, m, [&](unsigned i) {
    return fn(bodyElem(vs2, w, i), vv ? bodyElem(vs1, w, i) : x);
  });
}

void VecLifter::widening(StringRef base, StringRef form) {
  unsigned w = t.sew, w2 = 2 * w;
  bool wide2 = form.starts_with("W"); // vs2 is already 2*SEW
  bool vec1 = form.ends_with("V");
  int vd = vreg(0), vs2 = vreg(1);
  int vs1 = vec1 ? vreg(2) : 0;
  bool m = masked(3);
  mk = m;
  // vwadd(u), vwsub(u), vwmul(u), vwmulsu.
  bool isSigned = !base.ends_with("U") || base == "VWMULSU";
  bool mulSU = base == "VWMULSU";
  if (wide2) {
    wideCommon(vd, m);
    src(vs2, t.lmul + 1);
    if (vec1) {
      src(vs1, t.lmul);
      noOver(vd, t.lmul + 1, vs1, t.lmul);
      diffEew(vs2, t.lmul + 1, vs1, t.lmul);
    }
  } else {
    checkDS(vd, vs2, m);
    if (vec1) {
      src(vs1, t.lmul);
      noOver(vd, t.lmul + 1, vs1, t.lmul);
    }
  }
  if (!ok)
    return;
  auto ext = [&](Value v, bool sgn) {
    return sgn ? s.sext(w2, v) : s.zext(w2, v);
  };
  // The narrow second operand: signed except for the U forms and vwmulsu.
  bool sgn1 = isSigned && !mulSU;
  Value x = vec1 ? Value() : ext(scalar(2, w), sgn1);
  StringRef op = base.drop_front(2); // ADD, ADDU, SUB, SUBU, MUL, MULU, MULSU
  if (!op.starts_with("ADD") && !op.starts_with("SUB") &&
      !op.starts_with("MUL"))
    return s.fail("vector instruction not modelled");
  write(vd, w2, t.lmul + 1, m, [&](unsigned i) {
    Value a = wide2 ? bodyElem(vs2, w2, i) : ext(bodyElem(vs2, w, i), isSigned);
    Value b = vec1 ? ext(bodyElem(vs1, w, i), sgn1) : x;
    if (op.starts_with("ADD"))
      return s.add(a, b);
    if (op.starts_with("SUB"))
      return s.sub(a, b);
    return s.mul(a, b);
  });
}

void VecLifter::wmacc(StringRef base, StringRef form) {
  // vwmacc(u/su/us) vd, vs1|rs1, vs2: vd(2*SEW) += vs1 * vs2.
  unsigned w = t.sew, w2 = 2 * w;
  bool vv = form == "VV";
  int vd = vreg(0);
  int vs1 = vv ? vreg(2) : 0, vs2 = vreg(3);
  bool m = masked(4);
  mk = m;
  checkDS(vd, vs2, m);
  diffEew(vd, t.lmul + 1, vs2, t.lmul); // vd is the 2*SEW accumulator
  if (vv) {
    src(vs1, t.lmul);
    noOver(vd, t.lmul + 1, vs1, t.lmul);
    diffEew(vd, t.lmul + 1, vs1, t.lmul);
  }
  if (!ok)
    return;
  bool s1 = base == "VWMACC" || base == "VWMACCSU";
  bool s2 = base == "VWMACC" || base == "VWMACCUS";
  auto ext = [&](Value v, bool sgn) {
    return sgn ? s.sext(w2, v) : s.zext(w2, v);
  };
  Value x = vv ? Value() : ext(scalar(2, w), s1);
  write(vd, w2, t.lmul + 1, m, [&](unsigned i) {
    Value a = vv ? ext(bodyElem(vs1, w, i), s1) : x;
    return s.add(bodyElem(vd, w2, i), s.mul(a, ext(bodyElem(vs2, w, i), s2)));
  });
}

void VecLifter::narrowing(StringRef base, StringRef form) {
  unsigned w = t.sew, w2 = 2 * w;
  int vd = vreg(0), vs2 = vreg(1);
  bool vv = form == "WV";
  int vs1 = vv ? vreg(2) : 0;
  bool m = masked(3);
  mk = m;
  checkSD(vd, vs2, m);
  if (vv) {
    src(vs1, t.lmul);
    diffEew(vs2, t.lmul + 1, vs1, t.lmul);
  }
  if (!ok)
    return;
  Value x = vv ? Value() : scalar(2, w2);
  write(vd, w, t.lmul, m, [&](unsigned i) {
    Value c = vv ? s.zext(w2, bodyElem(vs1, w, i)) : x;
    c = s.and_(c, s.cst(w2 - 1, w2));
    Value a = bodyElem(vs2, w2, i);
    return s.trunc(w, base == "VNSRL" ? s.lshr(a, c) : s.ashr(a, c));
  });
}

void VecLifter::compare(StringRef base, StringRef form) {
  unsigned w = t.sew;
  int vd = vreg(0), vs2 = vreg(1);
  bool vv = form == "VV";
  int vs1 = vv ? vreg(2) : 0;
  bool m = masked(3);
  // (QEMU allows compare sources to overlap v0.t.)
  checkMS(vd, vs2);
  if (vv) {
    src(vs1, t.lmul);
    if (vd != vs1)
      noOver(vd, 0, vs1, t.lmul);
  }
  StringRef p = base.drop_front(3); // EQ NE LTU LT LEU LE GTU GT
  if (!llvm::is_contained({"EQ", "NE", "LTU", "LT", "LEU", "LE", "GTU", "GT"},
                          p))
    return s.fail("vector instruction not modelled");
  if (!ok)
    return;
  Value x = vv ? Value() : scalar(2, w);
  writeMask(vd, m, [&](unsigned i) {
    Value a = bodyElem(vs2, w, i), b = vv ? bodyElem(vs1, w, i) : x;
    if (p == "EQ")
      return s.eq(a, b);
    if (p == "NE")
      return s.ne(a, b);
    if (p == "LTU")
      return s.ult(a, b);
    if (p == "LT")
      return s.slt(a, b);
    if (p == "LEU")
      return s.not_(s.ult(b, a));
    if (p == "LE")
      return s.not_(s.slt(b, a));
    if (p == "GTU")
      return s.ult(b, a);
    return s.slt(b, a);
  });
}

void VecLifter::fcompare(StringRef base, StringRef form) {
  unsigned w = t.sew;
  int vd = vreg(0), vs2 = vreg(1);
  bool vv = form == "VV";
  int vs1 = vv ? vreg(2) : 0;
  bool m = masked(3);
  // (QEMU allows compare sources to overlap v0.t.)
  fpSew();
  checkMS(vd, vs2);
  if (vv) {
    src(vs1, t.lmul);
    if (vd != vs1)
      noOver(vd, 0, vs1, t.lmul);
  }
  StringRef pred = llvm::StringSwitch<StringRef>(base)
                       .Case("VMFEQ", "oeq")
                       .Case("VMFNE", "une")
                       .Case("VMFLT", "olt")
                       .Case("VMFLE", "ole")
                       .Case("VMFGT", "ogt")
                       .Case("VMFGE", "oge")
                       .Default("");
  if (pred.empty())
    return s.fail("vector instruction not modelled");
  if (!ok)
    return;
  Value x = vv ? Value() : scalar(2, w);
  writeMask(vd, m, [&](unsigned i) {
    return s.fcmp(pred, bodyElem(vs2, w, i), vv ? bodyElem(vs1, w, i) : x);
  });
}

void VecLifter::macc(StringRef base, StringRef form) {
  // vmacc vd, vs1|rs1, vs2: MC operands vd, vd (tied), vs1|rs1, vs2, vm.
  unsigned w = t.sew;
  bool vv = form == "VV";
  int vd = vreg(0);
  int vs1 = vv ? vreg(2) : 0, vs2 = vreg(3);
  bool m = masked(4);
  mk = m;
  checkSS(vd, vs2, m);
  if (vv)
    src(vs1, t.lmul);
  if (!ok)
    return;
  Value x = vv ? Value() : scalar(2, w);
  write(vd, w, t.lmul, m, [&](unsigned i) {
    Value a = vv ? bodyElem(vs1, w, i) : x, d = bodyElem(vd, w, i),
          b = bodyElem(vs2, w, i);
    if (base == "VMACC")
      return s.add(s.mul(a, b), d);
    if (base == "VNMSAC")
      return s.sub(d, s.mul(a, b));
    if (base == "VMADD")
      return s.add(s.mul(a, d), b);
    return s.sub(b, s.mul(a, d)); // VNMSUB
  });
}

void VecLifter::slide(StringRef base, StringRef form) {
  unsigned w = t.sew;
  int vd = vreg(0), vs2 = vreg(1);
  bool m = masked(3);
  mk = m;
  bool up = base == "VSLIDEUP" || base == "VSLIDE1UP";
  bool one = base.starts_with("VSLIDE1");
  if (base.starts_with("VFSLIDE")) {
    fpSew();
    up = base == "VFSLIDE1UP";
    one = true;
  }
  src(vs2, t.lmul);
  align(vd, t.lmul);
  vmOk(m, vd);
  if (up)
    need(!overlapped(vd, int(regsOf(t.lmul)), vs2, int(regsOf(t.lmul))),
         "overlapping groups");
  if (!ok)
    return;
  if (one) {
    Value x = scalar(2, w);
    Value last = s.sub(vl(), s.cst(1, 64));
    return write(vd, w, t.lmul, m, [&](unsigned i) -> Value {
      if (up)
        return i == 0 ? x : elem(vs2, w, i - 1);
      if (i + 1 >= vlmax)
        return x;
      return s.select(s.eq(s.cst(i, 64), last), x, elem(vs2, w, i + 1));
    });
  }
  Value off = uscalar(2);
  if (auto c = common::constValue(off)) {
    uint64_t k = *c;
    if (up)
      return write(
          vd, w, t.lmul, m,
          [&](unsigned i) {
            return i >= k ? elem(vs2, w, unsigned(i - k)) : elem(vd, w, i);
          },
          [&](unsigned i) { return s.cst(i < k ? 1 : 0, 1); });
    return write(vd, w, t.lmul, m, [&](unsigned i) -> Value {
      return k < vlmax && i + k < vlmax ? elem(vs2, w, unsigned(i + k))
                                        : s.cst(0, w);
    });
  }
  // A dynamic offset: shift the whole group (element 0 low).
  unsigned gw = std::max(vlmax * w, 128u);
  Value g = s.zext(gw, group(vs2, w, vlmax));
  Value amt = s.select(s.ult(off, s.cst(vlmax, 64)),
                       s.mul(off, s.cst(w, 64)), s.cst(gw, 64));
  amt = s.zext(gw, amt);
  Value sh = up ? s.shl(g, amt) : s.lshr(g, amt);
  if (up)
    return write(
        vd, w, t.lmul, m, [&](unsigned i) { return s.slice(sh, i * w, w); },
        [&](unsigned i) { return s.ult(s.cst(i, 64), off); });
  write(vd, w, t.lmul, m, [&](unsigned i) { return s.slice(sh, i * w, w); });
}

void VecLifter::gather(StringRef form) {
  unsigned w = t.sew;
  int vd = vreg(0), vs2 = vreg(1);
  bool vv = form == "VV";
  int vs1 = vv ? vreg(2) : 0;
  bool m = masked(3);
  mk = m;
  align(vd, t.lmul);
  src(vs2, t.lmul);
  if (vv)
    src(vs1, t.lmul);
  need(vd != vs2 && (!vv || vd != vs1), "overlapping groups");
  vmOk(m, vd);
  if (!ok)
    return;
  unsigned gw = std::max(vlmax * w, 128u);
  Value g = s.zext(gw, group(vs2, w, vlmax));
  auto pick = [&](Value idx) { // idx at 64 bits or SEW bits (unsigned)
    Value k = s.zext(gw, idx);
    Value amt = s.mul(k, s.cst(w, gw)); // < 2^70: no wrap at gw >= 128
    return s.trunc(w, s.lshr(g, amt));
  };
  Value x = vv ? Value() : pick(uscalar(2));
  write(vd, w, t.lmul, m,
        [&](unsigned i) { return vv ? pick(elem(vs1, w, i)) : x; });
}

void VecLifter::reduction(StringRef base) {
  // VREDSUM.., VWREDSUM(U), VFREDOSUM/USUM/MIN/MAX, VFWREDOSUM/USUM.
  bool fp = base.starts_with("VF");
  StringRef rest = base.drop_front(fp ? 2 : 1); // [W]RED<op>
  bool widen = rest.starts_with("W");
  StringRef op = rest.drop_front(widen ? 4 : 3);
  unsigned w = t.sew, rw = widen ? 2 * w : w;
  int vd = vreg(0), vs2 = vreg(1), vs1 = vreg(2);
  bool m = masked(3);
  mk = m;
  if (fp)
    fpSew();
  src(vs2, t.lmul);
  src(vs1, 0);
  if (widen) {
    need(t.sew < 64, "widening needs SEW < 64");
    diffEew(vs1, 0, vs2, t.lmul);
  }
  if (!ok)
    return;
  using Fn = std::function<Value(Value, Value)>;
  Fn fn;
  if (fp) {
    // Ordered and unordered sums alike in element order (as QEMU).
    fn = llvm::StringSwitch<Fn>(op)
             .Cases({"OSUM", "USUM"},
                    [&](Value a, Value b) {
                      return s.fbin("add", a, b, SemBuilder::kRmDyn);
                    })
             .Case("MIN", [&](Value a, Value b) { return s.fminR(a, b); })
             .Case("MAX", [&](Value a, Value b) { return s.fmaxR(a, b); })
             .Default(nullptr);
  } else {
    fn = llvm::StringSwitch<Fn>(op)
             .Case("SUM", [&](Value a, Value b) { return s.add(a, b); })
             .Case("SUMU", [&](Value a, Value b) { return s.add(a, b); })
             .Case("AND", [&](Value a, Value b) { return s.and_(a, b); })
             .Case("OR", [&](Value a, Value b) { return s.or_(a, b); })
             .Case("XOR", [&](Value a, Value b) { return s.xor_(a, b); })
             .Case("MINU", [&](Value a, Value b) { return s.umin(a, b); })
             .Case("MIN", [&](Value a, Value b) { return s.smin(a, b); })
             .Case("MAXU", [&](Value a, Value b) { return s.umax(a, b); })
             .Case("MAX", [&](Value a, Value b) { return s.smax(a, b); })
             .Default(nullptr);
  }
  if (!fn)
    return s.fail("vector instruction not modelled");
  Value r = elem(vs1, rw, 0);
  for (unsigned i = 0; i < vlmax; ++i) {
    Value e = bodyElem(vs2, w, i);
    if (widen)
      e = fp ? s.fpconv(rw, e) : op == "SUMU" ? s.zext(rw, e) : s.sext(rw, e);
    r = s.select(active(i, m), fn(r, e), r);
  }
  Value old = s.state.v[vd];
  Value nv = s.insertBits(r, t.ta ? s.cst(-1, 128) : old, 0);
  s.next.v[vd] = s.select(s.ne(vl(), s.cst(0, 64)), nv, old);
}

void VecLifter::fpBinary(StringRef base, StringRef form) {
  unsigned w = t.sew;
  const unsigned dyn = SemBuilder::kRmDyn;
  using Fn = std::function<Value(Value, Value)>;
  auto bin = [&](StringRef k, bool swap) -> Fn {
    return [&, k, swap](Value a, Value b) {
      return swap ? s.fbin(k, b, a, dyn) : s.fbin(k, a, b, dyn);
    };
  };
  Fn fn = llvm::StringSwitch<Fn>(base)
              .Case("VFADD", bin("add", false))
              .Case("VFSUB", bin("sub", false))
              .Case("VFRSUB", bin("sub", true))
              .Case("VFMUL", bin("mul", false))
              .Case("VFDIV", bin("div", false))
              .Case("VFRDIV", bin("div", true))
              .Case("VFMIN", [&](Value a, Value b) { return s.fminR(a, b); })
              .Case("VFMAX", [&](Value a, Value b) { return s.fmaxR(a, b); })
              .Case("VFSGNJ", [&](Value a, Value b) { return s.fsgnj(0, a, b); })
              .Case("VFSGNJN",
                    [&](Value a, Value b) { return s.fsgnj(1, a, b); })
              .Case("VFSGNJX",
                    [&](Value a, Value b) { return s.fsgnj(2, a, b); })
              .Default(nullptr);
  if (!fn)
    return s.fail("vector instruction not modelled");
  int vd = vreg(0), vs2 = vreg(1);
  bool vv = form == "VV";
  int vs1 = vv ? vreg(2) : 0;
  bool m = masked(3);
  mk = m;
  fpSew();
  checkSS(vd, vs2, m);
  if (vv)
    src(vs1, t.lmul);
  if (!ok)
    return;
  Value x = vv ? Value() : scalar(2, w);
  write(vd, w, t.lmul, m, [&](unsigned i) {
    return fn(bodyElem(vs2, w, i), vv ? bodyElem(vs1, w, i) : x);
  });
}

void VecLifter::fpMacc(StringRef base, StringRef form) {
  // vfmacc vd, vs1|rs1, vs2: MC operands vd, vd (tied), vs1|rs1, vs2, vm.
  // The *ACC/*SAC forms add to vd, the *ADD/*SUB forms multiply vd.
  bool widen = base.starts_with("VFW");
  StringRef op = base.drop_front(widen ? 3 : 2); // MACC NMACC MSAC ...
  unsigned w = t.sew, rw = widen ? 2 * w : w;
  bool vv = form == "VV";
  int vd = vreg(0);
  int vs1 = vv ? vreg(2) : 0, vs2 = vreg(3);
  bool m = masked(4);
  mk = m;
  fpSew();
  if (widen) {
    checkDS(vd, vs2, m);
    diffEew(vd, t.lmul + 1, vs2, t.lmul);
    if (vv) {
      src(vs1, t.lmul);
      noOver(vd, t.lmul + 1, vs1, t.lmul);
      diffEew(vd, t.lmul + 1, vs1, t.lmul);
    }
  } else {
    checkSS(vd, vs2, m);
    if (vv)
      src(vs1, t.lmul);
  }
  if (!ok)
    return;
  bool negP = op.starts_with("N"), negC;
  StringRef core = op.drop_front(negP ? 1 : 0);
  bool acc = core == "MACC" || core == "MSAC";
  // macc: +ab+c, nmacc: -ab-c, msac: +ab-c, nmsac: -ab+c (and likewise
  // madd/nmadd/msub/nmsub).
  negC = core == "MACC" || core == "MADD" ? negP : !negP;
  auto up = [&](Value v) { return widen ? s.fpconv(rw, v) : v; };
  Value x = vv ? Value() : up(scalar(2, w));
  write(vd, rw, widen ? t.lmul + 1 : t.lmul, m, [&](unsigned i) {
    Value a = vv ? up(bodyElem(vs1, w, i)) : x;
    Value b = up(bodyElem(vs2, w, i));
    Value d = bodyElem(vd, rw, i);
    return acc ? s.fmaR(a, b, d, negP, negC, SemBuilder::kRmDyn)
               : s.fmaR(a, d, b, negP, negC, SemBuilder::kRmDyn);
  });
}

void VecLifter::fpUnary(StringRef base) {
  unsigned w = t.sew;
  int vd = vreg(0), vs2 = vreg(1);
  bool m = masked(2);
  mk = m;
  fpSew();
  checkSS(vd, vs2, m);
  if (!ok)
    return;
  write(vd, w, t.lmul, m, [&](unsigned i) {
    Value a = bodyElem(vs2, w, i);
    if (base == "VFSQRT")
      return s.fsqrtR(a, SemBuilder::kRmDyn);
    return s.trunc(w, s.fclass(a));
  });
}

void VecLifter::fpWidening(StringRef base, StringRef form) {
  // vfwadd/vfwsub (.vv .vf .wv .wf), vfwmul (.vv .vf): exact widening,
  // then one rounding at 2*SEW.
  unsigned w = t.sew, w2 = 2 * w;
  bool wide2 = form.starts_with("W");
  bool vec1 = form.ends_with("V");
  int vd = vreg(0), vs2 = vreg(1);
  int vs1 = vec1 ? vreg(2) : 0;
  bool m = masked(3);
  mk = m;
  StringRef op = base.drop_front(3); // ADD SUB MUL
  if (op != "ADD" && op != "SUB" && op != "MUL")
    return s.fail("vector instruction not modelled");
  fpSew();
  if (wide2) {
    wideCommon(vd, m);
    src(vs2, t.lmul + 1);
    if (vec1) {
      src(vs1, t.lmul);
      noOver(vd, t.lmul + 1, vs1, t.lmul);
      diffEew(vs2, t.lmul + 1, vs1, t.lmul);
    }
  } else {
    checkDS(vd, vs2, m);
    if (vec1) {
      src(vs1, t.lmul);
      noOver(vd, t.lmul + 1, vs1, t.lmul);
    }
  }
  if (!ok)
    return;
  Value x = vec1 ? Value() : s.fpconv(w2, scalar(2, w));
  StringRef k = op == "ADD" ? "add" : op == "SUB" ? "sub" : "mul";
  write(vd, w2, t.lmul + 1, m, [&](unsigned i) {
    Value a = wide2 ? bodyElem(vs2, w2, i) : s.fpconv(w2, bodyElem(vs2, w, i));
    Value b = vec1 ? s.fpconv(w2, bodyElem(vs1, w, i)) : x;
    return s.fbin(k, a, b, SemBuilder::kRmDyn);
  });
}

Value VecLifter::roundToOdd(unsigned w, Value a) {
  // Round to nearest, step toward zero when that rounded away (an
  // overflow to infinity becomes the largest finite value), then set the
  // last bit when inexact.
  Value r = s.fpconv(w, a);
  Value back = s.fpconv(s.widthOf(a), r);
  Value away = s.fcmp("ogt", s.fabs(back), s.fabs(a));
  Value rz = s.select(away, s.sub(r, s.cst(1, w)), r);
  Value inexact = s.fcmp("one", back, a);
  Value res = s.select(inexact, s.or_(rz, s.cst(1, w)), rz);
  return s.select(s.isNaN(a), s.canonNaN(w), res);
}

void VecLifter::fpConvert(StringRef name) {
  // VFCVT_{XU_F,X_F,RTZ_XU_F,RTZ_X_F,F_XU,F_X}_V, VFWCVT_..._V (and
  // F_F), VFNCVT_..._W (and F_F, ROD_F_F).
  auto [head, rest] = name.split('_'); // VFCVT | VFWCVT | VFNCVT
  StringRef kind = rest.rsplit('_').first; // e.g. RTZ_X_F, F_XU, F_F
  bool wid = head == "VFWCVT", nar = head == "VFNCVT";
  bool rtz = kind.consume_front("RTZ_");
  bool rod = kind.consume_front("ROD_");
  bool toInt = kind.starts_with("X");
  bool fromInt = kind.ends_with("_X") || kind.ends_with("_XU");
  bool sgn = kind == "X_F" || kind == "F_X";
  if (!llvm::is_contained({"XU_F", "X_F", "F_XU", "F_X", "F_F"}, kind) ||
      (kind == "F_F" && !wid && !nar) || (rod && kind != "F_F") ||
      (rtz && !toInt))
    return s.fail("vector instruction not modelled");
  unsigned w = t.sew;
  // Source and destination EEW: the float side must be 16, 32 or 64.
  unsigned sw = nar ? 2 * w : w, dw = wid ? 2 * w : w;
  unsigned fpw = toInt ? sw : dw; // the float operand's width (F_F: both)
  int vd = vreg(0), vs2 = vreg(1);
  bool m = masked(2);
  mk = m;
  need(fpw >= 16 && (kind != "F_F" || std::min(sw, dw) >= 16),
       "no FP at this SEW");
  if (wid)
    checkDS(vd, vs2, m);
  else if (nar)
    checkSD(vd, vs2, m);
  else
    checkSS(vd, vs2, m);
  if (!ok)
    return;
  int dl = wid ? t.lmul + 1 : t.lmul;
  unsigned rmi = rtz ? SemBuilder::kRmRtz : SemBuilder::kRmDyn;
  write(vd, dw, dl, m, [&](unsigned i) {
    Value a = bodyElem(vs2, sw, i);
    if (toInt)
      return s.fcvtI(dw, sgn, a, rmi);
    if (fromInt)
      return s.fcvtF(dw, sgn, a, rmi);
    if (rod)
      return roundToOdd(dw, a);
    return s.fcvtFF(dw, a, rmi);
  });
}

void VecLifter::extend(StringRef base, unsigned log2div) {
  unsigned w = t.sew, from = w >> log2div;
  int vd = vreg(0), vs2 = vreg(1);
  bool m = masked(2);
  mk = m;
  int slmul = t.lmul - int(log2div);
  need(from >= 8 && slmul >= -3, "source EEW or EMUL out of range");
  if (!ok)
    return;
  align(vd, t.lmul);
  src(vs2, slmul);
  vmOk(m, vd);
  noOver(vd, t.lmul, vs2, slmul);
  if (!ok)
    return;
  bool sgn = base == "VSEXT";
  write(vd, w, t.lmul, m, [&](unsigned i) {
    Value e = bodyElem(vs2, from, i);
    return sgn ? s.sext(w, e) : s.zext(w, e);
  });
}

void VecLifter::maskLogical(StringRef base) {
  Value a = s.state.v[vreg(1)], b = s.state.v[vreg(2)];
  Value r;
  if (base == "VMAND")
    r = s.and_(a, b);
  else if (base == "VMNAND")
    r = s.not_(s.and_(a, b));
  else if (base == "VMANDN")
    r = s.and_(a, s.not_(b));
  else if (base == "VMXOR")
    r = s.xor_(a, b);
  else if (base == "VMOR")
    r = s.or_(a, b);
  else if (base == "VMNOR")
    r = s.not_(s.or_(a, b));
  else if (base == "VMORN")
    r = s.or_(a, s.not_(b));
  else if (base == "VMXNOR")
    r = s.not_(s.xor_(a, b));
  else
    return s.fail("vector instruction not modelled");
  writeMask(vreg(0), false, [&](unsigned i) { return s.slice(r, i, 1); });
}

void VecLifter::memory(StringRef name) {
  // vlm.v / vsm.v: ceil(vl / 8) bytes, unmasked.
  if (name == "VLM_V" || name == "VSM_V") {
    int vd = vreg(0);
    Value a = s.op(1);
    Value evl = s.lshr(s.add(vl(), s.cst(7, 64)), s.cst(3, 64));
    llvm::SmallVector<Value> parts;
    for (unsigned i = 0; i < kVlen / 8; ++i) {
      Value at = s.add(a, s.cst(i, 64));
      Value on = s.ult(s.cst(i, 64), evl);
      Value old = elem(vd, 8, i);
      if (name == "VLM_V") {
        parts.push_back(s.select(on, s.load(8, at), s.cst(-1, 8)));
      } else {
        Value mem = s.load(8, at);
        s.store(at, s.select(on, old, mem));
      }
    }
    if (name == "VLM_V")
      setRegs(vd, 1,
              s.select(s.eq(evl, s.cst(0, 64)), s.state.v[vd],
                       s.concatParts(parts)));
    return;
  }
  // Unit-stride / strided / indexed loads and stores. Names: VLE8_V,
  // VLE8FF_V, VSE8_V, VLSE8_V, VSSE8_V, VLUXEI8_V, VLOXEI8_V, VSUXEI8_V,
  // VSOXEI8_V. Segment forms (VLSEG..., VSSEG...) are not modelled.
  StringRef n = name.drop_back(2); // the _V
  bool load = n.starts_with("VL");
  n = n.drop_front(2);
  // Segments (nf fields per element): VLSEG2E8, VLSSEG2E8, VLUXSEG2EI8.
  enum { Unit, Strided, Indexed } kind;
  unsigned nf = 1;
  auto fields = [&](StringRef rest) {
    if (n.empty() || n[0] < '2' || n[0] > '8')
      return false;
    nf = unsigned(n[0] - '0');
    n = n.drop_front();
    return n.consume_front(rest);
  };
  bool okName = true;
  if (n.consume_front("UXSEG") || n.consume_front("OXSEG")) {
    kind = Indexed;
    okName = fields("EI");
  } else if (n.consume_front("SSEG")) {
    kind = Strided;
    okName = fields("E");
  } else if (n.consume_front("SEG")) {
    kind = Unit;
    okName = fields("E");
  } else if (n.consume_front("SE")) {
    kind = Strided;
  } else if (n.consume_front("UXEI") || n.consume_front("OXEI")) {
    kind = Indexed;
  } else if (n.consume_front("E")) {
    kind = Unit;
  } else {
    okName = false;
  }
  if (!okName)
    return s.fail("vector instruction not modelled");
  n.consume_back("FF");
  unsigned eew = 0;
  if (n.getAsInteger(10, eew) || (eew != 8 && eew != 16 && eew != 32 &&
                                  eew != 64))
    return s.fail("vector instruction not modelled");
  int vd = vreg(0);
  Value base = s.op(1);
  unsigned last = numOps() - 1;
  bool m = masked(last); // every form ends with the vm operand
  // (QEMU lets unit-stride and strided stores store v0.t itself.)
  mk = m && (load || kind == Indexed);
  int lg = 0;
  while ((8u << lg) < eew)
    ++lg;
  int sl = 0;
  while ((8u << sl) < t.sew)
    ++sl;
  int emul = lg - sl + t.lmul; // of the data (unit/strided) or the index
  need(emul >= -3 && emul <= 3, "EMUL out of range");
  unsigned dEew = kind == Indexed ? t.sew : eew;
  int dEmul = kind == Indexed ? t.lmul : emul;
  int vidx = kind == Indexed ? vreg(2) : 0;
  if (!ok)
    return;
  const unsigned fregs = regsOf(dEmul); // registers per field
  need(nf * fregs <= 8 && unsigned(vd) + nf * fregs <= kNumVRegs,
       "too many segment registers");
  if (load) {
    align(vd, dEmul);
    vmOk(m, vd);
  } else {
    src(vd, dEmul);
  }
  if (kind == Indexed) {
    src(vidx, emul);
    if (!load && eew != t.sew)
      diffEew(vd, t.lmul, vidx, emul);
    if (eew == 64)
      need(!s.xlen32, "64-bit indices on RV32");
    if (load && nf == 1) {
      if (int(eew) > int(t.sew)) {
        if (vd != vidx)
          noOver(vd, t.lmul, vidx, emul);
      } else if (eew < t.sew) {
        noOver(vd, t.lmul, vidx, emul);
      }
    }
    if (load && nf > 1)
      for (unsigned f = 0; f < nf; ++f)
        need(!overlapped(vd + int(f * fregs), int(fregs), vidx,
                         int(regsOf(emul))),
             "segment overlaps the index");
  }
  if (!ok)
    return;
  Value stride = kind == Strided ? s.sext(64, s.xop(2)) : Value();
  const unsigned bytes = dEew / 8;
  auto addrOf = [&](unsigned i, unsigned f) -> Value {
    if (kind == Unit)
      return s.add(base, s.cst((i * nf + f) * bytes, 64));
    if (kind == Strided)
      return s.add(base, s.add(s.mul(s.cst(i, 64), stride),
                               s.cst(f * bytes, 64)));
    Value ix = elem(vidx, eew, i);
    return s.add(base, s.add(s.zext(64, ix), s.cst(f * bytes, 64)));
  };
  if (load) {
    for (unsigned f = 0; f < nf && s.err.empty(); ++f)
      write(vd + int(f * fregs), dEew, dEmul, m,
            [&](unsigned i) { return s.load(dEew, addrOf(i, f)); });
    return;
  }
  // Element by element, its fields in order (overlapping addresses).
  for (unsigned i = 0; i < vlmax; ++i)
    for (unsigned f = 0; f < nf; ++f) {
      Value at = addrOf(i, f);
      Value old = s.load(dEew, at);
      s.store(at, s.select(active(i, m),
                           bodyElem(vd + int(f * fregs), dEew, i), old));
    }
}
