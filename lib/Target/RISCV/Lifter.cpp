//===- Lifter.cpp - RISC-V front end ---------------------------------------===//
//
// LLVM MC decoding (RV64 or RV32, from the image) and the generated
// semantics behind the arch-neutral lifter driver
// (Target/Common/Lifter.cpp). Control flow is decided from the
// opcode and its link/target registers (the RISC-V calling convention's
// hints), not from MCInstrDesc: jal/jalr with ra are calls, `jalr x0,
// 0(ra)` and `c.jr ra` return, x0 links are jumps, and other link registers
// (millicode `jal t0, __riscv_save_N`) are jumps that write the link.
//
// Vector instructions need the vtype they execute under: computeVTypes
// runs a forward dataflow over the decoded instructions (the driver
// decodes the whole function before lifting) and hands each instruction
// its vtype, if every path into it agrees (see Vector.cpp).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/RISCV/Lifter.h"
#include "kraftwerk/Target/RISCV/Decoder.h"
#include "kraftwerk/Target/RISCV/MachineState.h"
#include "kraftwerk/Target/RISCV/SemBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "llvm/MC/MCInstrDesc.h"

#include <map>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::rv;

namespace {

class RVFrontEnd : public common::FrontEnd {
public:
  explicit RVFrontEnd(const BinaryImage &image)
      : img(image),
        dec(Decoder::get(image.arch() == BinaryImage::Arch::RISCV32)) {}

  const common::ArchInfo &arch() const override {
    return common::archInfo(dec.isRV32() ? common::Arch::RISCV32
                                         : common::Arch::RISCV64);
  }
  Decoded decode(uint64_t addr, common::InsnInfo &info, bool keep) override;
  Status lift(common::LiftContext &ctx, const common::InsnInfo &info,
              SmallVectorImpl<Value> &state, Terminator &term,
              std::string &err) override;
  void emitStateWrapper(ModuleOp module, func::FuncOp fn) override;

private:
  /// What the vtype dataflow needs of a kept instruction.
  struct Node {
    common::InsnInfo::Flow flow;
    std::optional<uint64_t> target;
    unsigned length;
    bool isCall;
  };
  /// vtype at each kept instruction (none: unknown), from vsetvli/vsetivli
  /// with an immediate vtype. Function entry, calls, vsetvl and
  /// instructions without a known predecessor make it unknown.
  void computeVTypes();
  std::optional<uint64_t> vtypeAt(uint64_t addr);

  const BinaryImage &img;
  Decoder &dec;
  std::map<uint64_t, llvm::MCInst> insts;
  std::map<uint64_t, Node> nodes;
  std::optional<uint64_t> entry; // the first kept instruction
  std::map<uint64_t, std::optional<uint64_t>> vtypes;
  bool vtypesValid = false;
};

/// x register number of operand i, or -1 (not an x register).
int xNum(Decoder &dec, const llvm::MCInst &inst, unsigned i) {
  if (i >= inst.getNumOperands() || !inst.getOperand(i).isReg())
    return -1;
  RegRef r = dec.reg(inst.getOperand(i).getReg());
  if (r.kind == RegRef::ZR)
    return 0;
  return r.kind == RegRef::X ? int(r.idx) : -1;
}

int64_t immAt(const llvm::MCInst &inst, unsigned i) {
  return i < inst.getNumOperands() && inst.getOperand(i).isImm()
             ? inst.getOperand(i).getImm()
             : 0;
}

common::FrontEnd::Decoded RVFrontEnd::decode(uint64_t addr,
                                             common::InsnInfo &info,
                                             bool keep) {
  llvm::MCInst inst;
  unsigned size = 0;
  if ((addr & 1) || !dec.decode(img.bytesAt(addr), addr, inst, size))
    return Decoded::Undecodable;
  using Flow = common::InsnInfo::Flow;
  info.length = size;
  llvm::StringRef name = dec.opcodeName(inst.getOpcode());
  auto direct = [&] { info.target = dec.branchTarget(inst, addr, size); };
  if (name == "JAL") {
    int rd = xNum(dec, inst, 0);
    if (rd == 1)
      info.isCall = true;
    else
      info.flow = Flow::Jump;
    direct();
  } else if (name == "JALR") {
    int rd = xNum(dec, inst, 0), rs = xNum(dec, inst, 1);
    if (rd == 0 && rs == 1 && immAt(inst, 2) == 0)
      info.flow = Flow::Return;
    else if (rd == 1)
      info.isCall = true;
    else
      info.flow = Flow::Jump;
  } else if (name == "C_JAL") { // RV32
    info.isCall = true;
    direct();
  } else if (name == "C_J") {
    info.flow = Flow::Jump;
    direct();
  } else if (name == "C_JR") {
    info.flow = xNum(dec, inst, 0) == 1 ? Flow::Return : Flow::Jump;
  } else if (name == "C_JALR") {
    info.isCall = true;
  } else if (name == "BEQ" || name == "BNE" || name == "BLT" ||
             name == "BGE" || name == "BLTU" || name == "BGEU" ||
             name == "C_BEQZ" || name == "C_BNEZ") {
    info.flow = Flow::CondJump;
    direct();
  } else if (name == "EBREAK" || name == "C_EBREAK" || name == "UNIMP" ||
             name == "C_UNIMP") {
    info.flow = Flow::Trap;
  }
  if (!keep)
    return Decoded::Ok;
  info.mnemonic = name.str();
  info.text = dec.print(inst, addr);
  insts.insert_or_assign(addr, inst);
  nodes[addr] = Node{info.flow, info.target, info.length, info.isCall};
  if (!entry)
    entry = addr;
  vtypesValid = false;
  return Decoded::Ok;
}

void RVFrontEnd::computeVTypes() {
  vtypes.clear();
  vtypesValid = true;
  // Lattice per instruction (its input): absent = no path seen yet,
  // nullopt = unknown, a value = that vtype on every path.
  using VT = std::optional<uint64_t>;
  std::map<uint64_t, VT> in;
  std::map<uint64_t, unsigned> preds;
  using Flow = common::InsnInfo::Flow;
  auto succs = [&](uint64_t a, const Node &n) {
    llvm::SmallVector<uint64_t, 2> out;
    if (n.flow == Flow::Normal || n.flow == Flow::CondJump)
      out.push_back(a + n.length);
    if ((n.flow == Flow::Jump || n.flow == Flow::CondJump) && n.target)
      out.push_back(*n.target);
    return out;
  };
  for (auto &[a, n] : nodes)
    for (uint64_t t : succs(a, n))
      ++preds[t];
  std::vector<uint64_t> work;
  for (auto &[a, n] : nodes)
    if (a == entry || !preds.count(a)) {
      in[a] = std::nullopt;
      work.push_back(a);
    }
  auto transfer = [&](uint64_t a, const Node &n, VT v) -> VT {
    if (n.isCall)
      return std::nullopt;
    llvm::StringRef name = dec.opcodeName(insts.at(a).getOpcode());
    if (name == "VSETVLI" || name == "VSETIVLI") {
      uint64_t vt = uint64_t(immAt(insts.at(a), 2));
      return decodeVType(vt) ? VT(vt)
                             : VT(1ull << (dec.isRV32() ? 31 : 63));
    }
    if (name == "VSETVL")
      return std::nullopt;
    return v;
  };
  while (!work.empty()) {
    uint64_t a = work.back();
    work.pop_back();
    auto nit = nodes.find(a);
    if (nit == nodes.end())
      continue;
    VT out = transfer(a, nit->second, in[a]);
    for (uint64_t t : succs(a, nit->second)) {
      if (!nodes.count(t))
        continue;
      auto it = in.find(t);
      if (it == in.end()) {
        in[t] = out;
        work.push_back(t);
      } else if (it->second && it->second != out) {
        it->second = std::nullopt;
        work.push_back(t);
      }
    }
  }
  for (auto &[a, v] : in)
    vtypes[a] = v;
}

std::optional<uint64_t> RVFrontEnd::vtypeAt(uint64_t addr) {
  if (!vtypesValid)
    computeVTypes();
  auto it = vtypes.find(addr);
  return it == vtypes.end() ? std::nullopt : it->second;
}

common::FrontEnd::Status RVFrontEnd::lift(common::LiftContext &ctx,
                                          const common::InsnInfo &info,
                                          SmallVectorImpl<Value> &flat,
                                          Terminator &term, std::string &err) {
  const llvm::MCInst &inst = insts.at(info.addr);
  MachineState state = MachineState::fromRange(flat);
  SemBuilder sb(ctx.builder(), state, dec);
  sb.begin(info.addr, info.length, inst, ctx.locFor(info.addr));
  sb.setVType(vtypeAt(info.addr));
  if (!liftSemantics(sb, dec, inst.getOpcode()))
    return Status::NoSemantics;
  if (failed(sb.finish())) {
    err = sb.error();
    return Status::Failed;
  }
  term = sb.terminator();
  auto out = state.flatten();
  flat.assign(out.begin(), out.end());
  return Status::Ok;
}

/// Emits `@name.state(%p: !llvm.ptr)`: load state, call, store state, in the
/// layout of StateLayout (kraftwerk_rv64_state).
void RVFrontEnd::emitStateWrapper(ModuleOp module, func::FuncOp fn) {
  MLIRContext *ctx = module.getContext();
  OpBuilder b(ctx);
  b.setInsertionPointAfter(fn);
  Location loc = fn.getLoc();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto wrapper = func::FuncOp::create(
      b, loc, (fn.getName() + ".state").str(), b.getFunctionType({ptrTy}, {}));
  Block *blk = wrapper.addEntryBlock();
  b.setInsertionPointToStart(blk);
  Value base = blk->getArgument(0);
  auto at = [&](unsigned off) -> Value {
    return LLVM::GEPOp::create(b, loc, ptrTy, b.getI8Type(), base,
                               ArrayRef<LLVM::GEPArg>{int32_t(off)});
  };
  Type i64 = b.getI64Type();
  SmallVector<Value> args;
  for (unsigned n = 1; n <= kNumXRegs; ++n)
    args.push_back(LLVM::LoadOp::create(b, loc, i64, at(StateLayout::x(n))));
  for (unsigned i = 0; i < kNumFRegs; ++i)
    args.push_back(LLVM::LoadOp::create(b, loc, i64, at(StateLayout::f(i))));
  args.push_back(LLVM::LoadOp::create(b, loc, i64, at(StateLayout::frm)));
  Type i128 = b.getIntegerType(128);
  for (unsigned i = 0; i < kNumVRegs; ++i)
    args.push_back(LLVM::LoadOp::create(b, loc, i128, at(StateLayout::v(i))));
  args.push_back(LLVM::LoadOp::create(b, loc, i64, at(StateLayout::vl)));
  args.push_back(LLVM::LoadOp::create(b, loc, i64, at(StateLayout::vtype)));
  args.push_back(mach::UndefOp::create(b, loc, mach::MemType::get(ctx)));
  auto call = func::CallOp::create(b, loc, fn, args);
  unsigned r = 0;
  for (unsigned n = 1; n <= kNumXRegs; ++n)
    LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::x(n)));
  for (unsigned i = 0; i < kNumFRegs; ++i)
    LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::f(i)));
  LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::frm));
  for (unsigned i = 0; i < kNumVRegs; ++i)
    LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::v(i)));
  LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::vl));
  LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::vtype));
  func::ReturnOp::create(b, loc);
}

} // namespace

std::unique_ptr<common::FrontEnd>
kraftwerk::rv::createFrontEnd(const BinaryImage &image) {
  return std::make_unique<RVFrontEnd>(image);
}

FailureOr<func::FuncOp> kraftwerk::rv::liftFunction(ModuleOp module,
                                                    const BinaryImage &image,
                                                    uint64_t entry,
                                                    StringRef name,
                                                    const LiftOptions &options) {
  RVFrontEnd fe(image);
  if (auto gp = image.riscvGlobalPointer();
      gp && !options.entryConstants.count(xIdx(3))) {
    LiftOptions o = options;
    o.entryConstants[xIdx(3)] = *gp;
    return common::liftFunction(fe, module, image, entry, name, o);
  }
  return common::liftFunction(fe, module, image, entry, name, options);
}

std::vector<std::string> kraftwerk::rv::unknownSemanticOpcodes() {
  std::vector<std::string> out;
  Decoder &dec = Decoder::get();
  for (const char *const *n = kSupportedOpcodes; *n; ++n)
    if (!dec.opcodeNamed(*n))
      out.push_back(*n);
  return out;
}

std::vector<std::string> kraftwerk::rv::mcOpcodeNames() {
  std::vector<std::string> out;
  Decoder &dec = Decoder::get();
  for (unsigned o = 0; o < dec.numOpcodes(); ++o)
    out.push_back(dec.opcodeName(o).str());
  return out;
}

const char *const *kraftwerk::rv::supportedOpcodes() {
  return kSupportedOpcodes;
}
