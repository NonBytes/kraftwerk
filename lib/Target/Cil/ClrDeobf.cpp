//===- ClrDeobf.cpp - Deobfuscation passes on the CLR dialect ----*- C++ -*-===//

#include "kraftwerk/Target/Cil/ClrDeobf.h"
#include "kraftwerk/Dialect/Clr/ClrOps.h"
#include "kraftwerk/Target/Cil/ClrInterpreter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/SmallVector.h"

#include <cctype>

using namespace mlir;
using namespace kraftwerk::clr;
using namespace kraftwerk::clrir;

namespace kraftwerk::cil {

bool isObfuscatedName(llvm::StringRef name) {
  if (name.empty() || name.size() > 80)
    return true;
  for (unsigned char c : name) {
    if (c < 0x20 || c >= 0x7F)
      return true;
  }
  return false;
}

std::string sanitizeIdentifier(llvm::StringRef name, llvm::StringRef prefix,
                               uint32_t token) {
  if (!isObfuscatedName(name))
    return name.str();
  return prefix.str() + "_" + llvm::utohexstr(token, true);
}

namespace {

/// Try to extract a constant ClrVal from an MLIR SSA Value.
bool extractConstVal(Value v, ClrVal &out) {
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (auto c = dyn_cast<arith::ConstantIntOp>(def)) {
    out = c.getType().getIntOrFloatBitWidth() <= 32
              ? ClrVal::makeI32(static_cast<int32_t>(c.value()))
              : ClrVal::makeI64(c.value());
    return true;
  }
  if (auto c = dyn_cast<arith::ConstantFloatOp>(def)) {
    double d = c.value().convertToDouble();
    out = c.getType().isF32() ? ClrVal::makeF32(static_cast<float>(d))
                              : ClrVal::makeF64(d);
    return true;
  }
  if (auto s = dyn_cast<clrir::LdstrOp>(def)) {
    out = ClrVal::makeString(s.getValue().str());
    return true;
  }
  if (isa<clrir::NullOp>(def)) {
    out = ClrVal::makeNull();
    return true;
  }
  return false;
}

/// Detect whether `methodRid` is a trivial static proxy forwarder:
/// ldarg.0, ldarg.1, ..., call/callvirt target, ret.
/// Returns the forwarded target token (MethodDef/MemberRef) or 0.
uint32_t detectProxyTarget(const Assembly &asmRef, uint32_t methodRid,
                           std::string &targetKind) {
  if (methodRid == 0 || methodRid >= asmRef.methods().size())
    return 0;
  auto bodyOpt = asmRef.readMethodBody(methodRid);
  if (!bodyOpt || !bodyOpt->ehClauses.empty() || bodyOpt->code.size() > 64)
    return 0;
  auto insns = decodeCil(bodyOpt->code);
  if (insns.size() < 2)
    return 0;

  size_t i = 0;
  uint32_t expectedArg = 0;
  while (i < insns.size()) {
    const auto &in = insns[i];
    if (in.opcode == CilOpcode::Nop) { ++i; continue; }
    int argIdx = -1;
    if (in.opcode == CilOpcode::Ldarg_0) argIdx = 0;
    else if (in.opcode == CilOpcode::Ldarg_1) argIdx = 1;
    else if (in.opcode == CilOpcode::Ldarg_2) argIdx = 2;
    else if (in.opcode == CilOpcode::Ldarg_3) argIdx = 3;
    else if (in.opcode == CilOpcode::Ldarg_S || in.opcode == CilOpcode::Ldarg)
      argIdx = static_cast<int>(in.immInt);
    if (argIdx == static_cast<int>(expectedArg)) {
      ++expectedArg;
      ++i;
      continue;
    }
    break;
  }
  if (i + 1 >= insns.size())
    return 0;
  if (insns[i].opcode == CilOpcode::Tail)
    ++i;
  if (i + 1 >= insns.size())
    return 0;
  const auto &callIn = insns[i];
  if (callIn.opcode != CilOpcode::Call && callIn.opcode != CilOpcode::Callvirt &&
      callIn.opcode != CilOpcode::Newobj)
    return 0;
  if (insns[i + 1].opcode != CilOpcode::Ret)
    return 0;
  if (i + 2 != insns.size())
    return 0;

  // Verify the proxy's parameter count matches the forwarded arguments
  MethodSig msig;
  if (!asmRef.decodeMethodDefSig(methodRid, msig))
    return 0;
  uint32_t totalParams = static_cast<uint32_t>(msig.params.size()) +
                         (msig.hasThis && !msig.explicitThis ? 1u : 0u);
  if (expectedArg != totalParams)
    return 0;

  targetKind = callIn.opcode == CilOpcode::Callvirt ? "callvirt"
               : callIn.opcode == CilOpcode::Newobj ? "newobj"
                                                    : "call";
  return callIn.token;
}

/// Fold constant conditional branches and switches.
unsigned foldConstantControlFlow(ModuleOp mod) {
  unsigned folded = 0;
  OpBuilder b(mod.getContext());

  mod.walk([&](cf::CondBranchOp cbr) {
    if (auto c = cbr.getCondition().getDefiningOp<arith::ConstantIntOp>()) {
      b.setInsertionPoint(cbr);
      if (c.value() != 0)
        b.create<cf::BranchOp>(cbr.getLoc(), cbr.getTrueDest(),
                               cbr.getTrueDestOperands());
      else
        b.create<cf::BranchOp>(cbr.getLoc(), cbr.getFalseDest(),
                               cbr.getFalseDestOperands());
      cbr.erase();
      ++folded;
    }
  });

  mod.walk([&](cf::SwitchOp sw) {
    if (auto c = sw.getFlag().getDefiningOp<arith::ConstantIntOp>()) {
      int32_t sel = static_cast<int32_t>(c.value());
      Block *dest = sw.getDefaultDestination();
      ValueRange ops = sw.getDefaultOperands();
      if (auto vals = sw.getCaseValues()) {
        unsigned idx = 0;
        for (auto cv : *vals) {
          if (static_cast<int32_t>(cv.getSExtValue()) == sel) {
            dest = sw.getCaseDestinations()[idx];
            ops = sw.getCaseOperands(idx);
            break;
          }
          ++idx;
        }
      }
      b.setInsertionPoint(sw);
      b.create<cf::BranchOp>(sw.getLoc(), dest, ops);
      sw.erase();
      ++folded;
    }
  });

  return folded;
}

} // namespace

void runClrDeobfuscation(MLIRContext &ctx, ModuleOp mod, const Assembly &asmRef,
                         LiftStats &stats) {
  OpBuilder b(&ctx);

  // Pass 1: Proxy call inlining (up to 3 hops)
  for (int round = 0; round < 3; ++round) {
    bool changed = false;
    mod.walk([&](clrir::CallOp callOp) {
      if (callOp.getKind() != "call")
        return;
      uint32_t tok = callOp.getToken();
      if (tokenTable(tok) != TableId::MethodDef)
        return;
      uint32_t mRid = tokenRid(tok);
      std::string tgtKind;
      uint32_t tgtTok = detectProxyTarget(asmRef, mRid, tgtKind);
      if (tgtTok == 0 || tgtTok == tok)
        return;
      callOp.setCalleeAttr(b.getStringAttr(asmRef.formatTokenCSharp(tgtTok)));
      callOp.setKindAttr(b.getStringAttr(tgtKind));
      callOp.setTokenAttr(b.getUI32IntegerAttr(tgtTok));
      ++stats.inlinedProxies;
      changed = true;
    });
    if (!changed)
      break;
  }

  // Pass 2: String & constant decryption via sandboxed ClrInterpreter
  // Cap total evaluation budget across the method so huge methods stay instant.
  ClrInterpreter interp(ctx, asmRef, /*maxSteps=*/10000);
  SmallVector<clrir::CallOp> candidateCalls;
  mod.walk([&](clrir::CallOp callOp) {
    if (candidateCalls.size() >= 32)
      return;
    if (callOp.getNumResults() != 1)
      return;
    if (tokenTable(callOp.getToken()) != TableId::MethodDef)
      return;
    // Skip self-recursion
    if (auto parentFn = callOp->getParentOfType<func::FuncOp>()) {
      if (auto selfTok = parentFn->getAttrOfType<IntegerAttr>("clr.token")) {
        if (selfTok.getUInt() == callOp.getToken())
          return;
      }
    }
    candidateCalls.push_back(callOp);
  });

  unsigned totalInterpSteps = 0;
  for (clrir::CallOp callOp : candidateCalls) {
    if (totalInterpSteps >= 25000)
      break;
    std::vector<ClrVal> constArgs;
    bool allConst = true;
    for (Value a : callOp.getArgs()) {
      ClrVal cv;
      if (!extractConstVal(a, cv)) {
        allConst = false;
        break;
      }
      constArgs.push_back(std::move(cv));
    }
    if (!allConst || constArgs.empty())
      continue;

    // Only evaluate pure/static same-assembly decryptor candidates returning string or int
    Type resTy = callOp.getResult(0).getType();
    bool isStr = false;
    if (auto rt = dyn_cast<RefType>(resTy))
      isStr = (rt.getTypeName() == "string" || rt.getTypeName() == "System.String");
    bool isInt = isa<IntegerType>(resTy);
    if (!isStr && !isInt)
      continue;

    uint32_t mRid = tokenRid(callOp.getToken());
    if (mRid == 0 || mRid >= asmRef.methods().size())
      continue;
    // Must be a static method
    if ((asmRef.methods()[mRid].flags & 0x0010u) == 0)
      continue;

    ExecResult er = interp.runMethod(mRid, constArgs);
    totalInterpSteps += er.steps;
    if (!er.ok || !er.exception.empty())
      continue;

    b.setInsertionPoint(callOp);
    if (isStr && er.value.kind == ClrVal::Kind::String) {
      auto newStr = b.create<clrir::LdstrOp>(
          callOp.getLoc(), resTy, b.getStringAttr(er.value.strVal),
          IntegerAttr{});
      callOp.getResult(0).replaceAllUsesWith(newStr.getResult());
      callOp.erase();
      ++stats.decryptedStrings;
    } else if (isInt && (er.value.kind == ClrVal::Kind::Int32 ||
                         er.value.kind == ClrVal::Kind::Int64)) {
      unsigned w = resTy.getIntOrFloatBitWidth();
      auto newC = b.create<arith::ConstantIntOp>(callOp.getLoc(), er.value.iVal, w);
      callOp.getResult(0).replaceAllUsesWith(newC.getResult());
      callOp.erase();
      ++stats.foldedConstants;
    }
  }

  // Pass 3: Canonicalize + CSE + constant control-flow folding
  bool hasEh = false;
  for (auto fn : mod.getOps<func::FuncOp>()) {
    if (fn->hasAttr("clr.eh"))
      hasEh = true;
  }
  PassManager pm(&ctx);
  if (!hasEh)
    pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  (void)pm.run(mod);
  stats.unflattenedSwitches += foldConstantControlFlow(mod);
  (void)pm.run(mod);
}

} // namespace kraftwerk::cil
