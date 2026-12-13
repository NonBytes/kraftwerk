//===- CilLift.cpp - CIL bytecode to CLR MLIR lifter -------------*- C++ -*-===//

#include "kraftwerk/Target/Cil/CilLift.h"
#include "kraftwerk/Dialect/Clr/ClrDialect.h"
#include "kraftwerk/Dialect/Clr/ClrOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <queue>
#include <set>

using namespace mlir;
using namespace kraftwerk::clr;
using namespace kraftwerk::clrir;

namespace kraftwerk::cil {

void registerCilDialects(MLIRContext &ctx) {
  ctx.getOrLoadDialect<ClrDialect>();
  ctx.getOrLoadDialect<arith::ArithDialect>();
  ctx.getOrLoadDialect<cf::ControlFlowDialect>();
  ctx.getOrLoadDialect<func::FuncDialect>();
}

Type clrTypeToMlir(MLIRContext &ctx, const ClrType *ty, const Assembly &asmRef) {
  if (!ty)
    return RefType::get(&ctx, "object");
  switch (ty->kind) {
  case ElementType::Void:
    return NoneType::get(&ctx);
  case ElementType::Boolean:
  case ElementType::Char:
  case ElementType::I1:
  case ElementType::U1:
  case ElementType::I2:
  case ElementType::U2:
  case ElementType::I4:
  case ElementType::U4:
    return IntegerType::get(&ctx, 32);
  case ElementType::I8:
  case ElementType::U8:
  case ElementType::I:
  case ElementType::U:
  case ElementType::FnPtr:
    return IntegerType::get(&ctx, 64);
  case ElementType::R4:
    return Float32Type::get(&ctx);
  case ElementType::R8:
    return Float64Type::get(&ctx);
  case ElementType::String:
    return RefType::get(&ctx, "string");
  case ElementType::Object:
    return RefType::get(&ctx, "object");
  case ElementType::ByRef: {
    std::string p = ty->element ? ty->element->formatCSharp(&asmRef) : "object";
    return ByRefType::get(&ctx, p);
  }
  case ElementType::Ptr: {
    std::string p = ty->element ? ty->element->formatCSharp(&asmRef) : "void";
    return PtrType::get(&ctx, p);
  }
  case ElementType::ValueType:
    return clrir::ValueType::get(&ctx, ty->formatCSharp(&asmRef));
  case ElementType::GenericInst:
    if (ty->element && ty->element->kind == ElementType::ValueType)
      return clrir::ValueType::get(&ctx, ty->formatCSharp(&asmRef));
    return RefType::get(&ctx, ty->formatCSharp(&asmRef));
  default:
    return RefType::get(&ctx, ty->formatCSharp(&asmRef));
  }
}

namespace {

/// Coerce an MLIR SSA value to `targetTy` cleanly for stack merges / ops.
Value coerceValue(OpBuilder &b, Location loc, Value v, Type targetTy) {
  if (!v) {
    if (auto it = dyn_cast<IntegerType>(targetTy))
      return b.create<arith::ConstantIntOp>(loc, 0, it.getWidth());
    if (auto ft = dyn_cast<FloatType>(targetTy))
      return b.create<arith::ConstantFloatOp>(
          loc, ft, APFloat::getZero(ft.getFloatSemantics()));
    if (auto rt = dyn_cast<RefType>(targetTy))
      return b.create<clrir::NullOp>(loc, rt);
    return b.create<clrir::NullOp>(loc, RefType::get(b.getContext(), "object"));
  }
  if (v.getType() == targetTy)
    return v;
  if (auto srcI = dyn_cast<IntegerType>(v.getType())) {
    if (auto dstI = dyn_cast<IntegerType>(targetTy)) {
      if (srcI.getWidth() < dstI.getWidth())
        return b.create<arith::ExtSIOp>(loc, dstI, v);
      if (srcI.getWidth() > dstI.getWidth())
        return b.create<arith::TruncIOp>(loc, dstI, v);
    }
    if (auto dstF = dyn_cast<FloatType>(targetTy))
      return b.create<arith::SIToFPOp>(loc, dstF, v);
  }
  if (auto srcF = dyn_cast<FloatType>(v.getType())) {
    if (auto dstF = dyn_cast<FloatType>(targetTy)) {
      if (srcF.getWidth() < dstF.getWidth())
        return b.create<arith::ExtFOp>(loc, dstF, v);
      if (srcF.getWidth() > dstF.getWidth())
        return b.create<arith::TruncFOp>(loc, dstF, v);
    }
    if (auto dstI = dyn_cast<IntegerType>(targetTy))
      return b.create<arith::FPToSIOp>(loc, dstI, v);
  }
  // Fallback: clr.conv for ref/value/pointer conversions
  return b.create<clrir::ConvOp>(loc, targetTy, v, b.getStringAttr("cast"),
                                 b.getBoolAttr(false), b.getBoolAttr(false));
}

/// Promote a binary arithmetic pair to a common numeric type.
std::pair<Value, Value> harmonizeNumeric(OpBuilder &b, Location loc, Value lhs,
                                         Value rhs) {
  if (lhs.getType() == rhs.getType())
    return {lhs, rhs};
  if (isa<Float64Type>(lhs.getType()) || isa<Float64Type>(rhs.getType())) {
    auto f64 = b.getF64Type();
    return {coerceValue(b, loc, lhs, f64), coerceValue(b, loc, rhs, f64)};
  }
  if (isa<Float32Type>(lhs.getType()) || isa<Float32Type>(rhs.getType())) {
    auto f32 = b.getF32Type();
    return {coerceValue(b, loc, lhs, f32), coerceValue(b, loc, rhs, f32)};
  }
  auto lI = dyn_cast<IntegerType>(lhs.getType());
  auto rI = dyn_cast<IntegerType>(rhs.getType());
  if (lI && rI) {
    unsigned w = std::max(lI.getWidth(), rI.getWidth());
    auto iW = b.getIntegerType(w);
    return {coerceValue(b, loc, lhs, iW), coerceValue(b, loc, rhs, iW)};
  }
  if (lI && !rI)
    return {lhs, coerceValue(b, loc, rhs, lI)};
  if (!lI && rI)
    return {coerceValue(b, loc, lhs, rI), rhs};
  return {lhs, coerceValue(b, loc, rhs, lhs.getType())};
}

/// Convert a stack value to an i1 boolean for brtrue/brfalse.
Value toBoolI1(OpBuilder &b, Location loc, Value v) {
  if (auto it = dyn_cast<IntegerType>(v.getType())) {
    if (it.getWidth() == 1)
      return v;
    Value zero = b.create<arith::ConstantIntOp>(loc, 0, it.getWidth());
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, v, zero);
  }
  if (auto ft = dyn_cast<FloatType>(v.getType())) {
    Value zero = b.create<arith::ConstantFloatOp>(
        loc, ft, APFloat::getZero(ft.getFloatSemantics()));
    return b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::ONE, v, zero);
  }
  // Reference / pointer: compare against null
  Value nullVal = b.create<clrir::NullOp>(
      loc, isa<RefType>(v.getType()) ? cast<RefType>(v.getType())
                                     : RefType::get(b.getContext(), "object"));
  Value vRef = coerceValue(b, loc, v, nullVal.getType());
  Value vInt = b.create<clrir::ConvOp>(loc, b.getI64Type(), vRef,
                                       b.getStringAttr("ptr_to_i64"),
                                       b.getBoolAttr(true), b.getBoolAttr(false));
  Value zero = b.create<arith::ConstantIntOp>(loc, 0, 64);
  return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, vInt, zero);
}

/// Decode callee signature for a MethodDef, MemberRef, MethodSpec, or StandAloneSig token.
bool resolveCallSig(const Assembly &asmRef, uint32_t token, MethodSig &sig,
                    std::string &calleeName) {
  calleeName = asmRef.formatTokenCSharp(token);
  TableId tid = tokenTable(token);
  uint32_t rid = tokenRid(token);
  if (tid == TableId::MethodDef)
    return asmRef.decodeMethodDefSig(rid, sig);
  if (tid == TableId::MemberRef)
    return asmRef.decodeMemberRefMethodSig(rid, sig);
  if (tid == TableId::MethodSpec) {
    if (rid > 0 && rid < asmRef.methodSpecs().size()) {
      uint32_t baseTok = asmRef.methodSpecs()[rid].methodTok;
      std::string dummy;
      return resolveCallSig(asmRef, baseTok, sig, dummy);
    }
  }
  if (tid == TableId::StandAloneSig) {
    if (rid > 0 && rid < asmRef.standAloneSigs().size())
      return decodeMethodSig(asmRef.getBlob(asmRef.standAloneSigs()[rid].sigBlob),
                             sig);
  }
  return false;
}

/// Decode field type for a Field or MemberRef token.
Type resolveFieldMlirType(MLIRContext &ctx, const Assembly &asmRef,
                          uint32_t token) {
  FieldSig fsig;
  TableId tid = tokenTable(token);
  uint32_t rid = tokenRid(token);
  if (tid == TableId::Field && asmRef.decodeFieldDefSig(rid, fsig))
    return clrTypeToMlir(ctx, fsig.type.get(), asmRef);
  if (tid == TableId::MemberRef && asmRef.decodeMemberRefFieldSig(rid, fsig))
    return clrTypeToMlir(ctx, fsig.type.get(), asmRef);
  return RefType::get(&ctx, "object");
}

struct MethodLifter {
  MLIRContext &ctx;
  const Assembly &asmRef;
  uint32_t methodRid;
  const MethodDefRow &method;
  MethodSig sig;
  MethodBody body;
  std::vector<CilInstruction> insns;
  std::map<uint32_t, size_t> offToIdx;

  // Block layout
  std::vector<uint32_t> blockStarts;
  std::map<uint32_t, Block *> offToBlock;
  std::map<uint32_t, std::vector<Type>> blockEntryStackTypes;

  // Locals & args
  LocalVarSig localSig;
  std::vector<Value> argSlots; // if arg is written/address-taken, else direct BlockArgument
  std::vector<bool> argIsSlot;
  std::vector<Value> localSlots;
  std::vector<Type> localMlirTypes;
  Type retMlirType;

  MethodLifter(MLIRContext &ctx, const Assembly &asmRef, uint32_t rid,
               const MethodDefRow &m, MethodSig s, MethodBody b)
      : ctx(ctx), asmRef(asmRef), methodRid(rid), method(m), sig(std::move(s)),
        body(std::move(b)) {}

  void discoverBlocks() {
    insns = decodeCil(body.code);
    for (size_t i = 0; i < insns.size(); ++i)
      offToIdx[insns[i].offset] = i;

    std::set<uint32_t> leaders;
    if (!insns.empty())
      leaders.insert(insns[0].offset);

    for (size_t i = 0; i < insns.size(); ++i) {
      const auto &in = insns[i];
      if (in.operandKind == CilOperandKind::ShortBr ||
          in.operandKind == CilOperandKind::Br) {
        if (in.immInt >= 0)
          leaders.insert(static_cast<uint32_t>(in.immInt));
        if (i + 1 < insns.size())
          leaders.insert(insns[i + 1].offset);
      } else if (in.operandKind == CilOperandKind::Switch) {
        for (uint32_t tgt : in.switchTargets)
          leaders.insert(tgt);
        if (i + 1 < insns.size())
          leaders.insert(insns[i + 1].offset);
      } else if (in.flow == CilFlowKind::Return || in.flow == CilFlowKind::Throw) {
        if (i + 1 < insns.size())
          leaders.insert(insns[i + 1].offset);
      }
    }

    for (const auto &ec : body.ehClauses) {
      leaders.insert(ec.tryOffset);
      leaders.insert(ec.tryOffset + ec.tryLength);
      leaders.insert(ec.handlerOffset);
      leaders.insert(ec.handlerOffset + ec.handlerLength);
      if (ec.kind == ExceptionClauseKind::Filter)
        leaders.insert(ec.filterOffset);
    }

    for (uint32_t off : leaders) {
      if (offToIdx.count(off))
        blockStarts.push_back(off);
    }
    if (blockStarts.empty() && !insns.empty())
      blockStarts.push_back(insns[0].offset);
  }

  /// Build the FuncOp inside `mod`.
  func::FuncOp lift(ModuleOp mod) {
    discoverBlocks();
    OpBuilder b(&ctx);
    Location loc = b.getUnknownLoc();

    // Build function parameter types (including `this` if hasThis && !explicitThis)
    SmallVector<Type> paramTypes;
    SmallVector<std::string> paramNames;
    if (sig.hasThis && !sig.explicitThis) {
      std::string ownerName =
          method.ownerTypeRid ? asmRef.typeDefFullName(method.ownerTypeRid) : "object";
      paramTypes.push_back(RefType::get(&ctx, ownerName));
      paramNames.push_back("this");
    }
    std::map<uint16_t, std::string> metaParamNames;
    for (uint32_t p = method.paramList;
         p < method.paramEnd && p < asmRef.params().size(); ++p)
      metaParamNames[asmRef.params()[p].sequence] = asmRef.params()[p].name;

    for (size_t i = 0; i < sig.params.size(); ++i) {
      paramTypes.push_back(clrTypeToMlir(ctx, sig.params[i].get(), asmRef));
      auto it = metaParamNames.find(static_cast<uint16_t>(i + 1));
      if (it != metaParamNames.end() && !it->second.empty())
        paramNames.push_back(it->second);
      else
        paramNames.push_back("arg" + std::to_string(i));
    }

    SmallVector<Type> resTypes;
    if (sig.returnType && !sig.returnType->isVoid()) {
      retMlirType = clrTypeToMlir(ctx, sig.returnType.get(), asmRef);
      resTypes.push_back(retMlirType);
    }

    std::string funcName = asmRef.formatTokenCSharp(
        makeToken(TableId::MethodDef, methodRid));
    auto funcType = b.getFunctionType(paramTypes, resTypes);
    b.setInsertionPointToEnd(mod.getBody());
    auto funcOp = b.create<func::FuncOp>(loc, funcName, funcType);

    // Attach metadata attributes
    funcOp->setAttr("clr.token",
                    b.getUI32IntegerAttr(makeToken(TableId::MethodDef, methodRid)));
    SmallVector<Attribute> pNameAttrs;
    for (const auto &pn : paramNames)
      pNameAttrs.push_back(b.getStringAttr(pn));
    funcOp->setAttr("clr.param_names", b.getArrayAttr(pNameAttrs));
    if (sig.returnType)
      funcOp->setAttr("clr.return_type",
                      b.getStringAttr(sig.returnType->formatCSharp(&asmRef)));

    // Attach EH clauses as an attribute for the pseudo-C# printer
    if (!body.ehClauses.empty()) {
      SmallVector<Attribute> ehAttrs;
      for (const auto &ec : body.ehClauses) {
        std::string kindStr = "catch";
        if (ec.kind == ExceptionClauseKind::Finally) kindStr = "finally";
        else if (ec.kind == ExceptionClauseKind::Fault) kindStr = "fault";
        else if (ec.kind == ExceptionClauseKind::Filter) kindStr = "filter";
        SmallVector<NamedAttribute> fields;
        fields.push_back(b.getNamedAttr("kind", b.getStringAttr(kindStr)));
        fields.push_back(b.getNamedAttr("tryStart", b.getUI32IntegerAttr(ec.tryOffset)));
        fields.push_back(b.getNamedAttr("tryEnd", b.getUI32IntegerAttr(ec.tryOffset + ec.tryLength)));
        fields.push_back(b.getNamedAttr("handlerStart", b.getUI32IntegerAttr(ec.handlerOffset)));
        fields.push_back(b.getNamedAttr("handlerEnd", b.getUI32IntegerAttr(ec.handlerOffset + ec.handlerLength)));
        if (ec.kind == ExceptionClauseKind::Catch)
          fields.push_back(b.getNamedAttr("catchType", b.getStringAttr(asmRef.formatTokenCSharp(ec.classToken))));
        if (ec.kind == ExceptionClauseKind::Filter)
          fields.push_back(b.getNamedAttr("filterStart", b.getUI32IntegerAttr(ec.filterOffset)));
        ehAttrs.push_back(b.getDictionaryAttr(fields));
      }
      funcOp->setAttr("clr.eh", b.getArrayAttr(ehAttrs));
    }

    // Create entry prologue block + one block per CIL leader
    Block *prologue = funcOp.addEntryBlock();
    for (uint32_t off : blockStarts) {
      Block *blk = funcOp.addBlock();
      offToBlock[off] = blk;
    }

    // Decode local variables
    if (body.localVarSigTok != 0)
      asmRef.decodeLocals(body.localVarSigTok, localSig);

    const MethodDebugInfo *dbg = asmRef.debugInfoForMethod(methodRid);
    std::map<uint16_t, std::string> dbgLocalNames;
    if (dbg) {
      for (const auto &ln : dbg->locals)
        if (!ln.name.empty())
          dbgLocalNames[ln.index] = ln.name;
    }

    // Check which arguments are mutated or address-taken
    argIsSlot.assign(paramTypes.size(), false);
    for (const auto &in : insns) {
      if (in.opcode == CilOpcode::Starg_S || in.opcode == CilOpcode::Starg ||
          in.opcode == CilOpcode::Ldarga_S || in.opcode == CilOpcode::Ldarga) {
        if (in.immInt >= 0 && static_cast<size_t>(in.immInt) < argIsSlot.size())
          argIsSlot[static_cast<size_t>(in.immInt)] = true;
      }
    }

    // Populate prologue: allocate slots for locals and mutated args, then branch to block 0
    b.setInsertionPointToEnd(prologue);
    argSlots.resize(paramTypes.size());
    for (size_t i = 0; i < paramTypes.size(); ++i) {
      if (argIsSlot[i]) {
        std::string tStr = (i == 0 && sig.hasThis && !sig.explicitThis)
                               ? "this"
                               : (i - (sig.hasThis && !sig.explicitThis ? 1 : 0) < sig.params.size()
                                      ? sig.params[i - (sig.hasThis && !sig.explicitThis ? 1 : 0)]->formatCSharp(&asmRef)
                                      : "object");
        auto slot = b.create<clrir::LocalAllocOp>(
            loc, ByRefType::get(&ctx, tStr),
            b.getUI32IntegerAttr(static_cast<uint32_t>(10000 + i)),
            b.getStringAttr(paramNames[i]), b.getStringAttr(tStr));
        b.create<clrir::LocalStoreOp>(loc, slot, prologue->getArgument(i));
        argSlots[i] = slot;
      } else {
        argSlots[i] = prologue->getArgument(i);
      }
    }

    localSlots.resize(localSig.locals.size());
    localMlirTypes.resize(localSig.locals.size());
    for (size_t i = 0; i < localSig.locals.size(); ++i) {
      std::string tStr =
          localSig.locals[i] ? localSig.locals[i]->formatCSharp(&asmRef) : "object";
      std::string lName = dbgLocalNames.count(static_cast<uint16_t>(i))
                              ? dbgLocalNames[static_cast<uint16_t>(i)]
                              : ("v" + std::to_string(i));
      localMlirTypes[i] = clrTypeToMlir(ctx, localSig.locals[i].get(), asmRef);
      localSlots[i] = b.create<clrir::LocalAllocOp>(
          loc, ByRefType::get(&ctx, tStr),
          b.getUI32IntegerAttr(static_cast<uint32_t>(i)),
          b.getStringAttr(lName), b.getStringAttr(tStr));
    }

    if (blockStarts.empty()) {
      if (retMlirType)
        b.create<func::ReturnOp>(loc, coerceValue(b, loc, Value{}, retMlirType));
      else
        b.create<func::ReturnOp>(loc);
      return funcOp;
    }

    b.create<cf::BranchOp>(loc, offToBlock[blockStarts[0]]);

    // Map catch/filter handler entry blocks so they start with the exception on stack
    std::map<uint32_t, std::string> catchEntryType;
    for (const auto &ec : body.ehClauses) {
      if (ec.kind == ExceptionClauseKind::Catch)
        catchEntryType[ec.handlerOffset] = asmRef.formatTokenCSharp(ec.classToken);
      else if (ec.kind == ExceptionClauseKind::Filter) {
        catchEntryType[ec.filterOffset] = "Exception";
        catchEntryType[ec.handlerOffset] = "Exception";
      }
    }

    // Worklist-driven block lifting with stack-to-block-argument propagation
    std::set<uint32_t> queued;
    std::queue<uint32_t> worklist;
    auto scheduleBlock = [&](uint32_t targetOff, const SmallVector<Value> &stack,
                             OpBuilder &brBuilder, Location brLoc) -> SmallVector<Value> {
      auto blkIt = offToBlock.find(targetOff);
      if (blkIt == offToBlock.end())
        return {};
      Block *tgt = blkIt->second;
      auto &expected = blockEntryStackTypes[targetOff];
      if (!queued.count(targetOff)) {
        queued.insert(targetOff);
        expected.clear();
        for (Value v : stack) {
          expected.push_back(v.getType());
          tgt->addArgument(v.getType(), brLoc);
        }
        worklist.push(targetOff);
        return stack;
      }
      // Coerce stack values to existing block argument types
      SmallVector<Value> args;
      for (size_t i = 0; i < expected.size(); ++i) {
        Value v = i < stack.size() ? stack[i] : Value{};
        args.push_back(coerceValue(brBuilder, brLoc, v, expected[i]));
      }
      return args;
    };

    queued.insert(blockStarts[0]);
    worklist.push(blockStarts[0]);
    // Also queue all EH handlers (catch/finally/fault/filter) so they are always lifted
    for (const auto &ec : body.ehClauses) {
      if (offToBlock.count(ec.handlerOffset) && !queued.count(ec.handlerOffset)) {
        queued.insert(ec.handlerOffset);
        worklist.push(ec.handlerOffset);
      }
      if (ec.kind == ExceptionClauseKind::Filter &&
          offToBlock.count(ec.filterOffset) && !queued.count(ec.filterOffset)) {
        queued.insert(ec.filterOffset);
        worklist.push(ec.filterOffset);
      }
    }

    // Build leader index map for finding block end
    std::set<uint32_t> leaderSet(blockStarts.begin(), blockStarts.end());

    while (!worklist.empty()) {
      uint32_t startOff = worklist.front();
      worklist.pop();
      Block *blk = offToBlock[startOff];
      b.setInsertionPointToEnd(blk);

      SmallVector<Value> stack;
      for (BlockArgument ba : blk->getArguments())
        stack.push_back(ba);

      if (auto cit = catchEntryType.find(startOff); cit != catchEntryType.end()) {
        auto exTy = RefType::get(&ctx, cit->second);
        stack.push_back(b.create<clrir::CatchEntryOp>(loc, exTy, b.getStringAttr(cit->second)));
      }

      auto pop = [&]() -> Value {
        if (stack.empty())
          return b.create<arith::ConstantIntOp>(loc, 0, 32);
        Value v = stack.back();
        stack.pop_back();
        return v;
      };

      size_t idx = offToIdx[startOff];
      bool terminated = false;
      std::string constrainedPrefix;

      while (idx < insns.size()) {
        if (idx > offToIdx[startOff] && leaderSet.count(insns[idx].offset))
          break;
        const auto &in = insns[idx++];
        Location iLoc = NameLoc::get(
            b.getStringAttr("IL_" + llvm::utohexstr(in.offset, true)), loc);

        auto emitBranch = [&](uint32_t tgtOff) {
          if (offToBlock.count(tgtOff)) {
            auto args = scheduleBlock(tgtOff, stack, b, iLoc);
            b.create<cf::BranchOp>(iLoc, offToBlock[tgtOff], args);
          } else if (retMlirType) {
            b.create<func::ReturnOp>(iLoc, coerceValue(b, iLoc, Value{}, retMlirType));
          } else {
            b.create<func::ReturnOp>(iLoc);
          }
          terminated = true;
        };

        auto emitCondBranch = [&](Value condI1, uint32_t trueOff) {
          uint32_t falseOff = (idx < insns.size()) ? insns[idx].offset : trueOff;
          Block *tBlk = offToBlock.count(trueOff) ? offToBlock[trueOff] : blk;
          Block *fBlk = offToBlock.count(falseOff) ? offToBlock[falseOff] : tBlk;
          auto tArgs = scheduleBlock(trueOff, stack, b, iLoc);
          auto fArgs = scheduleBlock(falseOff, stack, b, iLoc);
          b.create<cf::CondBranchOp>(iLoc, condI1, tBlk, tArgs, fBlk, fArgs);
          terminated = true;
        };

        auto emitLoadArg = [&](uint32_t aIdx) {
          if (aIdx < argSlots.size()) {
            if (argIsSlot[aIdx])
              stack.push_back(b.create<clrir::LocalLoadOp>(
                  iLoc, paramTypes[aIdx], argSlots[aIdx]));
            else
              stack.push_back(argSlots[aIdx]);
          } else {
            stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 0, 32));
          }
        };

        auto emitLoadLoc = [&](uint32_t lIdx) {
          if (lIdx < localSlots.size())
            stack.push_back(b.create<clrir::LocalLoadOp>(
                iLoc, localMlirTypes[lIdx], localSlots[lIdx]));
          else
            stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 0, 32));
        };

        auto emitStoreLoc = [&](uint32_t lIdx) {
          Value v = pop();
          if (lIdx < localSlots.size())
            b.create<clrir::LocalStoreOp>(
                iLoc, localSlots[lIdx], coerceValue(b, iLoc, v, localMlirTypes[lIdx]));
        };

        switch (in.opcode) {
        case CilOpcode::Nop:
        case CilOpcode::Break:
        case CilOpcode::Volatile:
        case CilOpcode::Tail:
        case CilOpcode::Readonly:
        case CilOpcode::Unaligned:
        case CilOpcode::No:
          break;
        case CilOpcode::Constrained:
          constrainedPrefix = asmRef.formatTokenCSharp(in.token);
          break;

        // Arguments
        case CilOpcode::Ldarg_0: emitLoadArg(0); break;
        case CilOpcode::Ldarg_1: emitLoadArg(1); break;
        case CilOpcode::Ldarg_2: emitLoadArg(2); break;
        case CilOpcode::Ldarg_3: emitLoadArg(3); break;
        case CilOpcode::Ldarg_S:
        case CilOpcode::Ldarg: emitLoadArg(static_cast<uint32_t>(in.immInt)); break;
        case CilOpcode::Ldarga_S:
        case CilOpcode::Ldarga: {
          uint32_t aIdx = static_cast<uint32_t>(in.immInt);
          if (aIdx < argSlots.size() && argIsSlot[aIdx])
            stack.push_back(argSlots[aIdx]);
          else
            stack.push_back(b.create<clrir::NullOp>(iLoc, RefType::get(&ctx, "object")));
          break;
        }
        case CilOpcode::Starg_S:
        case CilOpcode::Starg: {
          Value v = pop();
          uint32_t aIdx = static_cast<uint32_t>(in.immInt);
          if (aIdx < argSlots.size() && argIsSlot[aIdx])
            b.create<clrir::LocalStoreOp>(
                iLoc, argSlots[aIdx], coerceValue(b, iLoc, v, paramTypes[aIdx]));
          break;
        }

        // Locals
        case CilOpcode::Ldloc_0: emitLoadLoc(0); break;
        case CilOpcode::Ldloc_1: emitLoadLoc(1); break;
        case CilOpcode::Ldloc_2: emitLoadLoc(2); break;
        case CilOpcode::Ldloc_3: emitLoadLoc(3); break;
        case CilOpcode::Ldloc_S:
        case CilOpcode::Ldloc: emitLoadLoc(static_cast<uint32_t>(in.immInt)); break;
        case CilOpcode::Ldloca_S:
        case CilOpcode::Ldloca: {
          uint32_t lIdx = static_cast<uint32_t>(in.immInt);
          if (lIdx < localSlots.size())
            stack.push_back(localSlots[lIdx]);
          else
            stack.push_back(b.create<clrir::NullOp>(iLoc, RefType::get(&ctx, "object")));
          break;
        }
        case CilOpcode::Stloc_0: emitStoreLoc(0); break;
        case CilOpcode::Stloc_1: emitStoreLoc(1); break;
        case CilOpcode::Stloc_2: emitStoreLoc(2); break;
        case CilOpcode::Stloc_3: emitStoreLoc(3); break;
        case CilOpcode::Stloc_S:
        case CilOpcode::Stloc: emitStoreLoc(static_cast<uint32_t>(in.immInt)); break;

        // Constants
        case CilOpcode::Ldnull:
          stack.push_back(b.create<clrir::NullOp>(iLoc, RefType::get(&ctx, "object")));
          break;
        case CilOpcode::Ldc_I4_M1:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, -1, 32));
          break;
        case CilOpcode::Ldc_I4_0:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 0, 32));
          break;
        case CilOpcode::Ldc_I4_1:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 1, 32));
          break;
        case CilOpcode::Ldc_I4_2:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 2, 32));
          break;
        case CilOpcode::Ldc_I4_3:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 3, 32));
          break;
        case CilOpcode::Ldc_I4_4:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 4, 32));
          break;
        case CilOpcode::Ldc_I4_5:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 5, 32));
          break;
        case CilOpcode::Ldc_I4_6:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 6, 32));
          break;
        case CilOpcode::Ldc_I4_7:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 7, 32));
          break;
        case CilOpcode::Ldc_I4_8:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, 8, 32));
          break;
        case CilOpcode::Ldc_I4_S:
        case CilOpcode::Ldc_I4:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, in.immInt, 32));
          break;
        case CilOpcode::Ldc_I8:
          stack.push_back(b.create<arith::ConstantIntOp>(iLoc, in.immInt, 64));
          break;
        case CilOpcode::Ldc_R4:
          stack.push_back(b.create<arith::ConstantFloatOp>(
              iLoc, b.getF32Type(), APFloat(static_cast<float>(in.immFloat))));
          break;
        case CilOpcode::Ldc_R8:
          stack.push_back(b.create<arith::ConstantFloatOp>(
              iLoc, b.getF64Type(), APFloat(in.immFloat)));
          break;
        case CilOpcode::Ldstr: {
          std::string s = asmRef.getUserString(tokenRid(in.token));
          stack.push_back(b.create<clrir::LdstrOp>(
              iLoc, RefType::get(&ctx, "string"), b.getStringAttr(s),
              b.getUI32IntegerAttr(in.token)));
          break;
        }
        case CilOpcode::Ldtoken: {
          std::string sym = asmRef.formatTokenCSharp(in.token);
          stack.push_back(b.create<clrir::LdtokenOp>(
              iLoc, clrir::ValueType::get(&ctx, "RuntimeHandle"),
              b.getUI32IntegerAttr(in.token), b.getStringAttr(sym)));
          break;
        }
        case CilOpcode::Ldftn: {
          stack.push_back(b.create<clrir::LdftnOp>(
              iLoc, b.getI64Type(), Value{},
              b.getStringAttr(asmRef.formatTokenCSharp(in.token)),
              b.getUI32IntegerAttr(in.token), b.getBoolAttr(false)));
          break;
        }
        case CilOpcode::Ldvirtftn: {
          Value obj = pop();
          stack.push_back(b.create<clrir::LdftnOp>(
              iLoc, b.getI64Type(), obj,
              b.getStringAttr(asmRef.formatTokenCSharp(in.token)),
              b.getUI32IntegerAttr(in.token), b.getBoolAttr(true)));
          break;
        }
        case CilOpcode::Sizeof:
          stack.push_back(b.create<clrir::SizeofOp>(
              iLoc, b.getI32Type(),
              b.getStringAttr(asmRef.formatTokenCSharp(in.token))));
          break;

        // Stack ops
        case CilOpcode::Dup: {
          Value v = pop();
          stack.push_back(v);
          stack.push_back(v);
          break;
        }
        case CilOpcode::Pop:
          (void)pop();
          break;

        // Arithmetic & bitwise
        case CilOpcode::Add:
        case CilOpcode::Sub:
        case CilOpcode::Mul:
        case CilOpcode::Div:
        case CilOpcode::Div_Un:
        case CilOpcode::Rem:
        case CilOpcode::Rem_Un: {
          Value rhs = pop(), lhs = pop();
          auto [l, r] = harmonizeNumeric(b, iLoc, lhs, rhs);
          if (isa<FloatType>(l.getType())) {
            switch (in.opcode) {
            case CilOpcode::Add: stack.push_back(b.create<arith::AddFOp>(iLoc, l, r)); break;
            case CilOpcode::Sub: stack.push_back(b.create<arith::SubFOp>(iLoc, l, r)); break;
            case CilOpcode::Mul: stack.push_back(b.create<arith::MulFOp>(iLoc, l, r)); break;
            case CilOpcode::Div:
            case CilOpcode::Div_Un: stack.push_back(b.create<arith::DivFOp>(iLoc, l, r)); break;
            default: stack.push_back(b.create<arith::RemFOp>(iLoc, l, r)); break;
            }
          } else {
            if (!isa<IntegerType>(l.getType())) {
              l = coerceValue(b, iLoc, l, b.getI64Type());
              r = coerceValue(b, iLoc, r, b.getI64Type());
            }
            switch (in.opcode) {
            case CilOpcode::Add: stack.push_back(b.create<arith::AddIOp>(iLoc, l, r)); break;
            case CilOpcode::Sub: stack.push_back(b.create<arith::SubIOp>(iLoc, l, r)); break;
            case CilOpcode::Mul: stack.push_back(b.create<arith::MulIOp>(iLoc, l, r)); break;
            case CilOpcode::Div: stack.push_back(b.create<arith::DivSIOp>(iLoc, l, r)); break;
            case CilOpcode::Div_Un: stack.push_back(b.create<arith::DivUIOp>(iLoc, l, r)); break;
            case CilOpcode::Rem: stack.push_back(b.create<arith::RemSIOp>(iLoc, l, r)); break;
            default: stack.push_back(b.create<arith::RemUIOp>(iLoc, l, r)); break;
            }
          }
          break;
        }
        case CilOpcode::And:
        case CilOpcode::Or:
        case CilOpcode::Xor:
        case CilOpcode::Shl:
        case CilOpcode::Shr:
        case CilOpcode::Shr_Un: {
          Value rhs = pop(), lhs = pop();
          auto [l, r] = harmonizeNumeric(b, iLoc, lhs, rhs);
          if (!isa<IntegerType>(l.getType())) {
            l = coerceValue(b, iLoc, l, b.getI32Type());
            r = coerceValue(b, iLoc, r, b.getI32Type());
          }
          switch (in.opcode) {
          case CilOpcode::And: stack.push_back(b.create<arith::AndIOp>(iLoc, l, r)); break;
          case CilOpcode::Or: stack.push_back(b.create<arith::OrIOp>(iLoc, l, r)); break;
          case CilOpcode::Xor: stack.push_back(b.create<arith::XOrIOp>(iLoc, l, r)); break;
          case CilOpcode::Shl: stack.push_back(b.create<arith::ShLIOp>(iLoc, l, r)); break;
          case CilOpcode::Shr: stack.push_back(b.create<arith::ShRSIOp>(iLoc, l, r)); break;
          default: stack.push_back(b.create<arith::ShRUIOp>(iLoc, l, r)); break;
          }
          break;
        }
        case CilOpcode::Neg: {
          Value v = pop();
          if (isa<FloatType>(v.getType())) {
            stack.push_back(b.create<arith::NegFOp>(iLoc, v));
          } else {
            auto it = dyn_cast<IntegerType>(v.getType());
            if (!it) {
              v = coerceValue(b, iLoc, v, b.getI32Type());
              it = b.getI32Type();
            }
            Value zero = b.create<arith::ConstantIntOp>(iLoc, 0, it.getWidth());
            stack.push_back(b.create<arith::SubIOp>(iLoc, zero, v));
          }
          break;
        }
        case CilOpcode::Not: {
          Value v = pop();
          auto it = dyn_cast<IntegerType>(v.getType());
          if (!it) {
            v = coerceValue(b, iLoc, v, b.getI32Type());
            it = b.getI32Type();
          }
          Value allOnes = b.create<arith::ConstantIntOp>(iLoc, -1, it.getWidth());
          stack.push_back(b.create<arith::XOrIOp>(iLoc, v, allOnes));
          break;
        }
        case CilOpcode::Add_Ovf:
        case CilOpcode::Add_Ovf_Un:
        case CilOpcode::Sub_Ovf:
        case CilOpcode::Sub_Ovf_Un:
        case CilOpcode::Mul_Ovf:
        case CilOpcode::Mul_Ovf_Un: {
          Value rhs = pop(), lhs = pop();
          auto [l, r] = harmonizeNumeric(b, iLoc, lhs, rhs);
          bool isUn = (in.opcode == CilOpcode::Add_Ovf_Un ||
                       in.opcode == CilOpcode::Sub_Ovf_Un ||
                       in.opcode == CilOpcode::Mul_Ovf_Un);
          const char *opStr = (in.opcode == CilOpcode::Add_Ovf || in.opcode == CilOpcode::Add_Ovf_Un)
                                  ? "add"
                                  : ((in.opcode == CilOpcode::Sub_Ovf || in.opcode == CilOpcode::Sub_Ovf_Un)
                                         ? "sub"
                                         : "mul");
          stack.push_back(b.create<clrir::OvfArithOp>(
              iLoc, l.getType(), l, r, b.getStringAttr(opStr), b.getBoolAttr(isUn)));
          break;
        }

        // Comparisons (push i32 0 or 1)
        case CilOpcode::Ceq:
        case CilOpcode::Cgt:
        case CilOpcode::Cgt_Un:
        case CilOpcode::Clt:
        case CilOpcode::Clt_Un: {
          Value rhs = pop(), lhs = pop();
          Value cmpI1;
          if (isa<FloatType>(lhs.getType()) || isa<FloatType>(rhs.getType())) {
            auto [l, r] = harmonizeNumeric(b, iLoc, lhs, rhs);
            arith::CmpFPredicate pred = arith::CmpFPredicate::OEQ;
            if (in.opcode == CilOpcode::Cgt) pred = arith::CmpFPredicate::OGT;
            else if (in.opcode == CilOpcode::Cgt_Un) pred = arith::CmpFPredicate::UGT;
            else if (in.opcode == CilOpcode::Clt) pred = arith::CmpFPredicate::OLT;
            else if (in.opcode == CilOpcode::Clt_Un) pred = arith::CmpFPredicate::ULT;
            cmpI1 = b.create<arith::CmpFOp>(iLoc, pred, l, r);
          } else {
            auto [l, r] = harmonizeNumeric(b, iLoc, lhs, rhs);
            if (!isa<IntegerType>(l.getType())) {
              l = coerceValue(b, iLoc, l, b.getI64Type());
              r = coerceValue(b, iLoc, r, b.getI64Type());
            }
            arith::CmpIPredicate pred = arith::CmpIPredicate::eq;
            if (in.opcode == CilOpcode::Cgt) pred = arith::CmpIPredicate::sgt;
            else if (in.opcode == CilOpcode::Cgt_Un) pred = arith::CmpIPredicate::ugt;
            else if (in.opcode == CilOpcode::Clt) pred = arith::CmpIPredicate::slt;
            else if (in.opcode == CilOpcode::Clt_Un) pred = arith::CmpIPredicate::ult;
            cmpI1 = b.create<arith::CmpIOp>(iLoc, pred, l, r);
          }
          stack.push_back(b.create<arith::ExtUIOp>(iLoc, b.getI32Type(), cmpI1));
          break;
        }

        // Conversions
        case CilOpcode::Conv_I1:
        case CilOpcode::Conv_U1:
        case CilOpcode::Conv_I2:
        case CilOpcode::Conv_U2:
        case CilOpcode::Conv_I4:
        case CilOpcode::Conv_U4:
        case CilOpcode::Conv_I8:
        case CilOpcode::Conv_U8:
        case CilOpcode::Conv_I:
        case CilOpcode::Conv_U:
        case CilOpcode::Conv_R4:
        case CilOpcode::Conv_R8:
        case CilOpcode::Conv_R_Un:
        case CilOpcode::Conv_Ovf_I1:
        case CilOpcode::Conv_Ovf_U1:
        case CilOpcode::Conv_Ovf_I2:
        case CilOpcode::Conv_Ovf_U2:
        case CilOpcode::Conv_Ovf_I4:
        case CilOpcode::Conv_Ovf_U4:
        case CilOpcode::Conv_Ovf_I8:
        case CilOpcode::Conv_Ovf_U8:
        case CilOpcode::Conv_Ovf_I:
        case CilOpcode::Conv_Ovf_U:
        case CilOpcode::Conv_Ovf_I1_Un:
        case CilOpcode::Conv_Ovf_U1_Un:
        case CilOpcode::Conv_Ovf_I2_Un:
        case CilOpcode::Conv_Ovf_U2_Un:
        case CilOpcode::Conv_Ovf_I4_Un:
        case CilOpcode::Conv_Ovf_U4_Un:
        case CilOpcode::Conv_Ovf_I8_Un:
        case CilOpcode::Conv_Ovf_U8_Un:
        case CilOpcode::Conv_Ovf_I_Un:
        case CilOpcode::Conv_Ovf_U_Un: {
          Value v = pop();
          const auto &info = getOpcodeInfo(in.opcode);
          llvm::StringRef mn(info.mnemonic);
          bool isOvf = mn.contains("ovf");
          bool isUn = mn.contains(".u") || mn.contains("_un");
          Type dstTy = b.getI32Type();
          if (mn.contains("i8") || mn.contains("u8") ||
              mn.ends_with(".i") || mn.ends_with(".u") || mn.contains(".i."))
            dstTy = b.getI64Type();
          else if (mn.contains("r4"))
            dstTy = b.getF32Type();
          else if (mn.contains("r8") || mn.contains("r.un"))
            dstTy = b.getF64Type();
          stack.push_back(b.create<clrir::ConvOp>(
              iLoc, dstTy, v, b.getStringAttr(mn), b.getBoolAttr(isUn),
              b.getBoolAttr(isOvf)));
          break;
        }

        // Control flow
        case CilOpcode::Br_S:
        case CilOpcode::Br:
          emitBranch(static_cast<uint32_t>(in.immInt));
          break;
        case CilOpcode::Brfalse_S:
        case CilOpcode::Brfalse: {
          Value v = pop();
          Value nz = toBoolI1(b, iLoc, v);
          Value one = b.create<arith::ConstantIntOp>(iLoc, 1, 1);
          Value isZero = b.create<arith::XOrIOp>(iLoc, nz, one);
          emitCondBranch(isZero, static_cast<uint32_t>(in.immInt));
          break;
        }
        case CilOpcode::Brtrue_S:
        case CilOpcode::Brtrue: {
          Value v = pop();
          emitCondBranch(toBoolI1(b, iLoc, v), static_cast<uint32_t>(in.immInt));
          break;
        }
        case CilOpcode::Beq_S: case CilOpcode::Beq:
        case CilOpcode::Bge_S: case CilOpcode::Bge:
        case CilOpcode::Bgt_S: case CilOpcode::Bgt:
        case CilOpcode::Ble_S: case CilOpcode::Ble:
        case CilOpcode::Blt_S: case CilOpcode::Blt:
        case CilOpcode::Bne_Un_S: case CilOpcode::Bne_Un:
        case CilOpcode::Bge_Un_S: case CilOpcode::Bge_Un:
        case CilOpcode::Bgt_Un_S: case CilOpcode::Bgt_Un:
        case CilOpcode::Ble_Un_S: case CilOpcode::Ble_Un:
        case CilOpcode::Blt_Un_S: case CilOpcode::Blt_Un: {
          Value rhs = pop(), lhs = pop();
          Value cmpI1;
          if (isa<FloatType>(lhs.getType()) || isa<FloatType>(rhs.getType())) {
            auto [l, r] = harmonizeNumeric(b, iLoc, lhs, rhs);
            arith::CmpFPredicate pred = arith::CmpFPredicate::OEQ;
            switch (in.opcode) {
            case CilOpcode::Beq_S: case CilOpcode::Beq: pred = arith::CmpFPredicate::OEQ; break;
            case CilOpcode::Bge_S: case CilOpcode::Bge: pred = arith::CmpFPredicate::OGE; break;
            case CilOpcode::Bgt_S: case CilOpcode::Bgt: pred = arith::CmpFPredicate::OGT; break;
            case CilOpcode::Ble_S: case CilOpcode::Ble: pred = arith::CmpFPredicate::OLE; break;
            case CilOpcode::Blt_S: case CilOpcode::Blt: pred = arith::CmpFPredicate::OLT; break;
            case CilOpcode::Bne_Un_S: case CilOpcode::Bne_Un: pred = arith::CmpFPredicate::UNE; break;
            case CilOpcode::Bge_Un_S: case CilOpcode::Bge_Un: pred = arith::CmpFPredicate::UGE; break;
            case CilOpcode::Bgt_Un_S: case CilOpcode::Bgt_Un: pred = arith::CmpFPredicate::UGT; break;
            case CilOpcode::Ble_Un_S: case CilOpcode::Ble_Un: pred = arith::CmpFPredicate::ULE; break;
            default: pred = arith::CmpFPredicate::ULT; break;
            }
            cmpI1 = b.create<arith::CmpFOp>(iLoc, pred, l, r);
          } else {
            auto [l, r] = harmonizeNumeric(b, iLoc, lhs, rhs);
            if (!isa<IntegerType>(l.getType())) {
              l = coerceValue(b, iLoc, l, b.getI64Type());
              r = coerceValue(b, iLoc, r, b.getI64Type());
            }
            arith::CmpIPredicate pred = arith::CmpIPredicate::eq;
            switch (in.opcode) {
            case CilOpcode::Beq_S: case CilOpcode::Beq: pred = arith::CmpIPredicate::eq; break;
            case CilOpcode::Bge_S: case CilOpcode::Bge: pred = arith::CmpIPredicate::sge; break;
            case CilOpcode::Bgt_S: case CilOpcode::Bgt: pred = arith::CmpIPredicate::sgt; break;
            case CilOpcode::Ble_S: case CilOpcode::Ble: pred = arith::CmpIPredicate::sle; break;
            case CilOpcode::Blt_S: case CilOpcode::Blt: pred = arith::CmpIPredicate::slt; break;
            case CilOpcode::Bne_Un_S: case CilOpcode::Bne_Un: pred = arith::CmpIPredicate::ne; break;
            case CilOpcode::Bge_Un_S: case CilOpcode::Bge_Un: pred = arith::CmpIPredicate::uge; break;
            case CilOpcode::Bgt_Un_S: case CilOpcode::Bgt_Un: pred = arith::CmpIPredicate::ugt; break;
            case CilOpcode::Ble_Un_S: case CilOpcode::Ble_Un: pred = arith::CmpIPredicate::ule; break;
            default: pred = arith::CmpIPredicate::ult; break;
            }
            cmpI1 = b.create<arith::CmpIOp>(iLoc, pred, l, r);
          }
          emitCondBranch(cmpI1, static_cast<uint32_t>(in.immInt));
          break;
        }
        case CilOpcode::Switch: {
          Value idxVal = coerceValue(b, iLoc, pop(), b.getI32Type());
          uint32_t defaultOff =
              (idx < insns.size()) ? insns[idx].offset : startOff;
          Block *defBlk = offToBlock.count(defaultOff) ? offToBlock[defaultOff] : blk;
          auto defArgs = scheduleBlock(defaultOff, stack, b, iLoc);
          SmallVector<int32_t> caseValues;
          SmallVector<Block *> caseDests;
          SmallVector<SmallVector<Value>> caseArgStorage;
          SmallVector<ValueRange> caseOperands;
          for (size_t c = 0; c < in.switchTargets.size(); ++c) {
            uint32_t tgtOff = in.switchTargets[c];
            caseValues.push_back(static_cast<int32_t>(c));
            Block *cBlk = offToBlock.count(tgtOff) ? offToBlock[tgtOff] : defBlk;
            caseDests.push_back(cBlk);
            caseArgStorage.push_back(scheduleBlock(tgtOff, stack, b, iLoc));
          }
          for (auto &sv : caseArgStorage)
            caseOperands.push_back(sv);
          b.create<cf::SwitchOp>(iLoc, idxVal, defBlk, defArgs, caseValues,
                                 caseDests, caseOperands);
          terminated = true;
          break;
        }
        case CilOpcode::Ret: {
          if (retMlirType) {
            Value rv = coerceValue(b, iLoc, pop(), retMlirType);
            b.create<func::ReturnOp>(iLoc, rv);
          } else {
            b.create<func::ReturnOp>(iLoc);
          }
          terminated = true;
          break;
        }
        case CilOpcode::Throw: {
          Value ex = pop();
          b.create<clrir::ThrowOp>(iLoc, ex);
          terminated = true;
          break;
        }
        case CilOpcode::Rethrow:
          b.create<clrir::RethrowOp>(iLoc);
          terminated = true;
          break;
        case CilOpcode::Leave:
        case CilOpcode::Leave_S: {
          stack.clear(); // ECMA-335: leave empties the evaluation stack
          uint32_t tgtOff = static_cast<uint32_t>(in.immInt);
          if (offToBlock.count(tgtOff)) {
            scheduleBlock(tgtOff, stack, b, iLoc);
            b.create<clrir::LeaveOp>(iLoc, offToBlock[tgtOff]);
          } else if (retMlirType) {
            b.create<func::ReturnOp>(iLoc, coerceValue(b, iLoc, Value{}, retMlirType));
          } else {
            b.create<func::ReturnOp>(iLoc);
          }
          terminated = true;
          break;
        }
        case CilOpcode::Endfinally:
          b.create<clrir::EndfinallyOp>(iLoc);
          terminated = true;
          break;
        case CilOpcode::Endfilter: {
          Value dec = pop();
          b.create<clrir::EndfilterOp>(iLoc, dec);
          terminated = true;
          break;
        }

        // Calls
        case CilOpcode::Call:
        case CilOpcode::Callvirt:
        case CilOpcode::Newobj:
        case CilOpcode::Calli: {
          MethodSig csig;
          std::string calleeName;
          bool ok = resolveCallSig(asmRef, in.token, csig, calleeName);
          size_t nArgs = ok ? csig.params.size() : 0;
          bool hasReceiver =
              ok && csig.hasThis && !csig.explicitThis && in.opcode != CilOpcode::Newobj;
          size_t totalPop = nArgs + (hasReceiver ? 1 : 0) +
                            (in.opcode == CilOpcode::Calli ? 1 : 0);
          SmallVector<Value> args(totalPop);
          for (size_t k = totalPop; k > 0; --k)
            args[k - 1] = pop();

          SmallVector<Type> callResTypes;
          if (in.opcode == CilOpcode::Newobj) {
            std::string objType = "object";
            size_t dot = calleeName.rfind(".ctor");
            if (dot != std::string::npos && dot > 0)
              objType = calleeName.substr(0, dot - 1);
            callResTypes.push_back(RefType::get(&ctx, objType));
          } else if (ok && csig.returnType && !csig.returnType->isVoid()) {
            callResTypes.push_back(clrTypeToMlir(ctx, csig.returnType.get(), asmRef));
          }

          const char *kindStr =
              in.opcode == CilOpcode::Callvirt ? "callvirt"
              : in.opcode == CilOpcode::Newobj ? "newobj"
              : in.opcode == CilOpcode::Calli ? "calli"
                                              : "call";
          StringAttr constrAttr =
              constrainedPrefix.empty() ? StringAttr{} : b.getStringAttr(constrainedPrefix);
          constrainedPrefix.clear();
          auto callOp = b.create<clrir::CallOp>(
              iLoc, callResTypes, args, b.getStringAttr(calleeName),
              b.getStringAttr(kindStr), b.getUI32IntegerAttr(in.token), constrAttr);
          if (callOp.getNumResults() == 1)
            stack.push_back(callOp.getResult(0));
          break;
        }

        // Fields
        case CilOpcode::Ldfld: {
          Value obj = pop();
          Type fTy = resolveFieldMlirType(ctx, asmRef, in.token);
          stack.push_back(b.create<clrir::LdfldOp>(
              iLoc, fTy, obj, b.getStringAttr(asmRef.formatTokenCSharp(in.token)),
              b.getUI32IntegerAttr(in.token)));
          break;
        }
        case CilOpcode::Stfld: {
          Value val = pop(), obj = pop();
          b.create<clrir::StfldOp>(
              iLoc, obj, val, b.getStringAttr(asmRef.formatTokenCSharp(in.token)),
              b.getUI32IntegerAttr(in.token));
          break;
        }
        case CilOpcode::Ldflda: {
          Value obj = pop();
          stack.push_back(b.create<clrir::LdfldaOp>(
              iLoc, ByRefType::get(&ctx, asmRef.formatTokenCSharp(in.token)),
              obj, b.getStringAttr(asmRef.formatTokenCSharp(in.token)),
              b.getUI32IntegerAttr(in.token)));
          break;
        }
        case CilOpcode::Ldsfld: {
          Type fTy = resolveFieldMlirType(ctx, asmRef, in.token);
          stack.push_back(b.create<clrir::LdsfldOp>(
              iLoc, fTy, b.getStringAttr(asmRef.formatTokenCSharp(in.token)),
              b.getUI32IntegerAttr(in.token)));
          break;
        }
        case CilOpcode::Stsfld: {
          Value val = pop();
          b.create<clrir::StsfldOp>(
              iLoc, val, b.getStringAttr(asmRef.formatTokenCSharp(in.token)),
              b.getUI32IntegerAttr(in.token));
          break;
        }
        case CilOpcode::Ldsflda: {
          stack.push_back(b.create<clrir::LdsfldaOp>(
              iLoc, ByRefType::get(&ctx, asmRef.formatTokenCSharp(in.token)),
              b.getStringAttr(asmRef.formatTokenCSharp(in.token)),
              b.getUI32IntegerAttr(in.token)));
          break;
        }

        // Arrays
        case CilOpcode::Newarr: {
          Value len = pop();
          std::string elem = asmRef.formatTokenCSharp(in.token);
          stack.push_back(b.create<clrir::NewarrOp>(
              iLoc, RefType::get(&ctx, elem + "[]"), len, b.getStringAttr(elem)));
          break;
        }
        case CilOpcode::Ldlen: {
          Value arr = pop();
          stack.push_back(b.create<clrir::LdlenOp>(iLoc, b.getI32Type(), arr));
          break;
        }
        case CilOpcode::Ldelema: {
          Value idxV = pop(), arr = pop();
          std::string elem = asmRef.formatTokenCSharp(in.token);
          stack.push_back(b.create<clrir::LdelemaOp>(
              iLoc, ByRefType::get(&ctx, elem), arr, idxV, b.getStringAttr(elem)));
          break;
        }
        case CilOpcode::Ldelem_I1: case CilOpcode::Ldelem_U1:
        case CilOpcode::Ldelem_I2: case CilOpcode::Ldelem_U2:
        case CilOpcode::Ldelem_I4: case CilOpcode::Ldelem_U4:
        case CilOpcode::Ldelem_I8: case CilOpcode::Ldelem_I:
        case CilOpcode::Ldelem_R4: case CilOpcode::Ldelem_R8:
        case CilOpcode::Ldelem_Ref: case CilOpcode::Ldelem: {
          Value idxV = pop(), arr = pop();
          Type resTy = b.getI32Type();
          std::string elem = "int";
          if (in.opcode == CilOpcode::Ldelem_I8 || in.opcode == CilOpcode::Ldelem_I) {
            resTy = b.getI64Type(); elem = "long";
          } else if (in.opcode == CilOpcode::Ldelem_R4) {
            resTy = b.getF32Type(); elem = "float";
          } else if (in.opcode == CilOpcode::Ldelem_R8) {
            resTy = b.getF64Type(); elem = "double";
          } else if (in.opcode == CilOpcode::Ldelem_Ref) {
            resTy = RefType::get(&ctx, "object"); elem = "object";
          } else if (in.opcode == CilOpcode::Ldelem) {
            elem = asmRef.formatTokenCSharp(in.token);
            resTy = RefType::get(&ctx, elem);
          }
          stack.push_back(b.create<clrir::LdelemOp>(
              iLoc, resTy, arr, idxV, b.getStringAttr(elem)));
          break;
        }
        case CilOpcode::Stelem_I1: case CilOpcode::Stelem_I2:
        case CilOpcode::Stelem_I4: case CilOpcode::Stelem_I8:
        case CilOpcode::Stelem_I: case CilOpcode::Stelem_R4:
        case CilOpcode::Stelem_R8: case CilOpcode::Stelem_Ref:
        case CilOpcode::Stelem: {
          Value val = pop(), idxV = pop(), arr = pop();
          std::string elem = in.opcode == CilOpcode::Stelem
                                 ? asmRef.formatTokenCSharp(in.token)
                                 : getOpcodeInfo(in.opcode).mnemonic;
          b.create<clrir::StelemOp>(iLoc, arr, idxV, val, b.getStringAttr(elem));
          break;
        }

        // Boxing, casting, indirects
        case CilOpcode::Box: {
          Value v = pop();
          std::string tn = asmRef.formatTokenCSharp(in.token);
          stack.push_back(b.create<clrir::BoxOp>(
              iLoc, RefType::get(&ctx, "object"), v, b.getStringAttr(tn)));
          break;
        }
        case CilOpcode::Unbox:
        case CilOpcode::Unbox_Any: {
          Value obj = pop();
          std::string tn = asmRef.formatTokenCSharp(in.token);
          Type dstTy = (in.opcode == CilOpcode::Unbox)
                           ? Type(ByRefType::get(&ctx, tn))
                           : Type(RefType::get(&ctx, tn));
          if (in.opcode == CilOpcode::Unbox_Any) {
            if (tn == "System.Int32" || tn == "int" || tn == "System.Boolean" || tn == "bool")
              dstTy = b.getI32Type();
            else if (tn == "System.Int64" || tn == "long")
              dstTy = b.getI64Type();
            else if (tn == "System.Single" || tn == "float")
              dstTy = b.getF32Type();
            else if (tn == "System.Double" || tn == "double")
              dstTy = b.getF64Type();
          }
          stack.push_back(b.create<clrir::UnboxOp>(
              iLoc, dstTy, obj, b.getStringAttr(tn),
              b.getBoolAttr(in.opcode == CilOpcode::Unbox_Any)));
          break;
        }
        case CilOpcode::Castclass:
        case CilOpcode::Isinst: {
          Value obj = pop();
          std::string tn = asmRef.formatTokenCSharp(in.token);
          stack.push_back(b.create<clrir::CastOp>(
              iLoc, RefType::get(&ctx, tn), obj, b.getStringAttr(tn),
              b.getBoolAttr(in.opcode == CilOpcode::Isinst)));
          break;
        }
        case CilOpcode::Ldind_I1: case CilOpcode::Ldind_U1:
        case CilOpcode::Ldind_I2: case CilOpcode::Ldind_U2:
        case CilOpcode::Ldind_I4: case CilOpcode::Ldind_U4:
        case CilOpcode::Ldind_I8: case CilOpcode::Ldind_I:
        case CilOpcode::Ldind_R4: case CilOpcode::Ldind_R8:
        case CilOpcode::Ldind_Ref: case CilOpcode::Ldobj: {
          Value ptr = pop();
          Type resTy = b.getI32Type();
          if (in.opcode == CilOpcode::Ldind_I8 || in.opcode == CilOpcode::Ldind_I)
            resTy = b.getI64Type();
          else if (in.opcode == CilOpcode::Ldind_R4)
            resTy = b.getF32Type();
          else if (in.opcode == CilOpcode::Ldind_R8)
            resTy = b.getF64Type();
          else if (in.opcode == CilOpcode::Ldind_Ref)
            resTy = RefType::get(&ctx, "object");
          else if (in.opcode == CilOpcode::Ldobj)
            resTy = clrir::ValueType::get(&ctx, asmRef.formatTokenCSharp(in.token));
          stack.push_back(b.create<clrir::LdindOp>(
              iLoc, resTy, ptr, b.getStringAttr(getOpcodeInfo(in.opcode).mnemonic)));
          break;
        }
        case CilOpcode::Stind_I1: case CilOpcode::Stind_I2:
        case CilOpcode::Stind_I4: case CilOpcode::Stind_I8:
        case CilOpcode::Stind_I: case CilOpcode::Stind_R4:
        case CilOpcode::Stind_R8: case CilOpcode::Stind_Ref:
        case CilOpcode::Stobj: {
          Value val = pop(), ptr = pop();
          b.create<clrir::StindOp>(
              iLoc, ptr, val, b.getStringAttr(getOpcodeInfo(in.opcode).mnemonic));
          break;
        }
        case CilOpcode::Initobj: {
          Value ptr = pop();
          b.create<clrir::InitobjOp>(
              iLoc, ptr, b.getStringAttr(asmRef.formatTokenCSharp(in.token)));
          break;
        }
        case CilOpcode::Localloc: {
          Value sz = pop();
          stack.push_back(b.create<clrir::LocallocOp>(
              iLoc, PtrType::get(&ctx, "byte"), sz));
          break;
        }
        case CilOpcode::Cpobj: {
          Value src = pop(), dst = pop();
          Value v = b.create<clrir::LdindOp>(
              iLoc, clrir::ValueType::get(&ctx, asmRef.formatTokenCSharp(in.token)),
              src, b.getStringAttr("cpobj"));
          b.create<clrir::StindOp>(iLoc, dst, v, b.getStringAttr("cpobj"));
          break;
        }
        case CilOpcode::Cpblk: {
          (void)pop(); (void)pop(); (void)pop();
          break;
        }
        case CilOpcode::Initblk: {
          (void)pop(); (void)pop(); (void)pop();
          break;
        }
        default:
          break;
        }

        if (terminated)
          break;
      }

      if (!terminated) {
        if (idx < insns.size()) {
          uint32_t nextOff = insns[idx].offset;
          auto args = scheduleBlock(nextOff, stack, b, loc);
          b.create<cf::BranchOp>(loc, offToBlock[nextOff], args);
        } else if (retMlirType) {
          Value rv = stack.empty() ? Value{} : stack.back();
          b.create<func::ReturnOp>(loc, coerceValue(b, loc, rv, retMlirType));
        } else {
          b.create<func::ReturnOp>(loc);
        }
      }
    }

    // Remove unreachable/empty blocks (blocks that were never queued)
    SmallVector<Block *> toErase;
    for (Block &blk : funcOp.getBlocks()) {
      if (&blk != prologue && blk.empty())
        toErase.push_back(&blk);
    }
    for (Block *blk : toErase)
      blk->erase();

    return funcOp;
  }
};

} // namespace

LiftResult liftMethod(MLIRContext &ctx, const Assembly &asmRef,
                      uint32_t methodRid, const LiftOptions &opts) {
  LiftResult res;
  registerCilDialects(ctx);

  if (methodRid == 0 || methodRid >= asmRef.methods().size()) {
    res.error = "invalid method RID";
    return res;
  }
  auto bodyOpt = asmRef.readMethodBody(methodRid);
  if (!bodyOpt) {
    res.error = "method has no IL body";
    return res;
  }
  MethodSig sig;
  if (!asmRef.decodeMethodDefSig(methodRid, sig)) {
    res.error = "failed to decode method signature";
    return res;
  }

  OpBuilder b(&ctx);
  res.module = ModuleOp::create(b.getUnknownLoc());

  bool hasEh = !bodyOpt->ehClauses.empty();
  MethodLifter lifter(ctx, asmRef, methodRid, asmRef.methods()[methodRid],
                      std::move(sig), std::move(*bodyOpt));
  lifter.lift(*res.module);

  std::string verifyErr;
  llvm::raw_string_ostream vs(verifyErr);
  ScopedDiagnosticHandler diag(&ctx, [&](Diagnostic &d) {
    vs << d << "\n";
    return success();
  });
  if (failed(verify(*res.module))) {
    res.error = "MLIR verification failed:\n" + vs.str();
    res.module = nullptr;
    return res;
  }

  if (opts.simplify) {
    PassManager pm(&ctx);
    if (!hasEh)
      pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    (void)pm.run(*res.module);
  }

  return res;
}

} // namespace kraftwerk::cil
