//===- PseudoCSharp.cpp - CLR MLIR to pseudo-C# printer ----------*- C++ -*-===//

#include "kraftwerk/Conversion/ClrToC/PseudoCSharp.h"
#include "kraftwerk/Clr/IlPrinter.h"
#include "kraftwerk/Dialect/Clr/ClrOps.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Target/Cil/ClrDeobf.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <set>

using namespace mlir;
using namespace kraftwerk::clrir;

namespace kraftwerk::clr {

namespace {

std::string mlirTypeToCSharp(Type ty) {
  if (auto it = dyn_cast<IntegerType>(ty)) {
    if (it.getWidth() == 1) return "bool";
    if (it.getWidth() <= 32) return "int";
    return "long";
  }
  if (isa<Float32Type>(ty)) return "float";
  if (isa<Float64Type>(ty)) return "double";
  if (auto rt = dyn_cast<RefType>(ty)) return rt.getTypeName().str();
  if (auto vt = dyn_cast<clrir::ValueType>(ty)) return vt.getTypeName().str();
  if (auto br = dyn_cast<ByRefType>(ty)) return "ref " + br.getPointee().str();
  if (auto pt = dyn_cast<PtrType>(ty)) return pt.getPointee().str() + "*";
  return "object";
}

std::string shortMemberOwner(llvm::StringRef full) {
  if (full.starts_with("System.") && full.find('.', 7) == llvm::StringRef::npos)
    return full.substr(7).str();
  return full.str();
}

/// Split "Namespace.Type.Member" into ("Namespace.Type", "Member").
std::pair<std::string, std::string> splitOwnerMember(llvm::StringRef full) {
  // Handle "..ctor" / "..cctor"
  size_t ctorPos = full.rfind("..ctor");
  if (ctorPos != llvm::StringRef::npos)
    return {full.substr(0, ctorPos).str(), ".ctor"};
  size_t cctorPos = full.rfind("..cctor");
  if (cctorPos != llvm::StringRef::npos)
    return {full.substr(0, cctorPos).str(), ".cctor"};
  size_t dot = full.rfind('.');
  if (dot == llvm::StringRef::npos)
    return {"", full.str()};
  return {full.substr(0, dot).str(), full.substr(dot + 1).str()};
}

const char *cmpIPredToCSharp(arith::CmpIPredicate p) {
  switch (p) {
  case arith::CmpIPredicate::eq: return "==";
  case arith::CmpIPredicate::ne: return "!=";
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::ult: return "<";
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::ule: return "<=";
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::ugt: return ">";
  case arith::CmpIPredicate::sge:
  case arith::CmpIPredicate::uge: return ">=";
  }
  return "==";
}

const char *cmpFPredToCSharp(arith::CmpFPredicate p) {
  switch (p) {
  case arith::CmpFPredicate::OEQ:
  case arith::CmpFPredicate::UEQ: return "==";
  case arith::CmpFPredicate::ONE:
  case arith::CmpFPredicate::UNE: return "!=";
  case arith::CmpFPredicate::OLT:
  case arith::CmpFPredicate::ULT: return "<";
  case arith::CmpFPredicate::OLE:
  case arith::CmpFPredicate::ULE: return "<=";
  case arith::CmpFPredicate::OGT:
  case arith::CmpFPredicate::UGT: return ">";
  case arith::CmpFPredicate::OGE:
  case arith::CmpFPredicate::UGE: return ">=";
  default: return "==";
  }
}

struct CSharpPrinter {
  func::FuncOp func;
  const Assembly &asmRef;
  uint32_t methodRid;
  const PseudoCSharpOptions &opts;

  std::string outBuf;
  llvm::raw_string_ostream os{outBuf};
  unsigned indent = 0;

  DenseMap<Value, std::string> valNames;
  DenseMap<Value, std::string> slotNames;
  DenseMap<Block *, unsigned> blockIds;
  DenseSet<Block *> printedBlocks;
  unsigned nextTempId = 0;

  CSharpPrinter(func::FuncOp f, const Assembly &a, uint32_t rid,
                const PseudoCSharpOptions &o)
      : func(f), asmRef(a), methodRid(rid), opts(o) {}

  void emitIndent() {
    for (unsigned i = 0; i < indent; ++i)
      os << "    ";
  }

  std::string nameFor(Value v) {
    if (auto it = valNames.find(v); it != valNames.end())
      return it->second;
    if (auto it = slotNames.find(v); it != slotNames.end())
      return it->second;
    std::string n = "t" + std::to_string(nextTempId++);
    valNames[v] = n;
    return n;
  }

  /// True if `op` can be inlined directly into its single user expression.
  bool canInline(Operation *op) {
    if (!op || op->getNumResults() != 1)
      return false;
    Value res = op->getResult(0);
    if (res.use_empty())
      return false;
    // Constants and local loads can always be inlined
    if (isa<arith::ConstantIntOp, arith::ConstantFloatOp, clrir::NullOp,
            clrir::LdstrOp, clrir::LdtokenOp, clrir::SizeofOp,
            clrir::LdftnOp>(op))
      return true;
    if (!res.hasOneUse())
      return false;
    // Must be in the same block as its single user
    Operation *user = *res.getUsers().begin();
    if (user->getBlock() != op->getBlock())
      return false;
    // Inline pure arithmetic, comparisons, conversions, simple reads
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
            arith::DivUIOp, arith::RemSIOp, arith::RemUIOp, arith::AndIOp,
            arith::OrIOp, arith::XOrIOp, arith::ShLIOp, arith::ShRSIOp,
            arith::ShRUIOp, arith::CmpIOp, arith::AddFOp, arith::SubFOp,
            arith::MulFOp, arith::DivFOp, arith::RemFOp, arith::CmpFOp,
            arith::NegFOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
            arith::SIToFPOp, arith::UIToFPOp, arith::FPToSIOp, arith::FPToUIOp,
            clrir::ConvOp, clrir::OvfArithOp, clrir::LdlenOp, clrir::LdelemOp,
            clrir::LdfldOp, clrir::LdsfldOp, clrir::BoxOp, clrir::UnboxOp,
            clrir::CastOp, clrir::NewarrOp, clrir::LocalLoadOp,
            clrir::LdfldaOp, clrir::LdsfldaOp, clrir::LdelemaOp>(op))
      return true;
    if (auto callOp = dyn_cast<clrir::CallOp>(op)) {
      // Inline simple calls whose user is right after (no intervening side effects)
      if (op->getNextNode() == user)
        return true;
    }
    return false;
  }

  std::string expr(Value v, unsigned depth = 0) {
    if (depth > 24)
      return nameFor(v);
    if (auto it = slotNames.find(v); it != slotNames.end())
      return it->second;
    Operation *op = v.getDefiningOp();
    if (!op)
      return nameFor(v);
    if (!canInline(op))
      return nameFor(v);
    return formatOpExpr(op, depth + 1);
  }

  std::string formatCallExpr(clrir::CallOp callOp, unsigned depth) {
    std::string callee = callOp.getCallee().str();
    auto [owner, member] = splitOwnerMember(callee);
    std::string shortOwner = shortMemberOwner(owner);
    llvm::StringRef kind = callOp.getKind();

    std::vector<std::string> aStrs;
    for (Value a : callOp.getArgs())
      aStrs.push_back(expr(a, depth + 1));

    // Constructor: newobj T..ctor(args...) -> new T(args...)
    if (kind == "newobj" || member == ".ctor") {
      std::string s = "new " + shortOwner + "(";
      for (size_t i = 0; i < aStrs.size(); ++i) {
        if (i) s += ", ";
        s += aStrs[i];
      }
      s += ")";
      return s;
    }

    // Check if instance call (first arg is receiver)
    MethodSig csig;
    bool isInstance = (kind == "callvirt");
    if (tokenTable(callOp.getToken()) == TableId::MethodDef &&
        asmRef.decodeMethodDefSig(tokenRid(callOp.getToken()), csig))
      isInstance = csig.hasThis && !csig.explicitThis;
    else if (tokenTable(callOp.getToken()) == TableId::MemberRef &&
             asmRef.decodeMemberRefMethodSig(tokenRid(callOp.getToken()), csig))
      isInstance = csig.hasThis && !csig.explicitThis;

    // Operators
    if (!isInstance && aStrs.size() == 2) {
      if (member == "op_Equality") return "(" + aStrs[0] + " == " + aStrs[1] + ")";
      if (member == "op_Inequality") return "(" + aStrs[0] + " != " + aStrs[1] + ")";
      if (member == "op_Addition") return "(" + aStrs[0] + " + " + aStrs[1] + ")";
      if (member == "op_Subtraction") return "(" + aStrs[0] + " - " + aStrs[1] + ")";
      if (member == "op_Multiply") return "(" + aStrs[0] + " * " + aStrs[1] + ")";
      if (member == "op_Division") return "(" + aStrs[0] + " / " + aStrs[1] + ")";
      if (member == "op_LessThan") return "(" + aStrs[0] + " < " + aStrs[1] + ")";
      if (member == "op_GreaterThan") return "(" + aStrs[0] + " > " + aStrs[1] + ")";
    }

    // String.Concat(a, b, ...) -> a + b + ...
    if ((shortOwner == "String" || shortOwner == "string") && member == "Concat" &&
        aStrs.size() >= 2 && aStrs.size() <= 4) {
      std::string s = "(" + aStrs[0];
      for (size_t i = 1; i < aStrs.size(); ++i)
        s += " + " + aStrs[i];
      s += ")";
      return s;
    }

    // Property getter / setter idioms
    if (llvm::StringRef(member).starts_with("get_")) {
      std::string prop = member.substr(4);
      if (isInstance && aStrs.size() == 1)
        return aStrs[0] + "." + prop;
      if (!isInstance && aStrs.empty())
        return shortOwner + "." + prop;
      if (isInstance && aStrs.size() == 2 && prop == "Item")
        return aStrs[0] + "[" + aStrs[1] + "]";
    }
    if (llvm::StringRef(member).starts_with("set_")) {
      std::string prop = member.substr(4);
      if (isInstance && aStrs.size() == 2)
        return aStrs[0] + "." + prop + " = " + aStrs[1];
      if (!isInstance && aStrs.size() == 1)
        return shortOwner + "." + prop + " = " + aStrs[0];
      if (isInstance && aStrs.size() == 3 && prop == "Item")
        return aStrs[0] + "[" + aStrs[1] + "] = " + aStrs[2];
    }

    if (isInstance && !aStrs.empty()) {
      std::string s = aStrs[0] + "." + member + "(";
      for (size_t i = 1; i < aStrs.size(); ++i) {
        if (i > 1) s += ", ";
        s += aStrs[i];
      }
      s += ")";
      return s;
    }

    std::string s = (shortOwner.empty() ? "" : (shortOwner + ".")) + member + "(";
    for (size_t i = 0; i < aStrs.size(); ++i) {
      if (i) s += ", ";
      s += aStrs[i];
    }
    s += ")";
    return s;
  }

  std::string formatOpExpr(Operation *op, unsigned depth) {
    if (auto c = dyn_cast<arith::ConstantIntOp>(op)) {
      if (c.getType().getIntOrFloatBitWidth() == 1)
        return c.value() ? "true" : "false";
      if (c.getType().getIntOrFloatBitWidth() == 64)
        return std::to_string(c.value()) + "L";
      return std::to_string(static_cast<int32_t>(c.value()));
    }
    if (auto c = dyn_cast<arith::ConstantFloatOp>(op)) {
      std::string s;
      llvm::raw_string_ostream fs(s);
      fs << c.value().convertToDouble();
      if (c.getType().isF32()) fs << "f";
      return fs.str();
    }
    if (isa<clrir::NullOp>(op)) return "null";
    if (auto s = dyn_cast<clrir::LdstrOp>(op))
      return escapeCSharpString(s.getValue());
    if (auto t = dyn_cast<clrir::LdtokenOp>(op))
      return "typeof(" + shortMemberOwner(t.getSymbol()) + ")";
    if (auto sz = dyn_cast<clrir::SizeofOp>(op))
      return "sizeof(" + shortMemberOwner(sz.getTypeName()) + ")";
    if (auto ftn = dyn_cast<clrir::LdftnOp>(op))
      return "&" + ftn.getMethod().str();
    if (auto ll = dyn_cast<clrir::LocalLoadOp>(op))
      return expr(ll.getSlot(), depth + 1);
    if (auto add = dyn_cast<arith::AddIOp>(op))
      return "(" + expr(add.getLhs(), depth + 1) + " + " + expr(add.getRhs(), depth + 1) + ")";
    if (auto sub = dyn_cast<arith::SubIOp>(op))
      return "(" + expr(sub.getLhs(), depth + 1) + " - " + expr(sub.getRhs(), depth + 1) + ")";
    if (auto mul = dyn_cast<arith::MulIOp>(op))
      return "(" + expr(mul.getLhs(), depth + 1) + " * " + expr(mul.getRhs(), depth + 1) + ")";
    if (auto div = dyn_cast<arith::DivSIOp>(op))
      return "(" + expr(div.getLhs(), depth + 1) + " / " + expr(div.getRhs(), depth + 1) + ")";
    if (auto div = dyn_cast<arith::DivUIOp>(op))
      return "((uint)" + expr(div.getLhs(), depth + 1) + " / (uint)" + expr(div.getRhs(), depth + 1) + ")";
    if (auto rem = dyn_cast<arith::RemSIOp>(op))
      return "(" + expr(rem.getLhs(), depth + 1) + " % " + expr(rem.getRhs(), depth + 1) + ")";
    if (auto rem = dyn_cast<arith::RemUIOp>(op))
      return "((uint)" + expr(rem.getLhs(), depth + 1) + " % (uint)" + expr(rem.getRhs(), depth + 1) + ")";
    if (auto a = dyn_cast<arith::AndIOp>(op))
      return "(" + expr(a.getLhs(), depth + 1) + " & " + expr(a.getRhs(), depth + 1) + ")";
    if (auto o = dyn_cast<arith::OrIOp>(op))
      return "(" + expr(o.getLhs(), depth + 1) + " | " + expr(o.getRhs(), depth + 1) + ")";
    if (auto x = dyn_cast<arith::XOrIOp>(op)) {
      if (auto c = x.getRhs().getDefiningOp<arith::ConstantIntOp>()) {
        if (c.getType().getIntOrFloatBitWidth() == 1 && c.value() == 1)
          return "!(" + expr(x.getLhs(), depth + 1) + ")";
        if (c.value() == -1)
          return "~(" + expr(x.getLhs(), depth + 1) + ")";
      }
      return "(" + expr(x.getLhs(), depth + 1) + " ^ " + expr(x.getRhs(), depth + 1) + ")";
    }
    if (auto shl = dyn_cast<arith::ShLIOp>(op))
      return "(" + expr(shl.getLhs(), depth + 1) + " << " + expr(shl.getRhs(), depth + 1) + ")";
    if (auto shr = dyn_cast<arith::ShRSIOp>(op))
      return "(" + expr(shr.getLhs(), depth + 1) + " >> " + expr(shr.getRhs(), depth + 1) + ")";
    if (auto shru = dyn_cast<arith::ShRUIOp>(op))
      return "(" + expr(shru.getLhs(), depth + 1) + " >>> " + expr(shru.getRhs(), depth + 1) + ")";
    if (auto cmp = dyn_cast<arith::CmpIOp>(op))
      return "(" + expr(cmp.getLhs(), depth + 1) + " " +
             cmpIPredToCSharp(cmp.getPredicate()) + " " +
             expr(cmp.getRhs(), depth + 1) + ")";
    if (auto add = dyn_cast<arith::AddFOp>(op))
      return "(" + expr(add.getLhs(), depth + 1) + " + " + expr(add.getRhs(), depth + 1) + ")";
    if (auto sub = dyn_cast<arith::SubFOp>(op))
      return "(" + expr(sub.getLhs(), depth + 1) + " - " + expr(sub.getRhs(), depth + 1) + ")";
    if (auto mul = dyn_cast<arith::MulFOp>(op))
      return "(" + expr(mul.getLhs(), depth + 1) + " * " + expr(mul.getRhs(), depth + 1) + ")";
    if (auto div = dyn_cast<arith::DivFOp>(op))
      return "(" + expr(div.getLhs(), depth + 1) + " / " + expr(div.getRhs(), depth + 1) + ")";
    if (auto rem = dyn_cast<arith::RemFOp>(op))
      return "(" + expr(rem.getLhs(), depth + 1) + " % " + expr(rem.getRhs(), depth + 1) + ")";
    if (auto neg = dyn_cast<arith::NegFOp>(op))
      return "(-" + expr(neg.getOperand(), depth + 1) + ")";
    if (auto cmp = dyn_cast<arith::CmpFOp>(op))
      return "(" + expr(cmp.getLhs(), depth + 1) + " " +
             cmpFPredToCSharp(cmp.getPredicate()) + " " +
             expr(cmp.getRhs(), depth + 1) + ")";
    if (auto ext = dyn_cast<arith::ExtUIOp>(op))
      return expr(ext.getIn(), depth + 1);
    if (auto ext = dyn_cast<arith::ExtSIOp>(op))
      return "(" + mlirTypeToCSharp(ext.getType()) + ")" + expr(ext.getIn(), depth + 1);
    if (auto tr = dyn_cast<arith::TruncIOp>(op))
      return "(" + mlirTypeToCSharp(tr.getType()) + ")" + expr(tr.getIn(), depth + 1);
    if (auto ovf = dyn_cast<clrir::OvfArithOp>(op)) {
      const char *sym = ovf.getOp() == "add" ? "+" : (ovf.getOp() == "sub" ? "-" : "*");
      return "checked(" + expr(ovf.getLhs(), depth + 1) + " " + sym + " " +
             expr(ovf.getRhs(), depth + 1) + ")";
    }
    if (auto cv = dyn_cast<clrir::ConvOp>(op)) {
      llvm::StringRef t = cv.getTarget();
      if (t == "ptr_to_i64" || t == "cast")
        return expr(cv.getValue(), depth + 1);
      std::string csTy = mlirTypeToCSharp(cv.getType());
      if (t.find(".u1") != llvm::StringRef::npos) csTy = "byte";
      else if (t.find(".i1") != llvm::StringRef::npos) csTy = "sbyte";
      else if (t.find(".u2") != llvm::StringRef::npos) csTy = "ushort";
      else if (t.find(".i2") != llvm::StringRef::npos) csTy = "short";
      else if (t.find(".u4") != llvm::StringRef::npos) csTy = "uint";
      else if (t.find(".u8") != llvm::StringRef::npos) csTy = "ulong";
      std::string e = "(" + csTy + ")" + expr(cv.getValue(), depth + 1);
      return cv.getChecked() ? ("checked(" + e + ")") : e;
    }
    if (auto lf = dyn_cast<clrir::LdfldOp>(op)) {
      auto [_, mem] = splitOwnerMember(lf.getField());
      return expr(lf.getObj(), depth + 1) + "." + mem;
    }
    if (auto lfa = dyn_cast<clrir::LdfldaOp>(op)) {
      auto [_, mem] = splitOwnerMember(lfa.getField());
      return "ref " + expr(lfa.getObj(), depth + 1) + "." + mem;
    }
    if (auto lsf = dyn_cast<clrir::LdsfldOp>(op)) {
      auto [own, mem] = splitOwnerMember(lsf.getField());
      return shortMemberOwner(own) + "." + mem;
    }
    if (auto lsfa = dyn_cast<clrir::LdsfldaOp>(op)) {
      auto [own, mem] = splitOwnerMember(lsfa.getField());
      return "ref " + shortMemberOwner(own) + "." + mem;
    }
    if (auto na = dyn_cast<clrir::NewarrOp>(op))
      return "new " + shortMemberOwner(na.getElemType()) + "[" +
             expr(na.getLength(), depth + 1) + "]";
    if (auto ll = dyn_cast<clrir::LdlenOp>(op))
      return expr(ll.getArray(), depth + 1) + ".Length";
    if (auto le = dyn_cast<clrir::LdelemOp>(op))
      return expr(le.getArray(), depth + 1) + "[" + expr(le.getIndex(), depth + 1) + "]";
    if (auto lea = dyn_cast<clrir::LdelemaOp>(op))
      return "ref " + expr(lea.getArray(), depth + 1) + "[" +
             expr(lea.getIndex(), depth + 1) + "]";
    if (auto bx = dyn_cast<clrir::BoxOp>(op))
      return "(object)" + expr(bx.getValue(), depth + 1);
    if (auto ub = dyn_cast<clrir::UnboxOp>(op))
      return "(" + shortMemberOwner(ub.getTypeName()) + ")" +
             expr(ub.getObj(), depth + 1);
    if (auto ca = dyn_cast<clrir::CastOp>(op)) {
      if (ca.getIsInst())
        return "(" + expr(ca.getObj(), depth + 1) + " as " +
               shortMemberOwner(ca.getTypeName()) + ")";
      return "((" + shortMemberOwner(ca.getTypeName()) + ")" +
             expr(ca.getObj(), depth + 1) + ")";
    }
    if (auto li = dyn_cast<clrir::LdindOp>(op))
      return "*" + expr(li.getPtr(), depth + 1);
    if (auto la = dyn_cast<clrir::LocallocOp>(op))
      return "stackalloc byte[" + expr(la.getSize(), depth + 1) + "]";
    if (auto callOp = dyn_cast<clrir::CallOp>(op))
      return formatCallExpr(callOp, depth);
    if (auto ce = dyn_cast<clrir::CatchEntryOp>(op))
      return "ex";
    return nameFor(op->getResult(0));
  }

  void emitBlockOps(Block *blk) {
    for (Operation &op : blk->without_terminator()) {
      if (isa<clrir::LocalAllocOp>(op))
        continue;
      if (auto ls = dyn_cast<clrir::LocalStoreOp>(op)) {
        emitIndent();
        os << expr(ls.getSlot()) << " = " << expr(ls.getValue()) << ";\n";
        continue;
      }
      if (auto sf = dyn_cast<clrir::StfldOp>(op)) {
        auto [_, mem] = splitOwnerMember(sf.getField());
        emitIndent();
        os << expr(sf.getObj()) << "." << mem << " = " << expr(sf.getValue()) << ";\n";
        continue;
      }
      if (auto ssf = dyn_cast<clrir::StsfldOp>(op)) {
        auto [own, mem] = splitOwnerMember(ssf.getField());
        emitIndent();
        os << shortMemberOwner(own) << "." << mem << " = " << expr(ssf.getValue()) << ";\n";
        continue;
      }
      if (auto se = dyn_cast<clrir::StelemOp>(op)) {
        emitIndent();
        os << expr(se.getArray()) << "[" << expr(se.getIndex()) << "] = "
           << expr(se.getValue()) << ";\n";
        continue;
      }
      if (auto si = dyn_cast<clrir::StindOp>(op)) {
        emitIndent();
        os << "*" << expr(si.getPtr()) << " = " << expr(si.getValue()) << ";\n";
        continue;
      }
      if (auto io = dyn_cast<clrir::InitobjOp>(op)) {
        emitIndent();
        os << expr(io.getPtr()) << " = default(" << shortMemberOwner(io.getTypeName()) << ");\n";
        continue;
      }
      if (auto callOp = dyn_cast<clrir::CallOp>(op)) {
        if (callOp.getNumResults() == 0) {
          emitIndent();
          os << formatCallExpr(callOp, 0) << ";\n";
          continue;
        }
        if (canInline(&op))
          continue;
        emitIndent();
        os << mlirTypeToCSharp(callOp.getResult(0).getType()) << " "
           << nameFor(callOp.getResult(0)) << " = " << formatCallExpr(callOp, 0) << ";\n";
        continue;
      }
      if (isa<clrir::CatchEntryOp>(op))
        continue;
      if (op.getNumResults() == 1) {
        if (canInline(&op) || op.getResult(0).use_empty())
          continue;
        emitIndent();
        os << mlirTypeToCSharp(op.getResult(0).getType()) << " "
           << nameFor(op.getResult(0)) << " = " << formatOpExpr(&op, 0) << ";\n";
      }
    }
  }

  void emitJumpArgs(Block *dest, ValueRange operands) {
    for (size_t i = 0; i < operands.size() && i < dest->getNumArguments(); ++i) {
      emitIndent();
      os << nameFor(dest->getArgument(i)) << " = " << expr(operands[i]) << ";\n";
    }
  }

  void print() {
    if (opts.includeHeader) {
      os << "// " << kraftwerk::kCopyright << "\n";
      os << "// pseudo-C# (CLR MLIR lifter)\n\n";
    }

    // Method header
    const auto &m = asmRef.methods()[methodRid];
    MethodSig sig;
    bool hasSig = asmRef.decodeMethodDefSig(methodRid, sig);
    std::string mName = cil::sanitizeIdentifier(
        m.name, "Method", makeToken(TableId::MethodDef, methodRid));

    if ((m.flags & 0x0007u) == 0x0006u) os << "public ";
    else if ((m.flags & 0x0007u) == 0x0001u) os << "private ";
    else if ((m.flags & 0x0007u) == 0x0004u) os << "protected ";
    else if ((m.flags & 0x0007u) == 0x0003u) os << "internal ";
    if (m.flags & 0x0010u) os << "static ";
    if (m.flags & 0x0040u) os << "virtual ";

    std::vector<std::string> tGen =
        m.ownerTypeRid ? asmRef.genericParamNames(makeToken(TableId::TypeDef, m.ownerTypeRid))
                       : std::vector<std::string>{};
    std::vector<std::string> mGen =
        asmRef.genericParamNames(makeToken(TableId::MethodDef, methodRid));

    if (m.name == ".ctor" || m.name == ".cctor") {
      std::string owner = m.ownerTypeRid ? asmRef.typeDefFullName(m.ownerTypeRid) : "Class";
      size_t dot = owner.rfind('.');
      os << (dot == std::string::npos ? owner : owner.substr(dot + 1));
    } else {
      os << (hasSig && sig.returnType
                 ? sig.returnType->formatCSharp(&asmRef, tGen, mGen)
                 : "void")
         << " " << mName;
      if (!mGen.empty()) {
        os << "<";
        for (size_t i = 0; i < mGen.size(); ++i) {
          if (i) os << ", ";
          os << mGen[i];
        }
        os << ">";
      }
    }

    // Parameter names from attribute
    SmallVector<std::string> pNames;
    if (auto arr = func->getAttrOfType<ArrayAttr>("clr.param_names")) {
      for (Attribute a : arr)
        if (auto sa = dyn_cast<StringAttr>(a))
          pNames.push_back(sa.getValue().str());
    }

    os << "(";
    bool skipThis = hasSig && sig.hasThis && !sig.explicitThis;
    size_t argStart = skipThis ? 1 : 0;
    for (size_t i = argStart; i < func.getNumArguments(); ++i) {
      if (i > argStart) os << ", ";
      size_t sigIdx = i - argStart;
      std::string tyStr = (hasSig && sigIdx < sig.params.size() && sig.params[sigIdx])
                              ? sig.params[sigIdx]->formatCSharp(&asmRef, tGen, mGen)
                              : mlirTypeToCSharp(func.getArgument(i).getType());
      std::string pName = i < pNames.size() ? pNames[i] : ("arg" + std::to_string(sigIdx));
      os << tyStr << " " << pName;
    }
    os << ")\n{\n";
    indent = 1;

    // Assign parameter names to entry block arguments
    Block &entry = func.front();
    for (size_t i = 0; i < entry.getNumArguments(); ++i)
      valNames[entry.getArgument(i)] = i < pNames.size() ? pNames[i] : ("arg" + std::to_string(i));

    // Declare locals from clr.local_alloc ops in prologue
    std::set<std::string> declaredLocals;
    for (Operation &op : entry.without_terminator()) {
      if (auto la = dyn_cast<clrir::LocalAllocOp>(op)) {
        std::string lName = la.getName().str();
        slotNames[la.getSlot()] = lName;
        // Skip arg shadow slots (index >= 10000) since they are already parameters
        if (la.getIndex() < 10000 && declaredLocals.insert(lName).second) {
          emitIndent();
          os << la.getClrType() << " " << lName << ";\n";
        }
      }
    }

    // Number all blocks & declare any block-arg merge variables
    unsigned bid = 0;
    SmallVector<Block *> bodyBlocks;
    for (Block &blk : func.getBlocks()) {
      blockIds[&blk] = bid++;
      bodyBlocks.push_back(&blk);
      if (&blk != &entry) {
        for (BlockArgument ba : blk.getArguments()) {
          std::string n = nameFor(ba);
          emitIndent();
          os << mlirTypeToCSharp(ba.getType()) << " " << n << ";\n";
        }
      }
    }

    // Print EH comment summary if present
    if (auto ehArr = func->getAttrOfType<ArrayAttr>("clr.eh")) {
      if (!ehArr.empty()) {
        emitIndent();
        os << "// Exception handlers: " << ehArr.size() << " clause(s)\n";
      }
    }

    // Precompute which blocks need labels (targeted by >1 predecessor or non-fallthrough jump)
    DenseMap<Block *, unsigned> jumpCount;
    for (size_t bi = 0; bi < bodyBlocks.size(); ++bi) {
      Block *blk = bodyBlocks[bi];
      Block *nextFall = (bi + 1 < bodyBlocks.size()) ? bodyBlocks[bi + 1] : nullptr;
      Operation *term = blk->empty() ? nullptr : blk->getTerminator();
      if (!term) continue;
      if (auto br = dyn_cast<cf::BranchOp>(term)) {
        if (br.getDest() != nextFall)
          jumpCount[br.getDest()]++;
      } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
        jumpCount[cbr.getTrueDest()]++;
        if (cbr.getFalseDest() != nextFall)
          jumpCount[cbr.getFalseDest()]++;
      } else if (auto sw = dyn_cast<cf::SwitchOp>(term)) {
        jumpCount[sw.getDefaultDestination()]++;
        for (Block *d : sw.getCaseDestinations())
          jumpCount[d]++;
      } else if (auto lv = dyn_cast<clrir::LeaveOp>(term)) {
        if (lv.getDest() != nextFall)
          jumpCount[lv.getDest()]++;
      }
    }

    // Emit blocks in order with clean if/switch/goto structuring
    for (size_t bi = 0; bi < bodyBlocks.size(); ++bi) {
      Block *blk = bodyBlocks[bi];
      Block *nextFall = (bi + 1 < bodyBlocks.size()) ? bodyBlocks[bi + 1] : nullptr;

      if (jumpCount[blk] > 0) {
        os << "L_" << blockIds[blk] << ":\n";
      }

      emitBlockOps(blk);

      Operation *term = blk->empty() ? nullptr : blk->getTerminator();
      if (!term) continue;
      if (auto ret = dyn_cast<func::ReturnOp>(term)) {
        emitIndent();
        if (ret.getNumOperands() > 0)
          os << "return " << expr(ret.getOperand(0)) << ";\n";
        else
          os << "return;\n";
      } else if (auto br = dyn_cast<cf::BranchOp>(term)) {
        emitJumpArgs(br.getDest(), br.getDestOperands());
        if (br.getDest() != nextFall) {
          emitIndent();
          os << "goto L_" << blockIds[br.getDest()] << ";\n";
        }
      } else if (auto cbr = dyn_cast<cf::CondBranchOp>(term)) {
        emitIndent();
        os << "if (" << expr(cbr.getCondition()) << ") {\n";
        ++indent;
        emitJumpArgs(cbr.getTrueDest(), cbr.getTrueDestOperands());
        emitIndent();
        os << "goto L_" << blockIds[cbr.getTrueDest()] << ";\n";
        --indent;
        emitIndent();
        os << "}\n";
        emitJumpArgs(cbr.getFalseDest(), cbr.getFalseDestOperands());
        if (cbr.getFalseDest() != nextFall) {
          emitIndent();
          os << "goto L_" << blockIds[cbr.getFalseDest()] << ";\n";
        }
      } else if (auto sw = dyn_cast<cf::SwitchOp>(term)) {
        emitIndent();
        os << "switch (" << expr(sw.getFlag()) << ") {\n";
        if (auto vals = sw.getCaseValues()) {
          unsigned idx = 0;
          for (auto cv : *vals) {
            emitIndent();
            os << "case " << cv.getSExtValue() << ": goto L_"
               << blockIds[sw.getCaseDestinations()[idx]] << ";\n";
            ++idx;
          }
        }
        emitIndent();
        os << "default: goto L_" << blockIds[sw.getDefaultDestination()] << ";\n";
        emitIndent();
        os << "}\n";
      } else if (auto th = dyn_cast<clrir::ThrowOp>(term)) {
        emitIndent();
        os << "throw " << expr(th.getException()) << ";\n";
      } else if (isa<clrir::RethrowOp>(term)) {
        emitIndent();
        os << "throw;\n";
      } else if (auto lv = dyn_cast<clrir::LeaveOp>(term)) {
        if (lv.getDest() != nextFall) {
          emitIndent();
          os << "goto L_" << blockIds[lv.getDest()] << "; // leave\n";
        }
      } else if (isa<clrir::EndfinallyOp>(term)) {
        emitIndent();
        os << "// endfinally\n";
      } else if (auto ef = dyn_cast<clrir::EndfilterOp>(term)) {
        emitIndent();
        os << "// endfilter(" << expr(ef.getDecision()) << ")\n";
      }
    }

    os << "}\n";
  }
};

} // namespace

std::string printPseudoCSharp(ModuleOp mod, const Assembly &asmRef,
                              uint32_t methodRid,
                              const PseudoCSharpOptions &opts) {
  for (auto fn : mod.getOps<func::FuncOp>()) {
    CSharpPrinter p(fn, asmRef, methodRid, opts);
    p.print();
    return p.os.str();
  }
  return "// (empty module)\n";
}

std::string printTypeOutlineCSharp(const Assembly &asmRef, uint32_t typeRid) {
  if (typeRid == 0 || typeRid >= asmRef.typeDefs().size())
    return "";
  const auto &td = asmRef.typeDefs()[typeRid];
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "// " << kraftwerk::kCopyright << "\n";
  if (!td.ns.empty())
    os << "namespace " << td.ns << ";\n\n";

  uint32_t vis = td.flags & 0x07u;
  if (vis == 0x01 || vis == 0x02) os << "public ";
  else os << "internal ";
  if (td.flags & 0x0080u) os << "abstract ";
  if (td.flags & 0x0100u) os << "sealed ";

  bool isInterface = (td.flags & 0x0020u) != 0;
  std::string baseName = td.extends ? asmRef.formatTokenCSharp(td.extends) : "";
  bool isStruct = (baseName == "System.ValueType");
  bool isEnum = (baseName == "System.Enum");

  if (isInterface) os << "interface ";
  else if (isEnum) os << "enum ";
  else if (isStruct) os << "struct ";
  else os << "class ";
  os << td.name;
  if (!baseName.empty() && baseName != "System.Object" && !isStruct && !isEnum)
    os << " : " << baseName;
  os << "\n{\n";

  // Fields
  for (uint32_t f = td.fieldList; f < td.fieldEnd && f < asmRef.fields().size(); ++f) {
    const auto &fr = asmRef.fields()[f];
    FieldSig fsig;
    std::string fTy = asmRef.decodeFieldDefSig(f, fsig) && fsig.type
                          ? fsig.type->formatCSharp(&asmRef)
                          : "object";
    os << "    ";
    if ((fr.flags & 0x07u) == 0x06u) os << "public ";
    else if ((fr.flags & 0x07u) == 0x01u) os << "private ";
    if (fr.flags & 0x0010u) os << "static ";
    if (fr.flags & 0x0020u) os << "readonly ";
    os << fTy << " " << fr.name << ";\n";
  }

  // Methods
  for (uint32_t m = td.methodList; m < td.methodEnd && m < asmRef.methods().size(); ++m) {
    const auto &mr = asmRef.methods()[m];
    MethodSig msig;
    bool ok = asmRef.decodeMethodDefSig(m, msig);
    os << "    ";
    if ((mr.flags & 0x07u) == 0x06u) os << "public ";
    else if ((mr.flags & 0x07u) == 0x01u) os << "private ";
    if (mr.flags & 0x0010u) os << "static ";
    os << (ok && msig.returnType ? msig.returnType->formatCSharp(&asmRef) : "void")
       << " " << mr.name << "(";
    if (ok) {
      for (size_t i = 0; i < msig.params.size(); ++i) {
        if (i) os << ", ";
        os << (msig.params[i] ? msig.params[i]->formatCSharp(&asmRef) : "object");
      }
    }
    os << ");\n";
  }

  os << "}\n";
  return os.str();
}

} // namespace kraftwerk::clr
