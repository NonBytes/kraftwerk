//===- ClrInterpreter.cpp - Sandboxed CLR MLIR interpreter -------*- C++ -*-===//

#include "kraftwerk/Target/Cil/ClrInterpreter.h"
#include "kraftwerk/Dialect/Clr/ClrOps.h"
#include "kraftwerk/Target/Cil/CilLift.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Endian.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace mlir;
using namespace kraftwerk::clr;
using namespace kraftwerk::clrir;

namespace kraftwerk::cil {

std::string ClrVal::format() const {
  switch (kind) {
  case Kind::Void: return "void";
  case Kind::Null: return "null";
  case Kind::Int32: return std::to_string(static_cast<int32_t>(iVal));
  case Kind::Int64: return std::to_string(iVal) + "L";
  case Kind::Float32: return std::to_string(static_cast<float>(fVal));
  case Kind::Float64: return std::to_string(fVal);
  case Kind::String: return "\"" + strVal + "\"";
  case Kind::ByteArray:
    return "byte[" + std::to_string(byteArr ? byteArr->size() : 0) + "]";
  case Kind::IntArray:
    return "int[" + std::to_string(intArr ? intArr->size() : 0) + "]";
  case Kind::CharArray:
    return "char[" + std::to_string(charArr ? charArr->size() : 0) + "]";
  case Kind::StringArray:
    return "string[" + std::to_string(strArr ? strArr->size() : 0) + "]";
  case Kind::Object: return "object";
  case Kind::ByRef: return "byref";
  case Kind::Token: return "token(0x" + llvm::utohexstr(tokenVal) + ")";
  }
  return "?";
}

namespace {

bool decodeBase64(llvm::StringRef in, std::vector<uint8_t> &out) {
  static constexpr int8_t kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
  out.clear();
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char c : in) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
      continue;
    int8_t v = kDec[c];
    if (v == -2)
      break;
    if (v < 0)
      return false;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
  }
  return true;
}

std::string encodeBase64(llvm::ArrayRef<uint8_t> in) {
  static constexpr char kEnc[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((in.size() + 2) / 3) * 4);
  for (size_t i = 0; i < in.size(); i += 3) {
    uint32_t v = static_cast<uint32_t>(in[i]) << 16;
    if (i + 1 < in.size()) v |= static_cast<uint32_t>(in[i + 1]) << 8;
    if (i + 2 < in.size()) v |= in[i + 2];
    out.push_back(kEnc[(v >> 18) & 63]);
    out.push_back(kEnc[(v >> 12) & 63]);
    out.push_back(i + 1 < in.size() ? kEnc[(v >> 6) & 63] : '=');
    out.push_back(i + 2 < in.size() ? kEnc[v & 63] : '=');
  }
  return out;
}

int64_t asInt(const ClrVal &v) {
  if (v.kind == ClrVal::Kind::Int32)
    return static_cast<int32_t>(v.iVal);
  if (v.kind == ClrVal::Kind::Int64)
    return v.iVal;
  if (v.kind == ClrVal::Kind::Float32 || v.kind == ClrVal::Kind::Float64)
    return static_cast<int64_t>(v.fVal);
  return v.kind == ClrVal::Kind::Null ? 0 : 1;
}

double asFloat(const ClrVal &v) {
  if (v.kind == ClrVal::Kind::Float32 || v.kind == ClrVal::Kind::Float64)
    return v.fVal;
  return static_cast<double>(asInt(v));
}

} // namespace

ClrInterpreter::ClrInterpreter(MLIRContext &ctx, const Assembly &asmRef,
                               unsigned maxSteps)
    : ctx(ctx), asmRef(asmRef), maxSteps(maxSteps) {}

void ClrInterpreter::ensureCctor(uint32_t typeRid, unsigned depth) {
  if (typeRid == 0 || typeRid >= asmRef.typeDefs().size())
    return;
  if (cctorsRun[typeRid] || depth > 8)
    return;
  cctorsRun[typeRid] = true;
  const auto &td = asmRef.typeDefs()[typeRid];
  for (uint32_t m = td.methodList; m < td.methodEnd && m < asmRef.methods().size(); ++m) {
    if (asmRef.methods()[m].name == ".cctor") {
      auto it = liftedCache.find(m);
      if (it == liftedCache.end()) {
        LiftOptions lo;
        lo.deobfuscate = false;
        lo.simplify = false;
        auto lr = liftMethod(ctx, asmRef, m, lo);
        if (!lr)
          return;
        it = liftedCache.emplace(m, std::move(lr.module)).first;
      }
      for (auto fn : it->second->getOps<func::FuncOp>()) {
        (void)runFuncImpl(fn, {}, depth + 1);
        break;
      }
      break;
    }
  }
}

ExecResult ClrInterpreter::runMethod(uint32_t methodRid,
                                     const std::vector<ClrVal> &args) {
  stepsUsed = 0;
  auto it = liftedCache.find(methodRid);
  if (it == liftedCache.end()) {
    LiftOptions lo;
    lo.deobfuscate = false;
    lo.simplify = false;
    auto lr = liftMethod(ctx, asmRef, methodRid, lo);
    if (!lr) {
      ExecResult r;
      r.error = lr.error;
      return r;
    }
    it = liftedCache.emplace(methodRid, std::move(lr.module)).first;
  }
  for (auto fn : it->second->getOps<func::FuncOp>())
    return runFuncImpl(fn, args, 0);

  ExecResult r;
  r.error = "no function in lifted module";
  return r;
}

ExecResult ClrInterpreter::runFunc(func::FuncOp func,
                                   const std::vector<ClrVal> &args) {
  stepsUsed = 0;
  return runFuncImpl(func, args, 0);
}

bool ClrInterpreter::evalBclCall(llvm::StringRef callee,
                                 const std::vector<ClrVal> &args, ClrVal &out,
                                 std::string &ex) {
  // System.String
  if ((callee == "System.String.get_Length" || callee == "String.get_Length") &&
      args.size() == 1 && args[0].kind == ClrVal::Kind::String) {
    out = ClrVal::makeI32(static_cast<int32_t>(args[0].strVal.size()));
    return true;
  }
  if ((callee == "System.String.get_Chars" || callee == "String.get_Chars") &&
      args.size() == 2 && args[0].kind == ClrVal::Kind::String) {
    int32_t idx = static_cast<int32_t>(asInt(args[1]));
    if (idx < 0 || static_cast<size_t>(idx) >= args[0].strVal.size()) {
      ex = "IndexOutOfRangeException";
      return true;
    }
    out = ClrVal::makeI32(static_cast<unsigned char>(args[0].strVal[idx]));
    return true;
  }
  if ((callee == "System.String.Concat" || callee == "String.Concat") &&
      !args.empty()) {
    std::string s;
    for (const auto &a : args) {
      if (a.kind == ClrVal::Kind::String) s += a.strVal;
      else if (a.kind == ClrVal::Kind::Int32 || a.kind == ClrVal::Kind::Int64)
        s += std::to_string(a.iVal);
    }
    out = ClrVal::makeString(std::move(s));
    return true;
  }
  if ((callee == "System.String.ToCharArray" || callee == "String.ToCharArray") &&
      args.size() == 1 && args[0].kind == ClrVal::Kind::String) {
    std::vector<uint16_t> chars;
    for (unsigned char c : args[0].strVal)
      chars.push_back(c);
    out = ClrVal::makeCharArray(std::move(chars));
    return true;
  }
  if ((callee == "System.String..ctor" || callee == "String..ctor") &&
      args.size() >= 1 && args[0].kind == ClrVal::Kind::CharArray &&
      args[0].charArr) {
    std::string s;
    size_t start = args.size() >= 3 ? static_cast<size_t>(asInt(args[1])) : 0;
    size_t count = args.size() >= 3 ? static_cast<size_t>(asInt(args[2]))
                                    : args[0].charArr->size();
    for (size_t i = start; i < start + count && i < args[0].charArr->size(); ++i)
      s.push_back(static_cast<char>((*args[0].charArr)[i] & 0xFFu));
    out = ClrVal::makeString(std::move(s));
    return true;
  }
  if ((callee == "System.String.op_Equality" || callee == "String.op_Equality") &&
      args.size() == 2 && args[0].kind == ClrVal::Kind::String &&
      args[1].kind == ClrVal::Kind::String) {
    out = ClrVal::makeI32(args[0].strVal == args[1].strVal ? 1 : 0);
    return true;
  }
  if ((callee == "System.String.op_Inequality" || callee == "String.op_Inequality") &&
      args.size() == 2 && args[0].kind == ClrVal::Kind::String &&
      args[1].kind == ClrVal::Kind::String) {
    out = ClrVal::makeI32(args[0].strVal != args[1].strVal ? 1 : 0);
    return true;
  }

  // System.Convert
  if ((callee == "System.Convert.FromBase64String" ||
       callee == "Convert.FromBase64String") &&
      args.size() == 1 && args[0].kind == ClrVal::Kind::String) {
    std::vector<uint8_t> bytes;
    if (!decodeBase64(args[0].strVal, bytes)) {
      ex = "FormatException";
      return true;
    }
    out = ClrVal::makeByteArray(std::move(bytes));
    return true;
  }
  if ((callee == "System.Convert.ToBase64String" ||
       callee == "Convert.ToBase64String") &&
      args.size() == 1 && args[0].kind == ClrVal::Kind::ByteArray &&
      args[0].byteArr) {
    out = ClrVal::makeString(encodeBase64(*args[0].byteArr));
    return true;
  }

  // System.Text.Encoding
  if (callee == "System.Text.Encoding.get_UTF8" ||
      callee == "System.Text.Encoding.get_ASCII" ||
      callee == "System.Text.Encoding.get_Unicode") {
    out = ClrVal::makeString(callee.str()); // encoding tag
    return true;
  }
  if (callee == "System.Text.Encoding.GetString" && args.size() >= 2 &&
      args[1].kind == ClrVal::Kind::ByteArray && args[1].byteArr) {
    const auto &b = *args[1].byteArr;
    size_t start = args.size() >= 4 ? static_cast<size_t>(asInt(args[2])) : 0;
    size_t len = args.size() >= 4 ? static_cast<size_t>(asInt(args[3])) : b.size();
    if (start > b.size()) start = b.size();
    len = std::min(len, b.size() - start);
    if (args[0].strVal.find("Unicode") != std::string::npos) {
      std::string s;
      for (size_t i = start; i + 1 < start + len; i += 2)
        s.push_back(static_cast<char>(b[i]));
      out = ClrVal::makeString(std::move(s));
    } else {
      out = ClrVal::makeString(
          std::string(reinterpret_cast<const char *>(b.data() + start), len));
    }
    return true;
  }
  if (callee == "System.Text.Encoding.GetBytes" && args.size() == 2 &&
      args[1].kind == ClrVal::Kind::String) {
    std::vector<uint8_t> b(args[1].strVal.begin(), args[1].strVal.end());
    out = ClrVal::makeByteArray(std::move(b));
    return true;
  }

  // System.Runtime.CompilerServices.RuntimeHelpers.InitializeArray
  if (callee.ends_with("RuntimeHelpers.InitializeArray") && args.size() == 2 &&
      args[1].kind == ClrVal::Kind::Token) {
    uint32_t fTok = args[1].tokenVal;
    if (tokenTable(fTok) == TableId::Field) {
      uint32_t fRid = tokenRid(fTok);
      if (fRid > 0 && fRid < asmRef.fields().size() &&
          asmRef.fields()[fRid].rva != 0) {
        if (args[0].kind == ClrVal::Kind::ByteArray && args[0].byteArr) {
          auto data = asmRef.sliceAtRva(asmRef.fields()[fRid].rva,
                                        args[0].byteArr->size());
          std::memcpy(args[0].byteArr->data(), data.data(), data.size());
          out = ClrVal::makeVoid();
          return true;
        }
        if (args[0].kind == ClrVal::Kind::IntArray && args[0].intArr) {
          auto data = asmRef.sliceAtRva(asmRef.fields()[fRid].rva,
                                        args[0].intArr->size() * 4);
          for (size_t i = 0; i < args[0].intArr->size() && (i + 1) * 4 <= data.size(); ++i)
            (*args[0].intArr)[i] = static_cast<int32_t>(
                llvm::support::endian::read32le(data.data() + i * 4));
          out = ClrVal::makeVoid();
          return true;
        }
      }
    }
  }

  // System.Math
  if ((callee == "System.Math.Abs" || callee == "Math.Abs") && args.size() == 1) {
    if (args[0].kind == ClrVal::Kind::Int32)
      out = ClrVal::makeI32(std::abs(static_cast<int32_t>(args[0].iVal)));
    else if (args[0].kind == ClrVal::Kind::Int64)
      out = ClrVal::makeI64(std::abs(args[0].iVal));
    else
      out = ClrVal::makeF64(std::fabs(asFloat(args[0])));
    return true;
  }
  if ((callee == "System.Math.Min" || callee == "Math.Min") && args.size() == 2) {
    out = ClrVal::makeI32(std::min(static_cast<int32_t>(asInt(args[0])),
                                   static_cast<int32_t>(asInt(args[1]))));
    return true;
  }
  if ((callee == "System.Math.Max" || callee == "Math.Max") && args.size() == 2) {
    out = ClrVal::makeI32(std::max(static_cast<int32_t>(asInt(args[0])),
                                   static_cast<int32_t>(asInt(args[1]))));
    return true;
  }

  return false;
}

ExecResult ClrInterpreter::runFuncImpl(func::FuncOp func,
                                       const std::vector<ClrVal> &args,
                                       unsigned depth) {
  ExecResult res;
  if (depth > 16) {
    res.error = "call depth exceeded";
    return res;
  }
  if (func.getBlocks().empty()) {
    res.error = "empty function";
    return res;
  }

  DenseMap<Value, ClrVal> env;
  Block *cur = &func.front();
  for (size_t i = 0; i < cur->getNumArguments(); ++i)
    env[cur->getArgument(i)] = i < args.size() ? args[i] : ClrVal::makeNull();

  auto getV = [&](Value v) -> ClrVal {
    auto it = env.find(v);
    return it == env.end() ? ClrVal::makeNull() : it->second;
  };

  while (cur) {
    Block *nextBlock = nullptr;
    SmallVector<ClrVal> nextArgs;

    for (Operation &op : *cur) {
      if (++stepsUsed > maxSteps) {
        res.error = "step budget exceeded";
        res.steps = stepsUsed;
        return res;
      }

      if (auto cOp = dyn_cast<arith::ConstantIntOp>(op)) {
        int64_t v = cOp.value();
        env[cOp.getResult()] = cOp.getType().getIntOrFloatBitWidth() <= 32
                                   ? ClrVal::makeI32(static_cast<int32_t>(v))
                                   : ClrVal::makeI64(v);
      } else if (auto cOp = dyn_cast<arith::ConstantFloatOp>(op)) {
        double v = cOp.value().convertToDouble();
        env[cOp.getResult()] = cOp.getType().isF32()
                                   ? ClrVal::makeF32(static_cast<float>(v))
                                   : ClrVal::makeF64(v);
      } else if (auto nOp = dyn_cast<clrir::NullOp>(op)) {
        env[nOp.getResult()] = ClrVal::makeNull();
      } else if (auto sOp = dyn_cast<clrir::LdstrOp>(op)) {
        env[sOp.getResult()] = ClrVal::makeString(sOp.getValue().str());
      } else if (auto tOp = dyn_cast<clrir::LdtokenOp>(op)) {
        env[tOp.getResult()] = ClrVal::makeToken(tOp.getToken());
      } else if (auto laOp = dyn_cast<clrir::LocalAllocOp>(op)) {
        ClrVal slot;
        slot.kind = ClrVal::Kind::ByRef;
        slot.refTarget = std::make_shared<ClrVal>(ClrVal::makeI32(0));
        env[laOp.getSlot()] = slot;
      } else if (auto llOp = dyn_cast<clrir::LocalLoadOp>(op)) {
        ClrVal slot = getV(llOp.getSlot());
        env[llOp.getResult()] =
            slot.refTarget ? *slot.refTarget : ClrVal::makeNull();
      } else if (auto lsOp = dyn_cast<clrir::LocalStoreOp>(op)) {
        ClrVal slot = getV(lsOp.getSlot());
        if (slot.refTarget)
          *slot.refTarget = getV(lsOp.getValue());
      } else if (auto addOp = dyn_cast<arith::AddIOp>(op)) {
        int64_t r = asInt(getV(addOp.getLhs())) + asInt(getV(addOp.getRhs()));
        env[addOp.getResult()] = addOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(r);
      } else if (auto subOp = dyn_cast<arith::SubIOp>(op)) {
        int64_t r = asInt(getV(subOp.getLhs())) - asInt(getV(subOp.getRhs()));
        env[subOp.getResult()] = subOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(r);
      } else if (auto mulOp = dyn_cast<arith::MulIOp>(op)) {
        int64_t r = asInt(getV(mulOp.getLhs())) * asInt(getV(mulOp.getRhs()));
        env[mulOp.getResult()] = mulOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(r);
      } else if (auto divOp = dyn_cast<arith::DivSIOp>(op)) {
        int64_t rhs = asInt(getV(divOp.getRhs()));
        if (rhs == 0) { res.exception = "DivideByZeroException"; res.steps = stepsUsed; return res; }
        int64_t r = asInt(getV(divOp.getLhs())) / rhs;
        env[divOp.getResult()] = divOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(r);
      } else if (auto divOp = dyn_cast<arith::DivUIOp>(op)) {
        uint64_t rhs = static_cast<uint64_t>(asInt(getV(divOp.getRhs())));
        if (rhs == 0) { res.exception = "DivideByZeroException"; res.steps = stepsUsed; return res; }
        uint64_t lhs = divOp.getType().getIntOrFloatBitWidth() <= 32
                           ? static_cast<uint32_t>(asInt(getV(divOp.getLhs())))
                           : static_cast<uint64_t>(asInt(getV(divOp.getLhs())));
        uint64_t r = lhs / (divOp.getType().getIntOrFloatBitWidth() <= 32
                                ? static_cast<uint32_t>(rhs) : rhs);
        env[divOp.getResult()] = divOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(static_cast<int64_t>(r));
      } else if (auto remOp = dyn_cast<arith::RemSIOp>(op)) {
        int64_t rhs = asInt(getV(remOp.getRhs()));
        if (rhs == 0) { res.exception = "DivideByZeroException"; res.steps = stepsUsed; return res; }
        int64_t r = asInt(getV(remOp.getLhs())) % rhs;
        env[remOp.getResult()] = remOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(r);
      } else if (auto remOp = dyn_cast<arith::RemUIOp>(op)) {
        uint64_t rhs = static_cast<uint64_t>(asInt(getV(remOp.getRhs())));
        if (rhs == 0) { res.exception = "DivideByZeroException"; res.steps = stepsUsed; return res; }
        uint64_t lhs = remOp.getType().getIntOrFloatBitWidth() <= 32
                           ? static_cast<uint32_t>(asInt(getV(remOp.getLhs())))
                           : static_cast<uint64_t>(asInt(getV(remOp.getLhs())));
        uint64_t r = lhs % (remOp.getType().getIntOrFloatBitWidth() <= 32
                                ? static_cast<uint32_t>(rhs) : rhs);
        env[remOp.getResult()] = remOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(static_cast<int64_t>(r));
      } else if (auto andOp = dyn_cast<arith::AndIOp>(op)) {
        int64_t r = asInt(getV(andOp.getLhs())) & asInt(getV(andOp.getRhs()));
        env[andOp.getResult()] = andOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(r);
      } else if (auto orOp = dyn_cast<arith::OrIOp>(op)) {
        int64_t r = asInt(getV(orOp.getLhs())) | asInt(getV(orOp.getRhs()));
        env[orOp.getResult()] = orOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(r);
      } else if (auto xorOp = dyn_cast<arith::XOrIOp>(op)) {
        int64_t r = asInt(getV(xorOp.getLhs())) ^ asInt(getV(xorOp.getRhs()));
        env[xorOp.getResult()] = xorOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(r))
                                     : ClrVal::makeI64(r);
      } else if (auto shlOp = dyn_cast<arith::ShLIOp>(op)) {
        int64_t l = asInt(getV(shlOp.getLhs()));
        int64_t s = asInt(getV(shlOp.getRhs()));
        if (shlOp.getType().getIntOrFloatBitWidth() <= 32)
          env[shlOp.getResult()] = ClrVal::makeI32(static_cast<int32_t>(
              static_cast<uint32_t>(l) << (s & 31)));
        else
          env[shlOp.getResult()] = ClrVal::makeI64(static_cast<int64_t>(
              static_cast<uint64_t>(l) << (s & 63)));
      } else if (auto shrOp = dyn_cast<arith::ShRSIOp>(op)) {
        int64_t l = asInt(getV(shrOp.getLhs()));
        int64_t s = asInt(getV(shrOp.getRhs()));
        if (shrOp.getType().getIntOrFloatBitWidth() <= 32)
          env[shrOp.getResult()] = ClrVal::makeI32(static_cast<int32_t>(l) >> (s & 31));
        else
          env[shrOp.getResult()] = ClrVal::makeI64(l >> (s & 63));
      } else if (auto shrOp = dyn_cast<arith::ShRUIOp>(op)) {
        int64_t l = asInt(getV(shrOp.getLhs()));
        int64_t s = asInt(getV(shrOp.getRhs()));
        if (shrOp.getType().getIntOrFloatBitWidth() <= 32)
          env[shrOp.getResult()] = ClrVal::makeI32(static_cast<int32_t>(
              static_cast<uint32_t>(l) >> (s & 31)));
        else
          env[shrOp.getResult()] = ClrVal::makeI64(static_cast<int64_t>(
              static_cast<uint64_t>(l) >> (s & 63)));
      } else if (auto cmpOp = dyn_cast<arith::CmpIOp>(op)) {
        int64_t l = asInt(getV(cmpOp.getLhs())), r = asInt(getV(cmpOp.getRhs()));
        uint64_t ul = static_cast<uint64_t>(l), ur = static_cast<uint64_t>(r);
        if (cmpOp.getLhs().getType().getIntOrFloatBitWidth() <= 32) {
          ul = static_cast<uint32_t>(l);
          ur = static_cast<uint32_t>(r);
        }
        bool b = false;
        switch (cmpOp.getPredicate()) {
        case arith::CmpIPredicate::eq: b = (l == r); break;
        case arith::CmpIPredicate::ne: b = (l != r); break;
        case arith::CmpIPredicate::slt: b = (l < r); break;
        case arith::CmpIPredicate::sle: b = (l <= r); break;
        case arith::CmpIPredicate::sgt: b = (l > r); break;
        case arith::CmpIPredicate::sge: b = (l >= r); break;
        case arith::CmpIPredicate::ult: b = (ul < ur); break;
        case arith::CmpIPredicate::ule: b = (ul <= ur); break;
        case arith::CmpIPredicate::ugt: b = (ul > ur); break;
        case arith::CmpIPredicate::uge: b = (ul >= ur); break;
        }
        env[cmpOp.getResult()] = ClrVal::makeI32(b ? 1 : 0);
      } else if (auto extOp = dyn_cast<arith::ExtUIOp>(op)) {
        int64_t v = asInt(getV(extOp.getIn()));
        env[extOp.getResult()] = extOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(v))
                                     : ClrVal::makeI64(static_cast<uint32_t>(v));
      } else if (auto extOp = dyn_cast<arith::ExtSIOp>(op)) {
        int64_t v = asInt(getV(extOp.getIn()));
        env[extOp.getResult()] = extOp.getType().getIntOrFloatBitWidth() <= 32
                                     ? ClrVal::makeI32(static_cast<int32_t>(v))
                                     : ClrVal::makeI64(v);
      } else if (auto trOp = dyn_cast<arith::TruncIOp>(op)) {
        int64_t v = asInt(getV(trOp.getIn()));
        env[trOp.getResult()] = ClrVal::makeI32(static_cast<int32_t>(v));
      } else if (auto convOp = dyn_cast<clrir::ConvOp>(op)) {
        ClrVal in = getV(convOp.getValue());
        llvm::StringRef tgt = convOp.getTarget();
        int64_t iv = asInt(in);
        if (tgt == "conv.u1") env[convOp.getResult()] = ClrVal::makeI32(iv & 0xFF);
        else if (tgt == "conv.i1") env[convOp.getResult()] = ClrVal::makeI32(static_cast<int8_t>(iv));
        else if (tgt == "conv.u2") env[convOp.getResult()] = ClrVal::makeI32(iv & 0xFFFF);
        else if (tgt == "conv.i2") env[convOp.getResult()] = ClrVal::makeI32(static_cast<int16_t>(iv));
        else if (tgt == "conv.i4" || tgt == "conv.u4") env[convOp.getResult()] = ClrVal::makeI32(static_cast<int32_t>(iv));
        else if (tgt == "conv.i8" || tgt == "conv.u8" || tgt == "conv.i" || tgt == "conv.u")
          env[convOp.getResult()] = ClrVal::makeI64(iv);
        else if (tgt == "conv.r4") env[convOp.getResult()] = ClrVal::makeF32(static_cast<float>(asFloat(in)));
        else if (tgt == "conv.r8" || tgt == "conv.r.un") env[convOp.getResult()] = ClrVal::makeF64(asFloat(in));
        else env[convOp.getResult()] = in;
      } else if (auto naOp = dyn_cast<clrir::NewarrOp>(op)) {
        int64_t len = asInt(getV(naOp.getLength()));
        if (len < 0 || len > 1000000) {
          res.error = "invalid array length";
          return res;
        }
        llvm::StringRef et = naOp.getElemType();
        if (et == "byte" || et == "System.Byte" || et == "sbyte")
          env[naOp.getResult()] = ClrVal::makeByteArray(std::vector<uint8_t>(len, 0));
        else if (et == "char" || et == "System.Char")
          env[naOp.getResult()] = ClrVal::makeCharArray(std::vector<uint16_t>(len, 0));
        else
          env[naOp.getResult()] = ClrVal::makeIntArray(std::vector<int64_t>(len, 0));
      } else if (auto llOp = dyn_cast<clrir::LdlenOp>(op)) {
        ClrVal arr = getV(llOp.getArray());
        int32_t len = 0;
        if (arr.kind == ClrVal::Kind::ByteArray && arr.byteArr) len = static_cast<int32_t>(arr.byteArr->size());
        else if (arr.kind == ClrVal::Kind::CharArray && arr.charArr) len = static_cast<int32_t>(arr.charArr->size());
        else if (arr.kind == ClrVal::Kind::IntArray && arr.intArr) len = static_cast<int32_t>(arr.intArr->size());
        env[llOp.getLength()] = ClrVal::makeI32(len);
      } else if (auto leOp = dyn_cast<clrir::LdelemOp>(op)) {
        ClrVal arr = getV(leOp.getArray());
        int64_t idx = asInt(getV(leOp.getIndex()));
        if (arr.kind == ClrVal::Kind::ByteArray && arr.byteArr &&
            idx >= 0 && static_cast<size_t>(idx) < arr.byteArr->size())
          env[leOp.getResult()] = ClrVal::makeI32((*arr.byteArr)[idx]);
        else if (arr.kind == ClrVal::Kind::CharArray && arr.charArr &&
                 idx >= 0 && static_cast<size_t>(idx) < arr.charArr->size())
          env[leOp.getResult()] = ClrVal::makeI32((*arr.charArr)[idx]);
        else if (arr.kind == ClrVal::Kind::IntArray && arr.intArr &&
                 idx >= 0 && static_cast<size_t>(idx) < arr.intArr->size())
          env[leOp.getResult()] = ClrVal::makeI32(static_cast<int32_t>((*arr.intArr)[idx]));
        else {
          res.exception = "IndexOutOfRangeException";
          return res;
        }
      } else if (auto seOp = dyn_cast<clrir::StelemOp>(op)) {
        ClrVal arr = getV(seOp.getArray());
        int64_t idx = asInt(getV(seOp.getIndex()));
        ClrVal val = getV(seOp.getValue());
        if (arr.kind == ClrVal::Kind::ByteArray && arr.byteArr &&
            idx >= 0 && static_cast<size_t>(idx) < arr.byteArr->size())
          (*arr.byteArr)[idx] = static_cast<uint8_t>(asInt(val));
        else if (arr.kind == ClrVal::Kind::CharArray && arr.charArr &&
                 idx >= 0 && static_cast<size_t>(idx) < arr.charArr->size())
          (*arr.charArr)[idx] = static_cast<uint16_t>(asInt(val));
        else if (arr.kind == ClrVal::Kind::IntArray && arr.intArr &&
                 idx >= 0 && static_cast<size_t>(idx) < arr.intArr->size())
          (*arr.intArr)[idx] = asInt(val);
      } else if (auto sfOp = dyn_cast<clrir::LdsfldOp>(op)) {
        uint32_t tok = sfOp.getToken();
        if (tokenTable(tok) == TableId::Field) {
          uint32_t fRid = tokenRid(tok);
          if (fRid > 0 && fRid < asmRef.fields().size())
            ensureCctor(asmRef.fields()[fRid].ownerTypeRid, depth);
        }
        auto it = staticFields.find(sfOp.getField().str());
        env[sfOp.getResult()] = it != staticFields.end() ? it->second : ClrVal::makeNull();
      } else if (auto sfOp = dyn_cast<clrir::StsfldOp>(op)) {
        staticFields[sfOp.getField().str()] = getV(sfOp.getValue());
      } else if (auto callOp = dyn_cast<clrir::CallOp>(op)) {
        std::vector<ClrVal> cArgs;
        for (Value a : callOp.getArgs())
          cArgs.push_back(getV(a));
        ClrVal cOut = ClrVal::makeVoid();
        std::string cEx;
        if (evalBclCall(callOp.getCallee(), cArgs, cOut, cEx)) {
          if (!cEx.empty()) {
            res.exception = cEx;
            res.steps = stepsUsed;
            return res;
          }
          if (callOp.getNumResults() == 1)
            env[callOp.getResult(0)] = cOut;
        } else if (tokenTable(callOp.getToken()) == TableId::MethodDef) {
          uint32_t mRid = tokenRid(callOp.getToken());
          if (mRid > 0 && mRid < asmRef.methods().size())
            ensureCctor(asmRef.methods()[mRid].ownerTypeRid, depth);
          auto it = liftedCache.find(mRid);
          if (it == liftedCache.end()) {
            LiftOptions lo;
            lo.deobfuscate = false;
            lo.simplify = false;
            auto lr = liftMethod(ctx, asmRef, mRid, lo);
            if (!lr) {
              res.error = "cannot lift callee: " + callOp.getCallee().str();
              return res;
            }
            it = liftedCache.emplace(mRid, std::move(lr.module)).first;
          }
          func::FuncOp calleeFn;
          for (auto fn : it->second->getOps<func::FuncOp>()) {
            calleeFn = fn;
            break;
          }
          auto sub = runFuncImpl(calleeFn, cArgs, depth + 1);
          if (!sub.ok) {
            res.exception = sub.exception;
            res.error = sub.error;
            res.steps = stepsUsed;
            return res;
          }
          if (callOp.getNumResults() == 1)
            env[callOp.getResult(0)] = sub.value;
        } else {
          res.error = "unmodelled call: " + callOp.getCallee().str();
          res.steps = stepsUsed;
          return res;
        }
      } else if (auto brOp = dyn_cast<cf::BranchOp>(op)) {
        nextBlock = brOp.getDest();
        for (Value a : brOp.getDestOperands())
          nextArgs.push_back(getV(a));
      } else if (auto cbrOp = dyn_cast<cf::CondBranchOp>(op)) {
        bool cond = asInt(getV(cbrOp.getCondition())) != 0;
        nextBlock = cond ? cbrOp.getTrueDest() : cbrOp.getFalseDest();
        for (Value a : (cond ? cbrOp.getTrueDestOperands()
                             : cbrOp.getFalseDestOperands()))
          nextArgs.push_back(getV(a));
      } else if (auto swOp = dyn_cast<cf::SwitchOp>(op)) {
        int32_t sel = static_cast<int32_t>(asInt(getV(swOp.getFlag())));
        nextBlock = swOp.getDefaultDestination();
        auto ops = swOp.getDefaultOperands();
        if (auto vals = swOp.getCaseValues()) {
          unsigned idx = 0;
          for (auto cv : *vals) {
            if (static_cast<int32_t>(cv.getSExtValue()) == sel) {
              nextBlock = swOp.getCaseDestinations()[idx];
              ops = swOp.getCaseOperands(idx);
              break;
            }
            ++idx;
          }
        }
        for (Value a : ops)
          nextArgs.push_back(getV(a));
      } else if (auto lvOp = dyn_cast<clrir::LeaveOp>(op)) {
        nextBlock = lvOp.getDest();
      } else if (auto retOp = dyn_cast<func::ReturnOp>(op)) {
        res.ok = true;
        res.value = retOp.getNumOperands() > 0 ? getV(retOp.getOperand(0))
                                               : ClrVal::makeVoid();
        res.steps = stepsUsed;
        return res;
      } else if (isa<clrir::ThrowOp>(op) || isa<clrir::RethrowOp>(op)) {
        res.exception = "Exception";
        res.steps = stepsUsed;
        return res;
      } else if (isa<clrir::EndfinallyOp>(op) || isa<clrir::EndfilterOp>(op)) {
        res.ok = true;
        res.value = ClrVal::makeVoid();
        res.steps = stepsUsed;
        return res;
      } else {
        res.error = "unsupported op in interpreter: " + op.getName().getStringRef().str();
        res.steps = stepsUsed;
        return res;
      }
    }

    cur = nextBlock;
    if (cur) {
      for (size_t i = 0; i < cur->getNumArguments() && i < nextArgs.size(); ++i)
        env[cur->getArgument(i)] = nextArgs[i];
    }
  }

  res.ok = true;
  res.steps = stepsUsed;
  return res;
}

} // namespace kraftwerk::cil
