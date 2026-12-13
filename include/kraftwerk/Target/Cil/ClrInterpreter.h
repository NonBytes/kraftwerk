//===- ClrInterpreter.h - Sandboxed CLR MLIR interpreter ---------*- C++ -*-===//
//
// Evaluates lifted `clr` MLIR methods with concrete values and a budget,
// modelling core BCL methods (string, Encoding, Convert, BitConverter, Buffer,
// RuntimeHelpers.InitializeArray) and static constructors for string/constant
// decryption and difftesting.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_CIL_CLRINTERPRETER_H
#define KRAFTWERK_TARGET_CIL_CLRINTERPRETER_H

#include "kraftwerk/Clr/Assembly.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/MLIRContext.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace kraftwerk::cil {

struct ClrVal {
  enum class Kind {
    Void,
    Null,
    Int32,
    Int64,
    Float32,
    Float64,
    String,
    IntArray,
    ByteArray,
    CharArray,
    StringArray,
    Object,
    ByRef,
    Token,
  };

  Kind kind = Kind::Null;
  int64_t iVal = 0;
  double fVal = 0.0;
  std::string strVal;
  uint32_t tokenVal = 0;
  std::shared_ptr<std::vector<uint8_t>> byteArr;
  std::shared_ptr<std::vector<int64_t>> intArr;
  std::shared_ptr<std::vector<uint16_t>> charArr;
  std::shared_ptr<std::vector<std::string>> strArr;
  std::shared_ptr<std::map<std::string, ClrVal>> fields;
  std::shared_ptr<ClrVal> refTarget;

  static ClrVal makeVoid() { ClrVal v; v.kind = Kind::Void; return v; }
  static ClrVal makeNull() { ClrVal v; v.kind = Kind::Null; return v; }
  static ClrVal makeI32(int32_t x) { ClrVal v; v.kind = Kind::Int32; v.iVal = x; return v; }
  static ClrVal makeI64(int64_t x) { ClrVal v; v.kind = Kind::Int64; v.iVal = x; return v; }
  static ClrVal makeF32(float x) { ClrVal v; v.kind = Kind::Float32; v.fVal = x; return v; }
  static ClrVal makeF64(double x) { ClrVal v; v.kind = Kind::Float64; v.fVal = x; return v; }
  static ClrVal makeString(std::string s) {
    ClrVal v;
    v.kind = Kind::String;
    v.strVal = std::move(s);
    return v;
  }
  static ClrVal makeByteArray(std::vector<uint8_t> b) {
    ClrVal v;
    v.kind = Kind::ByteArray;
    v.byteArr = std::make_shared<std::vector<uint8_t>>(std::move(b));
    return v;
  }
  static ClrVal makeIntArray(std::vector<int64_t> a) {
    ClrVal v;
    v.kind = Kind::IntArray;
    v.intArr = std::make_shared<std::vector<int64_t>>(std::move(a));
    return v;
  }
  static ClrVal makeCharArray(std::vector<uint16_t> c) {
    ClrVal v;
    v.kind = Kind::CharArray;
    v.charArr = std::make_shared<std::vector<uint16_t>>(std::move(c));
    return v;
  }
  static ClrVal makeToken(uint32_t tok) {
    ClrVal v;
    v.kind = Kind::Token;
    v.tokenVal = tok;
    return v;
  }

  std::string format() const;
};

struct ExecResult {
  bool ok = false;
  ClrVal value;
  std::string exception;
  std::string error;
  unsigned steps = 0;
};

class ClrInterpreter {
public:
  ClrInterpreter(mlir::MLIRContext &ctx, const clr::Assembly &asmRef,
                 unsigned maxSteps = 50000);

  /// Execute a MethodDef (1-based RID) with the given arguments.
  ExecResult runMethod(uint32_t methodRid, const std::vector<ClrVal> &args);

  /// Execute an already-lifted FuncOp with the given arguments.
  ExecResult runFunc(mlir::func::FuncOp func, const std::vector<ClrVal> &args);

private:
  ExecResult runFuncImpl(mlir::func::FuncOp func,
                         const std::vector<ClrVal> &args, unsigned depth);
  bool evalBclCall(llvm::StringRef callee, const std::vector<ClrVal> &args,
                   ClrVal &out, std::string &ex);
  void ensureCctor(uint32_t typeRid, unsigned depth);

  mlir::MLIRContext &ctx;
  const clr::Assembly &asmRef;
  unsigned maxSteps;
  unsigned stepsUsed = 0;
  std::map<std::string, ClrVal> staticFields;
  std::map<uint32_t, bool> cctorsRun;
  std::map<uint32_t, mlir::OwningOpRef<mlir::ModuleOp>> liftedCache;
};

} // namespace kraftwerk::cil

#endif
