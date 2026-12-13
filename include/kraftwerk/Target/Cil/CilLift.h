//===- CilLift.h - CIL bytecode to CLR MLIR lifter ---------------*- C++ -*-===//
//
// Lifts a decoded .NET CIL method body into a verified MLIR module using the
// `clr`, `arith`, `cf`, and `func` dialects, with stack-to-SSA conversion,
// type flow, local slots, and exception clause metadata.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_CIL_CILLIFT_H
#define KRAFTWERK_TARGET_CIL_CILLIFT_H

#include "kraftwerk/Clr/Assembly.h"
#include "kraftwerk/Clr/CilInstruction.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include <cstdint>
#include <string>
#include <vector>

namespace kraftwerk::cil {

struct LiftOptions {
  bool deobfuscate = true;
  bool simplify = true;
};

struct LiftStats {
  unsigned decryptedStrings = 0;
  unsigned inlinedProxies = 0;
  unsigned foldedConstants = 0;
  unsigned unflattenedSwitches = 0;
  unsigned renamedSymbols = 0;
};

struct LiftResult {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  std::string error;
  LiftStats stats;

  explicit operator bool() const { return static_cast<bool>(module) && error.empty(); }
};

/// Register all dialects needed for CIL lifting (`clr`, `arith`, `cf`, `func`).
void registerCilDialects(mlir::MLIRContext &ctx);

/// Lift a single MethodDef (1-based RID) into a verified MLIR ModuleOp.
LiftResult liftMethod(mlir::MLIRContext &ctx, const clr::Assembly &asmRef,
                      uint32_t methodRid, const LiftOptions &opts = {});

/// Convert a ClrType to its MLIR representation in the `clr` dialect.
mlir::Type clrTypeToMlir(mlir::MLIRContext &ctx, const clr::ClrType *ty,
                         const clr::Assembly &asmRef);

} // namespace kraftwerk::cil

#endif
