//===- ClrDeobf.h - Deobfuscation passes on the CLR dialect ------*- C++ -*-===//
//
// Sound deobfuscation passes over lifted `clr` MLIR:
//  - String & constant decryption via the sandboxed ClrInterpreter
//  - Proxy method call inlining
//  - Constant branch/switch folding & dead code elimination
//  - Unreadable identifier sanitization
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_CIL_CLRDEOBF_H
#define KRAFTWERK_TARGET_CIL_CLRDEOBF_H

#include "kraftwerk/Clr/Assembly.h"
#include "kraftwerk/Target/Cil/CilLift.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"

#include <string>

namespace kraftwerk::cil {

/// Run the CLR deobfuscation pipeline on a lifted module, updating `stats`.
void runClrDeobfuscation(mlir::MLIRContext &ctx, mlir::ModuleOp mod,
                         const clr::Assembly &asmRef, LiftStats &stats);

/// Returns true if `name` is unreadable/obfuscated (control chars, non-ASCII,
/// empty, or excessively long).
bool isObfuscatedName(llvm::StringRef name);

/// Produce a stable readable identifier for an obfuscated name.
std::string sanitizeIdentifier(llvm::StringRef name, llvm::StringRef prefix,
                               uint32_t token);

} // namespace kraftwerk::cil

#endif
