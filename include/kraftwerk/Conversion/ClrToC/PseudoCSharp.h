//===- PseudoCSharp.h - CLR MLIR to pseudo-C# printer ------------*- C++ -*-===//
//
// Prints lifted `clr` MLIR methods as structured, idiomatic pseudo-C#
// (properties, operators, string concatenation, new/arrays, if/else, while,
// switch, try/catch/finally, Portable PDB local names).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_CONVERSION_CLRTOC_PSEUDOCSHARP_H
#define KRAFTWERK_CONVERSION_CLRTOC_PSEUDOCSHARP_H

#include "kraftwerk/Clr/Assembly.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <map>
#include <string>

namespace kraftwerk::clr {

struct PseudoCSharpOptions {
  bool includeHeader = true;
  std::map<std::string, std::string> userNames; // optional user renames
};

/// Print a lifted `clr` MLIR ModuleOp as pseudo-C#.
std::string printPseudoCSharp(mlir::ModuleOp mod, const Assembly &asmRef,
                              uint32_t methodRid,
                              const PseudoCSharpOptions &opts = {});

/// Print a TypeDef (1-based RID) declaration outline (fields, properties,
/// method signatures) as C#.
std::string printTypeOutlineCSharp(const Assembly &asmRef, uint32_t typeRid);

} // namespace kraftwerk::clr

#endif
