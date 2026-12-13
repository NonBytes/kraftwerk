//===- IlPrinter.h - ildasm-style IL disassembler ----------------*- C++ -*-===//
//
// Prints a decoded CIL method body (locals, instructions with resolved tokens,
// branch labels, exception handling clauses) and records per-line IL offsets
// for Studio synchronization.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_CLR_ILPRINTER_H
#define KRAFTWERK_CLR_ILPRINTER_H

#include "kraftwerk/Clr/Assembly.h"
#include "kraftwerk/Clr/CilInstruction.h"

#include <cstdint>
#include <string>
#include <vector>

namespace kraftwerk::clr {

struct IlListing {
  std::string text;
  /// Map from 1-based line number to IL byte offset (-1 for header/directive lines).
  std::vector<int32_t> lineToOffset;
};

/// Format a MethodDef (1-based RID) as an ildasm-style IL listing.
IlListing formatMethodIL(const Assembly &asmRef, uint32_t methodRid);

/// Escape a UTF-8 string as a C# / IL double-quoted string literal.
std::string escapeCSharpString(llvm::StringRef s);

} // namespace kraftwerk::clr

#endif
