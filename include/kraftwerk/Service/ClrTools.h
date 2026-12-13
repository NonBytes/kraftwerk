//===- ClrTools.h - Agent tools for .NET assemblies --------------*- C++ -*-===//

#ifndef KRAFTWERK_SERVICE_CLRTOOLS_H
#define KRAFTWERK_SERVICE_CLRTOOLS_H

#include "kraftwerk/Service/AssemblySession.h"
#include "llvm/Support/JSON.h"

#include <string>

namespace kraftwerk::service {

/// Tool schema array for LLM agents analyzing a .NET assembly.
llvm::json::Array clrToolSchemas();

/// Execute a named .NET tool on `session`.
llvm::json::Value runClrTool(AssemblySession &session, llvm::StringRef name,
                             const llvm::json::Object &args);

} // namespace kraftwerk::service

#endif
