//===- kraftwerk-clr.cpp - .NET CIL CLI tool ---------------------*- C++ -*-===//
//
// Command-line driver for Kraftwerk's .NET front end:
//   kraftwerk-clr <assembly> list
//   kraftwerk-clr <assembly> il <method-name-or-token>
//   kraftwerk-clr <assembly> lift <method-name-or-token> [--deobfuscate]
//   kraftwerk-clr <assembly> decompile <method-name-or-token> [--deobfuscate]
//   kraftwerk-clr <assembly> eval <method-name-or-token> [args...]
//   kraftwerk-clr <assembly> verify-all
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Clr/Assembly.h"
#include "kraftwerk/Clr/IlPrinter.h"
#include "kraftwerk/Conversion/ClrToC/PseudoCSharp.h"
#include "kraftwerk/Target/Cil/CilLift.h"
#include "kraftwerk/Target/Cil/ClrDeobf.h"
#include "kraftwerk/Target/Cil/ClrInterpreter.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdlib>
#include <string>
#include <vector>

using namespace kraftwerk::clr;
using namespace kraftwerk::cil;

namespace {

uint32_t findMethodRid(const Assembly &a, llvm::StringRef query) {
  // Check hex token (0x06000001) or decimal RID
  if (query.starts_with("0x") || query.starts_with("0X")) {
    uint32_t tok = 0;
    if (!query.drop_front(2).getAsInteger(16, tok)) {
      if (tokenTable(tok) == TableId::MethodDef)
        return tokenRid(tok);
      return tok;
    }
  }
  uint32_t exactMatch = 0;
  uint32_t suffixMatch = 0;
  for (uint32_t m = 1; m < a.methods().size(); ++m) {
    std::string full = a.formatTokenCSharp(makeToken(TableId::MethodDef, m));
    if (full == query)
      return m;
    if (a.methods()[m].name == query && exactMatch == 0)
      exactMatch = m;
    if (llvm::StringRef(full).ends_with("." + query.str()) && suffixMatch == 0)
      suffixMatch = m;
  }
  return suffixMatch ? suffixMatch : exactMatch;
}

void printUsage() {
  llvm::errs()
      << "Usage: kraftwerk-clr <assembly.dll|.exe> <command> [args...]\n"
      << "Commands:\n"
      << "  list                         List types, methods, strings, resources\n"
      << "  il <method>                  Print ildasm-style IL listing\n"
      << "  lift <method> [--deobf]      Lift method to clr MLIR\n"
      << "  decompile <method> [--deobf] Print pseudo-C#\n"
      << "  eval <method> [args...]      Run method in clr interpreter\n"
      << "  verify-all                   Lift & verify every IL method\n";
}

} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM X(argc, argv);
  if (argc < 3) {
    printUsage();
    return 1;
  }

  std::string asmPath = argv[1];
  std::string cmd = argv[2];

  auto asmOrErr = Assembly::open(asmPath);
  if (!asmOrErr) {
    llvm::errs() << "error: " << llvm::toString(asmOrErr.takeError()) << "\n";
    return 1;
  }
  const Assembly &a = **asmOrErr;

  if (cmd == "list") {
    llvm::outs() << "Assembly: " << a.assemblyName()
                 << " (metadata " << a.metadataVersion() << ", "
                 << (a.isPE32Plus() ? "PE32+" : "PE32") << ", "
                 << a.pointerBits() << "-bit)\n";
    llvm::outs() << "Types: " << (a.typeDefs().size() > 0 ? a.typeDefs().size() - 1 : 0)
                 << ", Methods: " << (a.methods().size() > 0 ? a.methods().size() - 1 : 0)
                 << ", Resources: " << (a.manifestResources().size() > 0 ? a.manifestResources().size() - 1 : 0)
                 << "\n";
    for (uint32_t t = 1; t < a.typeDefs().size(); ++t) {
      const auto &td = a.typeDefs()[t];
      llvm::outs() << "type 0x" << llvm::format_hex_no_prefix(makeToken(TableId::TypeDef, t), 8)
                   << " " << a.typeDefFullName(t) << "\n";
      for (uint32_t m = td.methodList; m < td.methodEnd && m < a.methods().size(); ++m) {
        const auto &mr = a.methods()[m];
        llvm::outs() << "  method 0x"
                     << llvm::format_hex_no_prefix(makeToken(TableId::MethodDef, m), 8)
                     << " " << mr.name << " (rva=0x"
                     << llvm::format_hex_no_prefix(mr.rva, 1) << ")\n";
      }
    }
    return 0;
  }

  if (cmd == "verify-all") {
    mlir::MLIRContext ctx;
    registerCilDialects(ctx);
    unsigned total = 0, passed = 0, failed = 0;
    for (uint32_t m = 1; m < a.methods().size(); ++m) {
      if (!a.readMethodBody(m))
        continue;
      ++total;
      LiftOptions lo;
      lo.deobfuscate = false;
      lo.simplify = true;
      auto lr = liftMethod(ctx, a, m, lo);
      if (lr) {
        ++passed;
      } else {
        ++failed;
        llvm::errs() << "FAIL 0x"
                     << llvm::format_hex_no_prefix(makeToken(TableId::MethodDef, m), 8)
                     << " " << a.formatTokenCSharp(makeToken(TableId::MethodDef, m))
                     << ": " << lr.error << "\n";
      }
    }
    llvm::outs() << "Verified " << passed << "/" << total
                 << " IL methods (" << failed << " failed)\n";
    return failed == 0 ? 0 : 1;
  }

  if (argc < 4) {
    printUsage();
    return 1;
  }
  std::string query = argv[3];
  uint32_t mRid = findMethodRid(a, query);
  if (mRid == 0) {
    llvm::errs() << "error: method not found: " << query << "\n";
    return 1;
  }

  bool deobf = false;
  for (int i = 4; i < argc; ++i) {
    llvm::StringRef arg(argv[i]);
    if (arg == "--deobfuscate" || arg == "--deobf")
      deobf = true;
  }

  if (cmd == "il") {
    auto listing = formatMethodIL(a, mRid);
    llvm::outs() << listing.text;
    return 0;
  }

  mlir::MLIRContext ctx;
  registerCilDialects(ctx);

  if (cmd == "lift" || cmd == "decompile") {
    LiftOptions lo;
    lo.deobfuscate = deobf;
    lo.simplify = true;
    auto lr = liftMethod(ctx, a, mRid, lo);
    if (!lr) {
      llvm::errs() << "error: " << lr.error << "\n";
      return 1;
    }
    if (deobf)
      runClrDeobfuscation(ctx, *lr.module, a, lr.stats);

    if (cmd == "lift") {
      lr.module->print(llvm::outs());
      llvm::outs() << "\n";
    } else {
      llvm::outs() << printPseudoCSharp(*lr.module, a, mRid);
    }
    return 0;
  }

  if (cmd == "eval") {
    std::vector<ClrVal> args;
    for (int i = 4; i < argc; ++i) {
      llvm::StringRef s(argv[i]);
      int64_t iv = 0;
      if (!s.getAsInteger(0, iv))
        args.push_back(ClrVal::makeI32(static_cast<int32_t>(iv)));
      else
        args.push_back(ClrVal::makeString(s.str()));
    }
    ClrInterpreter interp(ctx, a);
    auto er = interp.runMethod(mRid, args);
    if (!er.ok) {
      llvm::errs() << "eval failed: "
                   << (!er.exception.empty() ? er.exception : er.error) << "\n";
      return 1;
    }
    llvm::outs() << er.value.format() << "\n";
    return 0;
  }

  printUsage();
  return 1;
}
