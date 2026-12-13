//===- AssemblySession.h - An open .NET assembly in Studio -------*- C++ -*-===//
//
// Studio session for .NET PE/CLI assemblies and single-file bundles:
// namespaces/types/members tree, pseudo-C# (default), IL, and CLR MLIR views,
// deobfuscation, user strings, resources, P/Invoke imports, cross-references,
// sandboxed evaluation, and SQLite project database.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_ASSEMBLYSESSION_H
#define KRAFTWERK_SERVICE_ASSEMBLYSESSION_H

#include "kraftwerk/Clr/Assembly.h"
#include "kraftwerk/Clr/IlPrinter.h"
#include "kraftwerk/Target/Cil/CilLift.h"
#include "kraftwerk/Target/Cil/ClrInterpreter.h"

#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct sqlite3;

namespace mlir {
class MLIRContext;
}

namespace kraftwerk::service {

struct ClrMethodRow {
  uint32_t rid = 0;
  uint32_t token = 0;
  std::string name;
  std::string signature;
  uint16_t flags = 0;
  bool hasBody = false;
  bool isPInvoke = false;
};

struct ClrFieldRow {
  uint32_t rid = 0;
  uint32_t token = 0;
  std::string name;
  std::string type;
  uint16_t flags = 0;
};

struct ClrTypeRow {
  uint32_t rid = 0;
  uint32_t token = 0;
  std::string ns;
  std::string name;
  std::string fullName;
  std::string baseType;
  uint32_t flags = 0;
  std::vector<ClrFieldRow> fields;
  std::vector<ClrMethodRow> methods;
};

struct ClrViewResult {
  bool ok = false;
  std::string text;
  std::string stats;
  std::string error;
  std::vector<int32_t> lineToOffset;
};

struct ClrXref {
  uint32_t methodRid = 0;
  uint32_t methodToken = 0;
  std::string methodName;
  uint32_t ilOffset = 0;
  std::string kind; // "call", "field", "type", "string", "token"
};

struct ClrPInvokeRow {
  uint32_t methodRid = 0;
  uint32_t methodToken = 0;
  std::string methodName;
  std::string moduleName;
  std::string importName;
};

struct ClrResourceRow {
  uint32_t rid = 0;
  std::string name;
  uint32_t size = 0;
  uint32_t flags = 0;
  bool embedded = true;
};

class AssemblySession {
public:
  static bool looksLikeDotNet(llvm::StringRef path);
  static llvm::Expected<std::unique_ptr<AssemblySession>>
  open(const std::string &path);
  ~AssemblySession();

  const std::string &path() const { return filePath; }
  std::string name() const { return asmObj->assemblyName(); }
  const clr::Assembly &assembly() const { return *asmObj; }

  const std::vector<ClrTypeRow> &types() const { return typeRows; }
  unsigned methodCount() const;

  /// `kind`: "csharp" (default), "il", "clr".
  ClrViewResult view(uint32_t methodRid, const std::string &kind,
                     bool deobfuscate = true);

  std::vector<std::pair<uint32_t, std::string>> strings() const;
  std::vector<ClrResourceRow> resources() const;
  std::vector<ClrPInvokeRow> pinvokes() const;
  std::vector<ClrXref> xrefs(uint32_t targetToken);

  cil::ExecResult emulate(uint32_t methodRid,
                          const std::vector<cil::ClrVal> &args);

  // Project database (PATH.kraftwerk.db)
  void rename(uint32_t token, const std::string &newName);
  void setComment(uint32_t token, const std::string &comment);
  std::map<uint32_t, std::string> userNames() const;
  std::map<uint32_t, std::string> userComments() const;
  std::string extra(const std::string &key) const;
  void setExtra(const std::string &key, const std::string &json);

private:
  AssemblySession() = default;
  void buildTree();
  void buildXrefIndex();
  void openDatabase();

  std::string filePath;
  std::unique_ptr<clr::Assembly> asmObj;
  std::unique_ptr<mlir::MLIRContext> mlirCtx;
  mutable std::mutex mu;
  sqlite3 *db = nullptr;

  std::vector<ClrTypeRow> typeRows;
  std::map<std::string, ClrViewResult> viewCache;
  bool xrefsIndexed = false;
  std::multimap<uint32_t, ClrXref> xrefMap;
  std::map<uint32_t, std::string> namesMap;
  std::map<uint32_t, std::string> commentsMap;
};

} // namespace kraftwerk::service

#endif
