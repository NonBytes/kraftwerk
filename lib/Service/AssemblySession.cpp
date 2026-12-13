//===- AssemblySession.cpp - An open .NET assembly in Studio -----*- C++ -*-===//

#include "kraftwerk/Service/AssemblySession.h"
#include "kraftwerk/Clr/CilInstruction.h"
#include "kraftwerk/Conversion/ClrToC/PseudoCSharp.h"
#include "kraftwerk/Target/Cil/ClrDeobf.h"

#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"

#include <sqlite3.h>

using namespace kraftwerk::clr;
using namespace kraftwerk::cil;

namespace kraftwerk::service {

bool AssemblySession::looksLikeDotNet(llvm::StringRef path) {
  return Assembly::looksLikeDotNet(path);
}

llvm::Expected<std::unique_ptr<AssemblySession>>
AssemblySession::open(const std::string &path) {
  auto asmOrErr = Assembly::open(path);
  if (!asmOrErr)
    return asmOrErr.takeError();
  std::unique_ptr<AssemblySession> s(new AssemblySession());
  s->filePath = path;
  s->asmObj = std::move(*asmOrErr);
  s->mlirCtx = std::make_unique<mlir::MLIRContext>();
  registerCilDialects(*s->mlirCtx);
  s->buildTree();
  s->openDatabase();
  return std::move(s);
}

AssemblySession::~AssemblySession() {
  if (db)
    sqlite3_close(db);
}

unsigned AssemblySession::methodCount() const {
  return asmObj->methods().size() > 0
             ? static_cast<unsigned>(asmObj->methods().size() - 1)
             : 0;
}

void AssemblySession::buildTree() {
  typeRows.clear();
  for (uint32_t t = 1; t < asmObj->typeDefs().size(); ++t) {
    const auto &td = asmObj->typeDefs()[t];
    ClrTypeRow tr;
    tr.rid = t;
    tr.token = makeToken(TableId::TypeDef, t);
    tr.ns = td.ns;
    tr.name = td.name;
    tr.fullName = asmObj->typeDefFullName(t);
    tr.baseType = td.extends ? asmObj->formatTokenCSharp(td.extends) : "";
    tr.flags = td.flags;

    for (uint32_t f = td.fieldList;
         f < td.fieldEnd && f < asmObj->fields().size(); ++f) {
      const auto &fr = asmObj->fields()[f];
      ClrFieldRow row;
      row.rid = f;
      row.token = makeToken(TableId::Field, f);
      row.name = fr.name;
      row.flags = fr.flags;
      FieldSig fsig;
      if (asmObj->decodeFieldDefSig(f, fsig) && fsig.type)
        row.type = fsig.type->formatCSharp(asmObj.get());
      tr.fields.push_back(std::move(row));
    }

    for (uint32_t m = td.methodList;
         m < td.methodEnd && m < asmObj->methods().size(); ++m) {
      const auto &mr = asmObj->methods()[m];
      ClrMethodRow row;
      row.rid = m;
      row.token = makeToken(TableId::MethodDef, m);
      row.name = mr.name;
      row.flags = mr.flags;
      row.hasBody = mr.rva != 0 && (mr.implFlags & 0x0003u) == 0;
      row.isPInvoke = asmObj->pinvokeForMethod(m) != nullptr;
      MethodSig msig;
      if (asmObj->decodeMethodDefSig(m, msig))
        row.signature = msig.formatCSharp(asmObj.get());
      tr.methods.push_back(std::move(row));
    }

    typeRows.push_back(std::move(tr));
  }
}

void AssemblySession::buildXrefIndex() {
  if (xrefsIndexed)
    return;
  xrefsIndexed = true;
  for (uint32_t m = 1; m < asmObj->methods().size(); ++m) {
    auto bodyOpt = asmObj->readMethodBody(m);
    if (!bodyOpt)
      continue;
    uint32_t mTok = makeToken(TableId::MethodDef, m);
    std::string mName = asmObj->formatTokenCSharp(mTok);
    auto insns = decodeCil(bodyOpt->code);
    for (const auto &in : insns) {
      if (in.token == 0)
        continue;
      std::string kind = "token";
      if (in.operandKind == CilOperandKind::StringToken)
        kind = "string";
      else if (in.opcode == CilOpcode::Call || in.opcode == CilOpcode::Callvirt ||
               in.opcode == CilOpcode::Newobj || in.opcode == CilOpcode::Ldftn ||
               in.opcode == CilOpcode::Ldvirtftn)
        kind = "call";
      else if (in.opcode == CilOpcode::Ldfld || in.opcode == CilOpcode::Stfld ||
               in.opcode == CilOpcode::Ldflda || in.opcode == CilOpcode::Ldsfld ||
               in.opcode == CilOpcode::Stsfld || in.opcode == CilOpcode::Ldsflda)
        kind = "field";
      else if (in.opcode == CilOpcode::Castclass || in.opcode == CilOpcode::Isinst ||
               in.opcode == CilOpcode::Box || in.opcode == CilOpcode::Unbox ||
               in.opcode == CilOpcode::Unbox_Any || in.opcode == CilOpcode::Newarr)
        kind = "type";
      xrefMap.emplace(in.token, ClrXref{m, mTok, mName, in.offset, kind});
    }
  }
}

ClrViewResult AssemblySession::view(uint32_t methodRid, const std::string &kind,
                                    bool deobfuscate) {
  std::lock_guard<std::mutex> lock(mu);
  std::string key = std::to_string(methodRid) + ":" + kind + ":" +
                    (deobfuscate ? "1" : "0");
  if (auto it = viewCache.find(key); it != viewCache.end())
    return it->second;

  ClrViewResult res;
  if (methodRid == 0 || methodRid >= asmObj->methods().size()) {
    res.error = "invalid method RID";
    return res;
  }

  if (kind == "il") {
    auto listing = formatMethodIL(*asmObj, methodRid);
    res.ok = true;
    res.text = std::move(listing.text);
    res.lineToOffset = std::move(listing.lineToOffset);
    viewCache[key] = res;
    return res;
  }

  LiftOptions lo;
  lo.deobfuscate = deobfuscate;
  lo.simplify = true;
  auto lr = liftMethod(*mlirCtx, *asmObj, methodRid, lo);
  if (!lr) {
    res.error = lr.error;
    return res;
  }
  if (deobfuscate)
    runClrDeobfuscation(*mlirCtx, *lr.module, *asmObj, lr.stats);

  if (lr.stats.decryptedStrings || lr.stats.inlinedProxies ||
      lr.stats.foldedConstants || lr.stats.unflattenedSwitches) {
    std::string st;
    if (lr.stats.decryptedStrings)
      st += std::to_string(lr.stats.decryptedStrings) + " decrypted string(s) ";
    if (lr.stats.inlinedProxies)
      st += std::to_string(lr.stats.inlinedProxies) + " proxy(s) inlined ";
    if (lr.stats.foldedConstants)
      st += std::to_string(lr.stats.foldedConstants) + " constant(s) folded ";
    res.stats = std::move(st);
  }

  if (kind == "clr") {
    llvm::raw_string_ostream os(res.text);
    lr.module->print(os);
    res.ok = true;
  } else {
    res.text = printPseudoCSharp(*lr.module, *asmObj, methodRid);
    res.ok = true;
  }

  viewCache[key] = res;
  return res;
}

std::vector<std::pair<uint32_t, std::string>> AssemblySession::strings() const {
  return asmObj->allUserStrings();
}

std::vector<ClrResourceRow> AssemblySession::resources() const {
  std::vector<ClrResourceRow> out;
  for (uint32_t r = 1; r < asmObj->manifestResources().size(); ++r) {
    const auto &mr = asmObj->manifestResources()[r];
    ClrResourceRow row;
    row.rid = r;
    row.name = mr.name;
    row.flags = mr.flags;
    row.embedded = (mr.implementationTok == 0);
    if (row.embedded)
      row.size = static_cast<uint32_t>(asmObj->readResourceData(r).size());
    out.push_back(std::move(row));
  }
  return out;
}

std::vector<ClrPInvokeRow> AssemblySession::pinvokes() const {
  std::vector<ClrPInvokeRow> out;
  for (size_t i = 1; i < asmObj->implMaps().size(); ++i) {
    const auto &im = asmObj->implMaps()[i];
    if (tokenTable(im.memberForwardedTok) != TableId::MethodDef)
      continue;
    uint32_t mRid = tokenRid(im.memberForwardedTok);
    ClrPInvokeRow row;
    row.methodRid = mRid;
    row.methodToken = im.memberForwardedTok;
    row.methodName = asmObj->formatTokenCSharp(im.memberForwardedTok);
    row.importName = im.importName;
    if (im.importScopeRid > 0 && im.importScopeRid < asmObj->moduleRefs().size())
      row.moduleName = asmObj->moduleRefs()[im.importScopeRid].name;
    out.push_back(std::move(row));
  }
  return out;
}

std::vector<ClrXref> AssemblySession::xrefs(uint32_t targetToken) {
  std::lock_guard<std::mutex> lock(mu);
  buildXrefIndex();
  std::vector<ClrXref> out;
  auto range = xrefMap.equal_range(targetToken);
  for (auto it = range.first; it != range.second; ++it)
    out.push_back(it->second);
  return out;
}

ExecResult AssemblySession::emulate(uint32_t methodRid,
                                    const std::vector<ClrVal> &args) {
  std::lock_guard<std::mutex> lock(mu);
  ClrInterpreter interp(*mlirCtx, *asmObj);
  return interp.runMethod(methodRid, args);
}

//===--- Project database -------------------------------------------------===//

void AssemblySession::openDatabase() {
  std::string dbPath = filePath + ".kraftwerk.db";
  if (sqlite3_open(dbPath.c_str(), &db) != SQLITE_OK) {
    if (db) sqlite3_close(db);
    db = nullptr;
    return;
  }
  const char *ddl =
      "CREATE TABLE IF NOT EXISTS clr_names (token INTEGER PRIMARY KEY, name TEXT);"
      "CREATE TABLE IF NOT EXISTS clr_comments (token INTEGER PRIMARY KEY, text TEXT);"
      "CREATE TABLE IF NOT EXISTS clr_extra (key TEXT PRIMARY KEY, val TEXT);";
  sqlite3_exec(db, ddl, nullptr, nullptr, nullptr);

  sqlite3_stmt *st = nullptr;
  if (sqlite3_prepare_v2(db, "SELECT token, name FROM clr_names", -1, &st, nullptr) == SQLITE_OK) {
    while (sqlite3_step(st) == SQLITE_ROW) {
      uint32_t tok = static_cast<uint32_t>(sqlite3_column_int64(st, 0));
      const char *txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
      if (txt) namesMap[tok] = txt;
    }
    sqlite3_finalize(st);
  }
  if (sqlite3_prepare_v2(db, "SELECT token, text FROM clr_comments", -1, &st, nullptr) == SQLITE_OK) {
    while (sqlite3_step(st) == SQLITE_ROW) {
      uint32_t tok = static_cast<uint32_t>(sqlite3_column_int64(st, 0));
      const char *txt = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
      if (txt) commentsMap[tok] = txt;
    }
    sqlite3_finalize(st);
  }
}

void AssemblySession::rename(uint32_t token, const std::string &newName) {
  std::lock_guard<std::mutex> lock(mu);
  if (newName.empty()) namesMap.erase(token);
  else namesMap[token] = newName;
  viewCache.clear();
  if (!db) return;
  sqlite3_stmt *st = nullptr;
  if (sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO clr_names(token,name) VALUES(?,?)",
                         -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_int64(st, 1, token);
    sqlite3_bind_text(st, 2, newName.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(st);
    sqlite3_finalize(st);
  }
}

void AssemblySession::setComment(uint32_t token, const std::string &comment) {
  std::lock_guard<std::mutex> lock(mu);
  if (comment.empty()) commentsMap.erase(token);
  else commentsMap[token] = comment;
  if (!db) return;
  sqlite3_stmt *st = nullptr;
  if (sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO clr_comments(token,text) VALUES(?,?)",
                         -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_int64(st, 1, token);
    sqlite3_bind_text(st, 2, comment.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(st);
    sqlite3_finalize(st);
  }
}

std::map<uint32_t, std::string> AssemblySession::userNames() const {
  std::lock_guard<std::mutex> lock(mu);
  return namesMap;
}

std::map<uint32_t, std::string> AssemblySession::userComments() const {
  std::lock_guard<std::mutex> lock(mu);
  return commentsMap;
}

std::string AssemblySession::extra(const std::string &key) const {
  std::lock_guard<std::mutex> lock(mu);
  if (!db) return "";
  sqlite3_stmt *st = nullptr;
  std::string val;
  if (sqlite3_prepare_v2(db, "SELECT val FROM clr_extra WHERE key=?", -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(st) == SQLITE_ROW) {
      const char *t = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
      if (t) val = t;
    }
    sqlite3_finalize(st);
  }
  return val;
}

void AssemblySession::setExtra(const std::string &key, const std::string &json) {
  std::lock_guard<std::mutex> lock(mu);
  if (!db) return;
  sqlite3_stmt *st = nullptr;
  if (sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO clr_extra(key,val) VALUES(?,?)",
                         -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(st, 2, json.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(st);
    sqlite3_finalize(st);
  }
}

} // namespace kraftwerk::service
