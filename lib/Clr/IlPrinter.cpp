//===- IlPrinter.cpp - ildasm-style IL disassembler --------------*- C++ -*-===//

#include "kraftwerk/Clr/IlPrinter.h"
#include "kraftwerk/Support/Copyright.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

namespace kraftwerk::clr {

std::string escapeCSharpString(llvm::StringRef s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
    case '\\': out += "\\\\"; break;
    case '"': out += "\\\""; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    case '\0': out += "\\0"; break;
    default:
      if (c < 0x20 || c == 0x7F) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\x%02x", c);
        out += buf;
      } else {
        out.push_back(static_cast<char>(c));
      }
      break;
    }
  }
  out.push_back('"');
  return out;
}

IlListing formatMethodIL(const Assembly &asmRef, uint32_t methodRid) {
  IlListing res;
  if (methodRid == 0 || methodRid >= asmRef.methods().size())
    return res;

  std::string buf;
  llvm::raw_string_ostream os(buf);
  auto emitLine = [&](llvm::StringRef line, int32_t ilOff = -1) {
    os << line << "\n";
    res.lineToOffset.push_back(ilOff);
  };

  const auto &m = asmRef.methods()[methodRid];
  MethodSig sig;
  bool hasSig = asmRef.decodeMethodDefSig(methodRid, sig);
  std::string owner = m.ownerTypeRid ? asmRef.typeDefFullName(m.ownerTypeRid) : "";

  emitLine("// " + std::string(kraftwerk::kCopyright));
  emitLine("// Method token: 0x" +
           llvm::utohexstr(makeToken(TableId::MethodDef, methodRid), true));

  {
    std::string hdr = ".method ";
    if ((m.flags & 0x0007u) == 0x0006u) hdr += "public ";
    else if ((m.flags & 0x0007u) == 0x0001u) hdr += "private ";
    else if ((m.flags & 0x0007u) == 0x0004u) hdr += "family ";
    else if ((m.flags & 0x0007u) == 0x0003u) hdr += "assembly ";
    if (m.flags & 0x0010u) hdr += "static ";
    if (m.flags & 0x0040u) hdr += "virtual ";
    if (m.flags & 0x0400u) hdr += "abstract ";
    if (hasSig) {
      if (sig.hasThis) hdr += "instance ";
      hdr += sig.returnType ? sig.returnType->formatIL(&asmRef) : "void";
      hdr += " ";
    }
    if (!owner.empty()) hdr += owner + "::";
    hdr += m.name + "(";
    if (hasSig) {
      // Map param sequence -> name
      std::map<uint16_t, std::string> pNames;
      for (uint32_t p = m.paramList; p < m.paramEnd && p < asmRef.params().size(); ++p)
        pNames[asmRef.params()[p].sequence] = asmRef.params()[p].name;
      for (size_t i = 0; i < sig.params.size(); ++i) {
        if (i) hdr += ", ";
        hdr += sig.params[i] ? sig.params[i]->formatIL(&asmRef) : "?";
        auto it = pNames.find(static_cast<uint16_t>(i + 1));
        if (it != pNames.end() && !it->second.empty())
          hdr += " " + it->second;
      }
    }
    hdr += ")";
    emitLine(hdr);
  }

  if (const auto *pi = asmRef.pinvokeForMethod(methodRid)) {
    std::string mod = (pi->importScopeRid > 0 &&
                       pi->importScopeRid < asmRef.moduleRefs().size())
                          ? asmRef.moduleRefs()[pi->importScopeRid].name
                          : "?";
    emitLine("  // P/Invoke: [DllImport(\"" + mod + "\", EntryPoint = \"" +
             pi->importName + "\")]");
    res.text = os.str();
    return res;
  }

  auto bodyOpt = asmRef.readMethodBody(methodRid);
  if (!bodyOpt) {
    emitLine("{ // no IL body (abstract / runtime / native)");
    emitLine("}");
    res.text = os.str();
    return res;
  }

  const auto &body = *bodyOpt;
  emitLine("{");
  emitLine("  .maxstack " + std::to_string(body.maxStack));
  emitLine("  // Code size: " + std::to_string(body.code.size()) + " (0x" +
           llvm::utohexstr(body.code.size(), true) + ")");

  const MethodDebugInfo *dbg = asmRef.debugInfoForMethod(methodRid);
  std::map<uint16_t, std::string> dbgLocalNames;
  if (dbg) {
    for (const auto &ln : dbg->locals)
      if (!ln.name.empty())
        dbgLocalNames[ln.index] = ln.name;
  }

  if (body.localVarSigTok != 0) {
    LocalVarSig lsig;
    if (asmRef.decodeLocals(body.localVarSigTok, lsig) && !lsig.locals.empty()) {
      emitLine(body.initLocals ? "  .locals init (" : "  .locals (");
      for (size_t i = 0; i < lsig.locals.size(); ++i) {
        std::string line = "    [" + std::to_string(i) + "] ";
        line += lsig.locals[i] ? lsig.locals[i]->formatIL(&asmRef) : "?";
        auto it = dbgLocalNames.find(static_cast<uint16_t>(i));
        if (it != dbgLocalNames.end())
          line += " " + it->second;
        else
          line += " V_" + std::to_string(i);
        if (i + 1 < lsig.locals.size())
          line += ",";
        emitLine(line);
      }
      emitLine("  )");
    }
  }

  auto insns = decodeCil(body.code);
  for (const auto &in : insns) {
    const auto &info = getOpcodeInfo(in.opcode);
    std::string line;
    llvm::raw_string_ostream ls(line);
    ls << "  IL_" << llvm::format_hex_no_prefix(in.offset, 4) << ":  "
       << llvm::left_justify(info.mnemonic, 12);

    switch (in.operandKind) {
    case CilOperandKind::None:
      break;
    case CilOperandKind::ShortI:
    case CilOperandKind::I32:
    case CilOperandKind::I64:
      ls << " " << in.immInt;
      break;
    case CilOperandKind::R4:
    case CilOperandKind::R8:
      ls << " " << llvm::format("%g", in.immFloat);
      break;
    case CilOperandKind::ShortVar:
    case CilOperandKind::Var: {
      ls << " " << in.immInt;
      bool isLoc = (in.opcode == CilOpcode::Ldloc_S ||
                    in.opcode == CilOpcode::Ldloca_S ||
                    in.opcode == CilOpcode::Stloc_S ||
                    in.opcode == CilOpcode::Ldloc ||
                    in.opcode == CilOpcode::Ldloca ||
                    in.opcode == CilOpcode::Stloc);
      if (isLoc) {
        auto it = dbgLocalNames.find(static_cast<uint16_t>(in.immInt));
        if (it != dbgLocalNames.end())
          ls << " // " << it->second;
      }
      break;
    }
    case CilOperandKind::ShortBr:
    case CilOperandKind::Br:
      ls << " IL_" << llvm::format_hex_no_prefix(static_cast<uint32_t>(in.immInt), 4);
      break;
    case CilOperandKind::StringToken:
      ls << " " << escapeCSharpString(asmRef.getUserString(tokenRid(in.token)));
      break;
    case CilOperandKind::Token:
    case CilOperandKind::SigToken:
      ls << " " << asmRef.formatTokenIL(in.token);
      break;
    case CilOperandKind::Switch:
      ls << " (";
      for (size_t i = 0; i < in.switchTargets.size(); ++i) {
        if (i) ls << ", ";
        ls << "IL_" << llvm::format_hex_no_prefix(in.switchTargets[i], 4);
      }
      ls << ")";
      break;
    }
    emitLine(ls.str(), static_cast<int32_t>(in.offset));
  }

  if (!body.ehClauses.empty()) {
    emitLine("");
    for (const auto &ec : body.ehClauses) {
      std::string line;
      llvm::raw_string_ostream ls(line);
      ls << "  .try IL_" << llvm::format_hex_no_prefix(ec.tryOffset, 4)
         << " to IL_" << llvm::format_hex_no_prefix(ec.tryOffset + ec.tryLength, 4)
         << " ";
      switch (ec.kind) {
      case ExceptionClauseKind::Catch:
        ls << "catch " << asmRef.formatTokenIL(ec.classToken);
        break;
      case ExceptionClauseKind::Filter:
        ls << "filter IL_" << llvm::format_hex_no_prefix(ec.filterOffset, 4);
        break;
      case ExceptionClauseKind::Finally:
        ls << "finally";
        break;
      case ExceptionClauseKind::Fault:
        ls << "fault";
        break;
      }
      ls << " handler IL_" << llvm::format_hex_no_prefix(ec.handlerOffset, 4)
         << " to IL_"
         << llvm::format_hex_no_prefix(ec.handlerOffset + ec.handlerLength, 4);
      emitLine(ls.str());
    }
  }

  emitLine("}");
  res.text = os.str();
  return res;
}

} // namespace kraftwerk::clr
