//===- ClrTools.cpp - Agent tools for .NET assemblies ------------*- C++ -*-===//

#include "kraftwerk/Service/ClrTools.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"

using namespace llvm;
using namespace kraftwerk::clr;
using namespace kraftwerk::cil;

namespace kraftwerk::service {

namespace {

json::Object makeSchema(StringRef name, StringRef desc, json::Object props,
                        json::Array required = {}) {
  return json::Object{
      {"name", name},
      {"description", desc},
      {"input_schema",
       json::Object{{"type", "object"},
                    {"properties", std::move(props)},
                    {"required", std::move(required)}}}};
}

} // namespace

json::Array clrToolSchemas() {
  json::Array out;
  out.push_back(makeSchema("clr_info",
                           "Summary of the open .NET assembly (name, metadata version, counts, anomalies).",
                           json::Object{}));
  out.push_back(makeSchema("clr_list_types",
                           "List types and their methods in the .NET assembly.",
                           json::Object{{"filter", json::Object{{"type", "string"}}}}));
  out.push_back(makeSchema("clr_decompile",
                           "Decompile a .NET method (by RID) to pseudo-C#, IL, or CLR MLIR.",
                           json::Object{{"method_rid", json::Object{{"type", "integer"}}},
                                        {"view", json::Object{{"type", "string"}}},
                                        {"deobfuscate", json::Object{{"type", "boolean"}}}},
                           json::Array{"method_rid"}));
  out.push_back(makeSchema("clr_strings",
                           "List user strings (#US heap) in the .NET assembly.",
                           json::Object{{"filter", json::Object{{"type", "string"}}}}));
  out.push_back(makeSchema("clr_pinvokes",
                           "List P/Invoke (DllImport) native imports.",
                           json::Object{}));
  out.push_back(makeSchema("clr_resources",
                           "List manifest resources in the .NET assembly.",
                           json::Object{}));
  out.push_back(makeSchema("clr_xrefs",
                           "Find cross-references to a metadata token (hex or integer).",
                           json::Object{{"token", json::Object{{"type", "integer"}}}},
                           json::Array{"token"}));
  return out;
}

json::Value runClrTool(AssemblySession &s, StringRef name,
                       const json::Object &args) {
  if (name == "clr_info") {
    json::Array findings;
    for (const auto &f : s.assembly().findings())
      findings.push_back(f);
    return json::Object{
        {"name", s.name()},
        {"path", s.path()},
        {"metadata_version", s.assembly().metadataVersion()},
        {"pointer_bits", static_cast<int64_t>(s.assembly().pointerBits())},
        {"types", static_cast<int64_t>(s.types().size())},
        {"methods", static_cast<int64_t>(s.methodCount())},
        {"resources", static_cast<int64_t>(s.resources().size())},
        {"pinvokes", static_cast<int64_t>(s.pinvokes().size())},
        {"findings", std::move(findings)},
    };
  }

  if (name == "clr_list_types") {
    std::string filt = args.getString("filter").value_or("").str();
    json::Array types;
    for (const auto &t : s.types()) {
      if (!filt.empty() && t.fullName.find(filt) == std::string::npos)
        continue;
      json::Array methods;
      for (const auto &m : t.methods) {
        methods.push_back(json::Object{
            {"rid", static_cast<int64_t>(m.rid)},
            {"token", static_cast<int64_t>(m.token)},
            {"name", m.name},
            {"signature", m.signature},
            {"has_body", m.hasBody},
            {"is_pinvoke", m.isPInvoke},
        });
      }
      types.push_back(json::Object{
          {"rid", static_cast<int64_t>(t.rid)},
          {"token", static_cast<int64_t>(t.token)},
          {"namespace", t.ns},
          {"name", t.name},
          {"full_name", t.fullName},
          {"base_type", t.baseType},
          {"methods", std::move(methods)},
      });
    }
    return json::Object{{"types", std::move(types)}};
  }

  if (name == "clr_decompile") {
    uint32_t rid = static_cast<uint32_t>(args.getInteger("method_rid").value_or(0));
    std::string view = args.getString("view").value_or("csharp").str();
    bool deobf = args.getBoolean("deobfuscate").value_or(true);
    auto r = s.view(rid, view, deobf);
    return json::Object{{"ok", r.ok},
                        {"text", r.text},
                        {"stats", r.stats},
                        {"error", r.error}};
  }

  if (name == "clr_strings") {
    std::string filt = args.getString("filter").value_or("").str();
    json::Array arr;
    for (const auto &[tok, text] : s.strings()) {
      if (!filt.empty() && text.find(filt) == std::string::npos)
        continue;
      arr.push_back(json::Object{{"token", static_cast<int64_t>(tok)},
                                 {"value", text}});
      if (arr.size() >= 500)
        break;
    }
    return json::Object{{"strings", std::move(arr)}};
  }

  if (name == "clr_pinvokes") {
    json::Array arr;
    for (const auto &p : s.pinvokes()) {
      arr.push_back(json::Object{
          {"method_rid", static_cast<int64_t>(p.methodRid)},
          {"method_token", static_cast<int64_t>(p.methodToken)},
          {"method", p.methodName},
          {"module", p.moduleName},
          {"import_name", p.importName},
      });
    }
    return json::Object{{"pinvokes", std::move(arr)}};
  }

  if (name == "clr_resources") {
    json::Array arr;
    for (const auto &r : s.resources()) {
      arr.push_back(json::Object{
          {"rid", static_cast<int64_t>(r.rid)},
          {"name", r.name},
          {"size", static_cast<int64_t>(r.size)},
          {"embedded", r.embedded},
      });
    }
    return json::Object{{"resources", std::move(arr)}};
  }

  if (name == "clr_xrefs") {
    uint32_t tok = static_cast<uint32_t>(args.getInteger("token").value_or(0));
    json::Array arr;
    for (const auto &x : s.xrefs(tok)) {
      arr.push_back(json::Object{
          {"method_rid", static_cast<int64_t>(x.methodRid)},
          {"method_token", static_cast<int64_t>(x.methodToken)},
          {"method", x.methodName},
          {"il_offset", static_cast<int64_t>(x.ilOffset)},
          {"kind", x.kind},
      });
    }
    return json::Object{{"xrefs", std::move(arr)}};
  }

  return json::Object{{"error", "unknown clr tool: " + name.str()}};
}

} // namespace kraftwerk::service
