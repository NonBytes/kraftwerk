//===- kraftwerk-tblgen.cpp - Kraftwerk TableGen backends --------------------------===//
//
// -gen-dex-opcodes: turns the `Dex_Insn` records of include/kraftwerk/Dialect/
// Dex/DexOps.td into an X-macro list, one line per opcode in opcode order:
//   KRAFTWERK_DEX_OPCODE(OPC, "dex-name", "op_name", FORMAT, INDEX, FLAGS)
// FORMAT is `F12x` etc., INDEX `None`, `String`, ..., FLAGS an or of
// `Throw`, `Return`, `Goto`, `If`, `Switch`, `Invoke`, `Payload` (or 0).
//
// -gen-x86-semantics: turns `Sem` records (include/kraftwerk/Target/X86/
// SemanticsBase.td) into C++ that drives kraftwerk::x86::SemBuilder.
//
// -gen-a64-semantics: the same for `Sem` records of include/kraftwerk/Target/
// AArch64/SemanticsBase.td, keyed on LLVM MC opcode names; a record's `Pred`
// (C++ over `sb`) selects among several semantics of one opcode.
//
// -gen-rv-semantics: the same scheme for include/kraftwerk/Target/RISCV/
// SemanticsBase.td (kraftwerk::rv::SemBuilder).
//
// Body grammar (each element of Sem.Body is one statement):
//   (bind $x, EXPR)            bind EXPR to x
//   (set TARGET, EXPR)         TARGET is (op N) | (gpr R) | (reg R, W)
//                              | (acc R) | (flag F)
//   (setif TARGET, COND, EXPR) write TARGET only if COND (setter + "If")
//   (STMT args...)             any SemOp with IsStmt = 1
// EXPR is a SemOp dag, $x, an int literal, a string literal (passed as a C
// string), or a Reg/FlagK/FOp/CC def. In
// SemOps with LiteralsAsLike = 1, an int literal becomes a constant of the
// type of the first non-literal argument.
//
// Lane maps bind lane variables and become a C++ lambda:
//   (lanes LW, $x, A, EXPR)             EXPR over each LW-bit lane x of A
//   (lanes LW, $x, $y, A, B, EXPR)      ... and lane y of B
//   (lanes LW, $x, $y, $z, A, B, C, EXPR)  ... and lane z of C
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Main.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/TableGenBackend.h"

#include <map>

using namespace llvm;

namespace {

enum class Action { GenX86Semantics, GenA64Semantics, GenRVSemantics,
                    GenDexOpcodes };

cl::opt<Action> action(
    cl::desc("Action to perform:"),
    cl::values(clEnumValN(Action::GenX86Semantics, "gen-x86-semantics",
                          "Generate x86 semantic functions"),
               clEnumValN(Action::GenA64Semantics, "gen-a64-semantics",
                          "Generate AArch64 semantic functions"),
               clEnumValN(Action::GenRVSemantics, "gen-rv-semantics",
                          "Generate RISC-V semantic functions"),
               clEnumValN(Action::GenDexOpcodes, "gen-dex-opcodes",
                          "Generate the Dalvik opcode table")));

class SemEmitter {
public:
  SemEmitter(raw_ostream &os) : os(os) {}

  /// Emits the body of one Sem record as a C++ function.
  void emitFunction(const Record *sem, StringRef fnName) {
    temps = 0;
    vars.clear();
    body.clear();
    const ListInit *stmts = sem->getValueAsListInit("Body");
    for (const Init *s : stmts->getElements()) {
      const auto *dag = dyn_cast<DagInit>(s);
      if (!dag)
        PrintFatalError(sem->getLoc(), "Body elements must be dags");
      emitStmt(sem, dag);
    }
    os << "static void " << fnName << "(SemBuilder &sb) {\n" << body
       << "}\n\n";
  }

private:
  raw_ostream &os;
  std::string body;
  unsigned temps = 0;
  std::map<std::string, std::string> vars;

  const Record *opOf(const Record *sem, const DagInit *dag) {
    const auto *def = dyn_cast<DefInit>(dag->getOperator());
    if (!def || !def->getDef()->isSubClassOf("SemOp"))
      PrintFatalError(sem->getLoc(), "dag operator is not a SemOp: " +
                                         dag->getAsString());
    return def->getDef();
  }

  void line(const Twine &t) { body += "  " + t.str() + "\n"; }

  std::string fresh() { return "t" + std::to_string(temps++); }

  void emitStmt(const Record *sem, const DagInit *dag) {
    const Record *op = opOf(sem, dag);
    StringRef name = op->getName();
    if (name == "bind") {
      if (dag->getNumArgs() != 2 || dag->getArgNameStr(0).empty())
        PrintFatalError(sem->getLoc(), "bind expects ($name, expr)");
      std::string v = arg(sem, dag, 1, "", false);
      std::string var = "v_" + dag->getArgNameStr(0).str();
      line("Value " + var + " = " + v + ";");
      vars[dag->getArgNameStr(0).str()] = var;
      return;
    }
    if (name == "set" || name == "setif") {
      bool cond = name == "setif";
      const auto *target = dyn_cast<DagInit>(dag->getArg(0));
      if (dag->getNumArgs() != (cond ? 3u : 2u) || !target)
        PrintFatalError(sem->getLoc(), name + " expects (target, " +
                                           (cond ? "cond, " : "") + "expr)");
      const Record *top = opOf(sem, target);
      StringRef setter = top->getValueAsString("Setter");
      if (setter.empty())
        PrintFatalError(sem->getLoc(),
                        "not assignable: " + target->getAsString());
      std::string c = cond ? arg(sem, dag, 1, "", false) + ", " : "";
      std::string value = arg(sem, dag, cond ? 2 : 1, "", false);
      std::string args;
      for (unsigned i = 0; i < target->getNumArgs(); ++i)
        args += arg(sem, target, i, "", false) + ", ";
      line("sb." + setter.str() + (cond ? "If" : "") + "(" + args + c +
           value + ");");
      return;
    }
    if (!op->getValueAsBit("IsStmt"))
      PrintFatalError(sem->getLoc(),
                      "expression used as statement: " + dag->getAsString());
    line(call(sem, op, dag) + ";");
  }

  /// Builds `sb.fn(args)` for a SemOp dag, materializing nested expressions
  /// into temporaries.
  std::string call(const Record *sem, const Record *op, const DagInit *dag) {
    bool likeLits = op->getValueAsBit("LiteralsAsLike");
    SmallVector<std::string> args;
    std::string like;
    if (likeLits) {
      for (unsigned i = 0; i < dag->getNumArgs(); ++i)
        if (!isa<IntInit>(dag->getArg(i))) {
          std::string a = arg(sem, dag, i, "", true);
          if (like.empty())
            like = a;
          args.push_back(a);
        } else {
          args.push_back("");
        }
      if (like.empty())
        PrintFatalError(sem->getLoc(),
                        "cannot type literals in " + dag->getAsString());
    }
    for (unsigned i = 0; i < dag->getNumArgs(); ++i) {
      if (likeLits && !args[i].empty())
        continue;
      std::string a = arg(sem, dag, i, like, false);
      if (likeLits)
        args[i] = a;
      else
        args.push_back(a);
    }
    return "sb." + op->getValueAsString("Fn").str() + "(" +
           join(args, ", ") + ")";
  }

  /// (lanes LW, $x[, $y[, $z]], A[, B[, C]], EXPR) as
  /// sb.lanes(LW, A[, B[, C]], lambda).
  std::string lanes(const Record *sem, const DagInit *dag) {
    unsigned n = dag->getNumArgs();
    if (n != 4 && n != 6 && n != 8)
      PrintFatalError(sem->getLoc(), "lanes expects (LW, $x, A, EXPR), "
                                     "(LW, $x, $y, A, B, EXPR) or "
                                     "(LW, $x, $y, $z, A, B, C, EXPR): " +
                                         dag->getAsString());
    unsigned arity = (n - 2) / 2;
    std::string lw = arg(sem, dag, 0, "", false);
    SmallVector<std::string> inputs;
    for (unsigned i = 0; i < arity; ++i)
      inputs.push_back(arg(sem, dag, 1 + arity + i, "", false));
    // Lambda body: its own statements, with the lane variables in scope.
    std::string savedBody = std::move(body);
    auto savedVars = vars;
    body.clear();
    SmallVector<std::string> params;
    for (unsigned i = 0; i < arity; ++i) {
      std::string name = dag->getArgNameStr(1 + i).str();
      if (name.empty() || !isa<UnsetInit>(dag->getArg(1 + i)))
        PrintFatalError(sem->getLoc(),
                        "lanes variables must be $names: " +
                            dag->getAsString());
      std::string var = "l" + std::to_string(temps++) + "_" + name;
      vars[name] = var;
      params.push_back("Value " + var);
    }
    std::string result = arg(sem, dag, n - 1, "", false);
    std::string inner = std::move(body);
    body = std::move(savedBody);
    vars = std::move(savedVars);
    std::string t = fresh();
    line("Value " + t + " = sb.lanes(" + lw + ", " + join(inputs, ", ") +
         ", [&](" + join(params, ", ") + ") -> Value {\n" + inner +
         "    return " + result + ";\n  });");
    return t;
  }

  /// C++ for argument `i` of `dag`; `$x` refers to a let-bound variable.
  std::string arg(const Record *sem, const DagInit *dag, unsigned i,
                  StringRef like, bool bind) {
    if (isa<UnsetInit>(dag->getArg(i))) {
      std::string name = dag->getArgNameStr(i).str();
      auto it = vars.find(name);
      if (name.empty() || it == vars.end())
        PrintFatalError(sem->getLoc(), "unknown variable $" + name + " in " +
                                           dag->getAsString());
      return it->second;
    }
    return expr(sem, dag->getArg(i), like, bind);
  }

  /// C++ for one argument. Values from nested dags are bound to a temporary
  /// when `bind` is set (so they can be reused as a literal's type).
  std::string expr(const Record *sem, const Init *init, StringRef like,
                   bool bind) {
    if (const auto *i = dyn_cast<IntInit>(init)) {
      std::string lit = std::to_string(i->getValue());
      if (!like.empty())
        return "sb.cst(" + lit + ", " + like.str() + ")";
      return lit;
    }
    if (const auto *str = dyn_cast<StringInit>(init))
      return "\"" + str->getValue().str() + "\"";
    if (isa<UnsetInit>(init))
      PrintFatalError(sem->getLoc(), "unset value");
    if (const auto *d = dyn_cast<DefInit>(init)) {
      const Record *r = d->getDef();
      if (r->isSubClassOf("Reg"))
        return "Reg::" + r->getValueAsString("Name").str();
      if (r->isSubClassOf("FlagK"))
        return "FlagKind::" + r->getValueAsString("Name").str();
      if (r->isSubClassOf("FOp"))
        return "FlagOp::" + r->getValueAsString("Name").str();
      if (r->isSubClassOf("CC"))
        return "CondCode::" + r->getValueAsString("Name").str();
      PrintFatalError(sem->getLoc(), "unexpected def " + r->getName());
    }
    if (const auto *dag = dyn_cast<DagInit>(init)) {
      const Record *op = opOf(sem, dag);
      if (op->getName() == "lanes")
        return lanes(sem, dag);
      if (op->getValueAsBit("IsStmt"))
        PrintFatalError(sem->getLoc(),
                        "statement used as value: " + dag->getAsString());
      std::string c = call(sem, op, dag);
      std::string t = fresh();
      line("Value " + t + " = " + c + ";");
      return t;
    }
    PrintFatalError(sem->getLoc(), "unsupported argument " +
                                       init->getAsString());
  }
};

std::string sanitize(StringRef name) {
  std::string s;
  for (char c : name)
    s += isAlnum(c) ? c : '_';
  return s;
}

bool emitX86Semantics(raw_ostream &os, const RecordKeeper &records) {
  emitSourceFileHeader("x86 instruction semantics", os, records);
  SemEmitter emitter(os);

  // mnemonic -> (function, operand pattern, width) in definition order.
  struct Cand {
    std::string fn, pattern;
    int64_t width;
  };
  std::map<std::string, std::vector<Cand>> byMnemonic;
  std::vector<std::string> order;

  os << "namespace {\n\n";
  unsigned n = 0;
  for (const Record *sem : records.getAllDerivedDefinitions("Sem")) {
    std::string fn = "sem" + std::to_string(n++) + "_" +
                     sanitize(sem->getName()).substr(0, 40);
    emitter.emitFunction(sem, fn);
    for (StringRef m : sem->getValueAsListOfStrings("Mnemonics")) {
      std::string key = m.upper();
      if (!byMnemonic.count(key))
        order.push_back(key);
      byMnemonic[key].push_back({fn, sem->getValueAsString("Operands").str(),
                                 sem->getValueAsInt("Width")});
    }
  }
  os << "} // namespace\n\n";

  os << "bool kraftwerk::x86::liftSemantics(SemBuilder &sb, ZydisMnemonic m) {\n"
     << "  switch (m) {\n";
  for (const std::string &m : order) {
    os << "  case ZYDIS_MNEMONIC_" << m << ":\n";
    for (const Cand &c : byMnemonic[m]) {
      SmallVector<std::string> conds;
      if (!c.pattern.empty())
        conds.push_back("sb.matches(\"" + c.pattern + "\")");
      if (c.width)
        conds.push_back("sb.width() == " + std::to_string(c.width));
      std::string cond = conds.empty() ? "true" : join(conds, " && ");
      os << "    if (" << cond << ") { " << c.fn << "(sb); return true; }\n";
    }
    os << "    return false;\n";
  }
  os << "  default:\n    return false;\n  }\n}\n\n";

  os << "const char *const kraftwerk::x86::kSupportedMnemonics[] = {\n";
  for (const std::string &m : order)
    os << "  \"" << StringRef(m).lower() << "\",\n";
  os << "  nullptr};\n";
  return false;
}

/// Semantics keyed on MC opcode names (AArch64, RISC-V): one dispatch
/// function per opcode, an name -> function table, and the supported list
/// in namespace `ns`.
bool emitMCSemantics(raw_ostream &os, const RecordKeeper &records,
                     StringRef title, StringRef ns) {
  emitSourceFileHeader(title, os, records);
  SemEmitter emitter(os);
  struct Cand {
    std::string fn, pred;
  };
  std::map<std::string, std::vector<Cand>> byOpcode;
  std::vector<std::string> order;
  os << "namespace {\n\n";
  unsigned n = 0;
  for (const Record *sem : records.getAllDerivedDefinitions("Sem")) {
    std::string fn = "sem" + std::to_string(n++) + "_" +
                     sanitize(sem->getName()).substr(0, 40);
    emitter.emitFunction(sem, fn);
    for (StringRef m : sem->getValueAsListOfStrings("Mnemonics")) {
      if (!byOpcode.count(m.str()))
        order.push_back(m.str());
      byOpcode[m.str()].push_back({fn, sem->getValueAsString("Pred").str()});
    }
  }
  for (const std::string &m : order) {
    os << "bool dispatch_" << m << "(SemBuilder &sb) {\n";
    for (const Cand &c : byOpcode[m])
      os << "  if (" << (c.pred.empty() ? "true" : c.pred) << ") { " << c.fn
         << "(sb); return true; }\n";
    os << "  return false;\n}\n";
  }
  os << "\nstruct Entry {\n  const char *name;\n  bool (*fn)(SemBuilder &);\n};\n"
     << "const Entry kEntries[] = {\n";
  for (const std::string &m : order)
    os << "  {\"" << m << "\", dispatch_" << m << "},\n";
  os << "};\n\n} // namespace\n\n";
  os << "const char *const kraftwerk::" << ns << "::kSupportedOpcodes[] = {\n";
  for (const std::string &m : order)
    os << "  \"" << m << "\",\n";
  os << "  nullptr};\n";
  return false;
}

bool emitDexOpcodes(raw_ostream &os, const RecordKeeper &records) {
  emitSourceFileHeader("Dalvik opcode table", os);
  std::map<int64_t, const Record *> byOpcode;
  for (const Record *r : records.getAllDerivedDefinitions("Dex_Insn")) {
    int64_t opc = r->getValueAsInt("Opcode");
    if (opc < 0 || opc > 0xff || !byOpcode.emplace(opc, r).second)
      PrintFatalError(r->getLoc(), "bad or duplicate opcode");
  }
  auto camel = [](StringRef s) {
    std::string out;
    bool up = true;
    for (char c : s) {
      if (c == '_') {
        up = true;
        continue;
      }
      out += up ? toUpper(c) : c;
      up = false;
    }
    return out;
  };
  for (auto [opc, r] : byOpcode) {
    SmallVector<std::string> flags;
    for (StringRef f : r->getValueAsListOfStrings("Flags"))
      flags.push_back(camel(f));
    std::string flagExpr = flags.empty() ? "0" : join(flags, " | ");
    os << formatv("KRAFTWERK_DEX_OPCODE(0x{0:x-2}, \"{1}\", \"{2}\", F{3}, {4}, {5})\n",
                  opc, r->getValueAsString("DexName"),
                  r->getValueAsString("opName"), r->getValueAsString("Format"),
                  camel(r->getValueAsString("Index")), flagExpr);
  }
  return false;
}

bool dispatch(raw_ostream &os, const RecordKeeper &records) {
  switch (action) {
  case Action::GenDexOpcodes:
    return emitDexOpcodes(os, records);
  case Action::GenX86Semantics:
    return emitX86Semantics(os, records);
  case Action::GenA64Semantics:
    return emitMCSemantics(os, records, "AArch64 instruction semantics", "a64");
  case Action::GenRVSemantics:
    return emitMCSemantics(os, records, "RISC-V instruction semantics", "rv");
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  cl::ParseCommandLineOptions(argc, argv);
  return TableGenMain(argv[0], TableGenMainFn(&dispatch));
}
