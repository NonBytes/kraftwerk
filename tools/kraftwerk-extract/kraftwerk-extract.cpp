//===- kraftwerk-extract.cpp - Extract stripped-vs-debug training pairs ---===//
//
// Kraftwerk™ © 2026 Peter Garba
//
// Lifts functions of a binary (ELF/PE/Mach-O) in stripped form while aligning
// ground-truth names, prototypes, parameter names, stack/register local names,
// and struct definitions from DWARF, PDB, or an existing Kraftwerk Studio
// project database. Outputs one JSON object per line (JSONL) for RE model
// fine-tuning and evaluation (see docs/re-model-plan.md).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/DebugInfo.h"
#include "kraftwerk/Service/Disassembler.h"
#include "kraftwerk/Service/LiftPipeline.h"
#include "kraftwerk/Service/ProjectPaths.h"
#include "kraftwerk/Service/Prototypes.h"
#include "kraftwerk/Service/Session.h"
#include "kraftwerk/Service/VarNames.h"
#include "kraftwerk/Support/BinaryImage.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::service;

namespace {

cl::opt<std::string> inputPath(cl::Positional, cl::Required,
                               cl::desc("<binary (ELF/PE/Mach-O)>"));
cl::opt<std::string> outputPath("o", cl::desc("Output JSONL path ('-' for stdout)"),
                                cl::value_desc("file"), cl::init("-"));
cl::opt<std::string> debugFile("debug-file",
                               cl::desc("Explicit PDB or DWARF debug file"),
                               cl::value_desc("file"), cl::init(""));
cl::alias debugFilePdb("pdb", cl::desc("Alias for --debug-file"),
                       cl::aliasopt(debugFile));
cl::list<std::string> debugDirs("debug-dir",
                                cl::desc("DWARF debug directory (repeatable)"),
                                cl::value_desc("dir"));
cl::list<std::string> symbolStores("symbol-store",
                                   cl::desc("Local PDB symbol store (repeatable)"),
                                   cl::value_desc("dir"));
cl::opt<std::string> projectName("project",
                                 cl::desc("Logical project/package name tag"),
                                 cl::init(""));
cl::opt<std::string> compilerTag("compiler",
                                 cl::desc("Optional compiler/opt tag (e.g. gcc-O2, msvc-O2)"),
                                 cl::init(""));
cl::opt<std::string> abiOverride("abi",
                                 cl::desc("Override calling convention (sysv, win64, aapcs64, ...)"),
                                 cl::init(""));
cl::list<std::string> onlyFuncs("func",
                                cl::desc("Extract only these functions (name or hex addr, repeatable)"),
                                cl::value_desc("name|addr"));
cl::opt<unsigned> maxFunctions("max-functions",
                               cl::desc("Maximum number of functions to extract (0 = all)"),
                               cl::init(0));
cl::opt<unsigned> minOps("min-ops",
                         cl::desc("Skip functions with fewer than N lifted mach ops"),
                         cl::init(5));
cl::opt<unsigned> maxCodeChars("max-code-chars",
                               cl::desc("Skip functions whose stripped pseudo C exceeds N chars (0 = no cap)"),
                               cl::init(12000));
cl::opt<double> maskCallees("mask-callees",
                            cl::desc("Fraction [0.0..1.0] of internal callees masked as sub_ADDR"),
                            cl::init(1.0));
cl::opt<uint64_t> rngSeed("seed",
                          cl::desc("Seed for deterministic callee masking"),
                          cl::init(42));
cl::opt<unsigned> numJobs("jobs", cl::desc("Worker threads"), cl::init(1));
cl::alias numJobsShort("j", cl::desc("Alias for --jobs"), cl::aliasopt(numJobs));
cl::opt<bool> includeIR("include-ir",
                        cl::desc("Include stripped optimized LLVM IR in each JSONL record"),
                        cl::init(false));
cl::opt<bool> includeGtC("include-gt-c",
                         cl::desc("Run a second lift with debug info and include typed ground-truth pseudo C"),
                         cl::init(false));
cl::opt<bool> resolveIndirect("resolve",
                              cl::desc("Resolve indirect jumps/jump tables while lifting"),
                              cl::init(true));
cl::opt<bool> enableMba("mba",
                        cl::desc("Enable MBA simplification while lifting"),
                        cl::init(false));
cl::opt<bool> useProjectDb("use-project-db",
                           cl::desc("Use the binary's existing Kraftwerk project DB (harvests user annotations)"),
                           cl::init(false));
cl::opt<bool> requireDebug("require-debug",
                           cl::desc("Fail if no debug info (or user annotations with --use-project-db) is available"),
                           cl::init(false));
cl::opt<bool> skipBoilerplate("skip-boilerplate",
                              cl::desc("Skip TraceLogging, dynamic initializers, and non-code symbols"),
                              cl::init(true));
cl::opt<bool> quiet("quiet", cl::desc("Suppress progress summary on stderr"),
                    cl::init(false));

std::string hexAddr(uint64_t a) { return "0x" + utohexstr(a, /*LowerCase=*/true); }
std::string hexBare(uint64_t a) { return utohexstr(a, /*LowerCase=*/true); }

const char *archName(BinaryImage::Arch a) {
  switch (a) {
  case BinaryImage::Arch::X86_64:
    return "x86-64";
  case BinaryImage::Arch::AArch64:
    return "aarch64";
  case BinaryImage::Arch::X86_32:
    return "x86";
  case BinaryImage::Arch::ARM:
    return "armv7";
  case BinaryImage::Arch::BPF:
    return "ebpf";
  case BinaryImage::Arch::RISCV64:
    return "riscv64";
  case BinaryImage::Arch::RISCV32:
    return "riscv32";
  default:
    return "unknown";
  }
}

/// Strip leading `#include ...` lines from pseudo C (same as runNaming in
/// kraftwerk-server.cpp) so training inputs match Kraftwerk's LLM prompt.
std::string stripIncludes(StringRef text) {
  size_t inc = text.rfind("#include");
  if (inc == StringRef::npos)
    return text.ltrim().str();
  size_t nl = text.find('\n', inc);
  if (nl == StringRef::npos)
    return "";
  return text.drop_front(nl + 1).ltrim().str();
}

/// Trim LLVM IR to the main `define ...` body (same as runNaming).
std::string trimLlvmIr(StringRef text) {
  size_t d = text.find("define ");
  std::string code = (d == StringRef::npos ? text : text.substr(d)).str();
  size_t attr = code.find("\nattributes #");
  if (attr != std::string::npos)
    code.resize(attr);
  return code;
}

bool identStart(char c) { return std::isalpha((unsigned char)c) || c == '_'; }
bool identChar(char c) { return std::isalnum((unsigned char)c) || c == '_'; }

StringRef declName(StringRef d) {
  d = d.trim();
  if (size_t b = d.find('['); b != StringRef::npos)
    d = d.take_front(b).rtrim();
  size_t e = d.size(), s = e;
  while (s > 0 && identChar(d[s - 1]))
    --s;
  StringRef n = d.slice(s, e);
  return isCIdentifier(n) ? n : StringRef();
}

/// Extract the ordered parameter names from the main function signature of
/// pseudo C text (mirrors VarNames.cpp::pseudoVariables).
std::vector<std::string> pseudoParams(StringRef text) {
  std::vector<std::string> out;
  size_t best = StringRef::npos, pos = 0;
  while (pos < text.size()) {
    size_t eol = text.find('\n', pos);
    StringRef line = text.slice(pos, eol == StringRef::npos ? text.size() : eol);
    StringRef t = line.rtrim();
    if (!line.empty() && identStart(line[0]) && t.ends_with("{") && t.contains('(') &&
        !t.starts_with("struct ") && !t.starts_with("typedef "))
      best = pos;
    if (eol == StringRef::npos)
      break;
    pos = eol + 1;
  }
  if (best == StringRef::npos)
    return out;
  StringRef body = text.drop_front(best);
  StringRef sig = body.take_front(body.find('\n'));
  size_t lp = sig.find('('), rp = sig.rfind(')');
  if (lp == StringRef::npos || rp == StringRef::npos || rp <= lp)
    return out;
  StringRef ps = sig.slice(lp + 1, rp);
  int depth = 0;
  size_t from = 0;
  for (size_t i = 0; i <= ps.size(); ++i) {
    if (i < ps.size()) {
      depth += ps[i] == '(' || ps[i] == '[' ? 1 : ps[i] == ')' || ps[i] == ']' ? -1 : 0;
      if (depth || ps[i] != ',')
        continue;
    }
    StringRef p = ps.slice(from, i).trim();
    if (p != "void" && p.contains(' ')) {
      StringRef n = declName(p);
      if (!n.empty() && !isCReserved(n))
        out.push_back(n.str());
    }
    from = i + 1;
  }
  return out;
}

/// Extract register-held variable renames on stripped pseudo C using the exact
/// same instruction-address rule as nameRegisterVars() in LiftPipeline.cpp.
std::map<std::string, std::string>
extractRegisterVars(StringRef text, const std::vector<uint64_t> &lineAddrs,
                    const BinaryImage &image, const Session &session) {
  static const Regex assign("^[ \t]*([A-Za-z_][A-Za-z0-9_ ]*[ *])?(t[0-9]+) = ");
  Disassembler dis;
  std::map<std::string, std::string> names;
  std::set<std::string> givenTo;
  SmallVector<StringRef> lines;
  text.split(lines, '\n');

  for (size_t i = 0; i < lines.size() && i < lineAddrs.size(); ++i) {
    if (!lineAddrs[i])
      continue;
    SmallVector<StringRef> m;
    if (!assign.match(lines[i], &m))
      continue;
    std::string temp = m[2].str();
    if (names.count(temp))
      continue;
    Insn in = dis.decode(image, lineAddrs[i]);
    if (in.kind == Insn::Kind::Invalid || !in.length)
      continue;
    std::vector<std::string> vars = session.registerVarNamesAt(lineAddrs[i] + in.length);
    if (vars.empty() || !llvm::all_equal(vars))
      continue;
    const std::string &v = vars[0];
    if (!isCIdentifier(v) || isCReserved(v) || givenTo.count(v))
      continue;
    names[temp] = v;
    givenTo.insert(v);
  }
  return names;
}

/// Deterministic unit-interval hash in [0, 1) for reproducible callee masking.
double detUnitHash(uint64_t seed, uint64_t a, uint64_t b) {
  uint64_t x = seed ^ (a * 0x9e3779b97f4a7c15ULL) ^ (b * 0xbf58476d1ce4e5b9ULL);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  x ^= (x >> 31);
  return double(x >> 11) * (1.0 / double(1ULL << 53));
}

/// Clean an identifier for C/naming use: demangle C++ names, strip outer
/// parameter list and verbose template arguments, keeping `Class::Method` or
/// plain function names readable.
std::string cleanGtName(StringRef raw) {
  if (raw.empty())
    return "";
  std::string dem = llvm::demangle(raw.str());
  if (dem.empty() || dem == raw) {
    // Strip Win32 x86 stdcall/fastcall decoration: `_Foo@12` / `@Foo@8` -> `Foo`.
    if ((raw.starts_with("_") || raw.starts_with("@")) && raw.contains('@')) {
      StringRef core = raw.drop_front(1);
      size_t at = core.rfind('@');
      unsigned bytes = 0;
      if (at != StringRef::npos && at > 0 &&
          !core.drop_front(at + 1).getAsInteger(10, bytes))
        return core.take_front(at).str();
    }
    return raw.str();
  }

  // Strip the trailing parameter list `(...)` (plus `const`/`noexcept`/etc.).
  size_t rp = dem.rfind(')');
  if (rp != std::string::npos) {
    int paren = 0;
    size_t lp = std::string::npos;
    for (size_t i = rp + 1; i-- > 0;) {
      if (dem[i] == ')')
        ++paren;
      else if (dem[i] == '(') {
        --paren;
        if (paren == 0) {
          lp = i;
          break;
        }
      }
    }
    if (lp != std::string::npos)
      dem.resize(lp);
  }

  // Collapse template argument lists `<...>` so names stay concise
  // ("Foo<int, bar<char>>::Baz<double>" -> "Foo::Baz").
  std::string noTpl;
  noTpl.reserve(dem.size());
  int angle = 0;
  for (size_t i = 0; i < dem.size(); ++i) {
    char c = dem[i];
    if (c == '<') {
      ++angle;
    } else if (c == '>' && angle > 0) {
      --angle;
    } else if (angle == 0) {
      noTpl.push_back(c);
    }
  }
  StringRef s = StringRef(noTpl).trim();

  // Strip return type / qualifiers / calling conventions before the last space
  // (keeping operator names like "operator==" or "`dynamic initializer...`" intact).
  if (!s.contains('`') && !s.contains("operator")) {
    size_t sp = s.rfind(' ');
    if (sp != std::string::npos && sp + 1 < s.size())
      s = s.drop_front(sp + 1);
  }
  return s.trim().str();
}

bool isPlaceholderName(StringRef n) {
  return n.empty() || n.starts_with("sub_") || n.starts_with("FUN_") || n.starts_with("loc_");
}

bool isNonCodeOrBoilerplateSymbol(StringRef raw, StringRef clean) {
  // MSVC data / RTTI / string-literal / import thunk manglings.
  if (raw.starts_with("??_7") || raw.starts_with("??_8") || raw.starts_with("??_R") ||
      raw.starts_with("??_C") || raw.starts_with("__imp_") || raw.starts_with("_imp_"))
    return true;
  if (clean.contains("`dynamic initializer") || clean.contains("`dynamic atexit") ||
      clean.contains("`vftable'") || clean.contains("`vbtable'") ||
      clean.contains("`RTTI ") || clean.contains("`string'") ||
      clean.contains("::dtor$") || clean.contains("::catch$") ||
      clean.contains("::fin$") || clean.contains("::filt$"))
    return true;
  if (clean.starts_with("_tlg") || clean.starts_with("TraceLogging") ||
      clean.starts_with("__tlg") || clean.starts_with("McTemplate"))
    return true;
  return false;
}

struct TempDirGuard {
  std::string path;
  ~TempDirGuard() {
    if (!path.empty())
      sys::fs::remove_directories(path);
  }
};

} // namespace

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  cl::ParseCommandLineOptions(
      argc, argv,
      "Kraftwerk dataset extractor: emits stripped-vs-debug JSONL pairs\n");

  if (!sys::fs::exists(inputPath)) {
    errs() << "kraftwerk-extract: file not found: " << inputPath << "\n";
    return 1;
  }

  // Isolate project DB in a temporary directory unless --use-project-db is set,
  // so batch extraction never pollutes ~/.local/share/kraftwerk/projects.
  TempDirGuard tmpGuard;
  if (!useProjectDb) {
    SmallString<128> tmp;
    if (std::error_code ec = sys::fs::createUniqueDirectory("kraftwerk-extract", tmp)) {
      errs() << "kraftwerk-extract: cannot create temp dir: " << ec.message() << "\n";
      return 1;
    }
    tmpGuard.path = tmp.str().str();
    setProjectDir(tmpGuard.path);
  }

  // Configure debug info auto-loading before opening the session.
  Session::DebugOptions dbgOpts;
  dbgOpts.mode = Session::DebugMode::Auto;
  dbgOpts.locate.explicitFile = debugFile;
  dbgOpts.locate.debugDirs.assign(debugDirs.begin(), debugDirs.end());
  dbgOpts.locate.symbolStores.assign(symbolStores.begin(), symbolStores.end());
  // Also search Kraftwerk's default debug download cache (~/.cache/kraftwerk/debug).
  {
    SmallString<256> cacheDir;
    if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
      cacheDir = xdg;
    } else if (sys::path::home_directory(cacheDir)) {
      sys::path::append(cacheDir, ".cache");
    }
    if (!cacheDir.empty()) {
      sys::path::append(cacheDir, "kraftwerk", "debug");
      dbgOpts.locate.symbolStores.push_back(cacheDir.str().str());
    }
  }
  dbgOpts.locate.systemPaths = true;
  Session::setDebugOptions(dbgOpts);

  auto sessionOrErr = Session::open(inputPath);
  if (!sessionOrErr) {
    errs() << "kraftwerk-extract: failed to open " << inputPath << ": "
           << toString(sessionOrErr.takeError()) << "\n";
    return 1;
  }
  std::shared_ptr<Session> session = std::move(*sessionOrErr);

  // If an explicit debug file was given and Session::open didn't auto-load it
  // (e.g., mismatched timestamp/forced), try loading explicitly.
  if (!debugFile.empty() && session->debugState() != "loaded") {
    std::string err = session->loadDebugInfo(debugFile, /*force=*/false, /*remember=*/false);
    if (!err.empty()) {
      errs() << "kraftwerk-extract: warning: could not load debug file '"
             << debugFile << "': " << err << "\n";
    }
  }

  // Load a completely clean BinaryImage (no debug TypeLibrary overlay!) for
  // stripped lifting so no debug types, struct names, or stack locals leak.
  auto strippedImgOrErr = BinaryImage::load(inputPath);
  if (!strippedImgOrErr) {
    errs() << "kraftwerk-extract: failed to load image: "
           << toString(strippedImgOrErr.takeError()) << "\n";
    return 1;
  }
  const BinaryImage strippedImg = std::move(*strippedImgOrErr);

  std::shared_ptr<const DebugImport> dbgImp = session->debugImport();
  const std::string debugKind = dbgImp ? dbgImp->kind : "none";
  const std::map<uint64_t, std::string> userNames = session->names();
  const std::map<uint64_t, std::string> userComments = session->comments();

  if (requireDebug && !dbgImp && userNames.empty()) {
    errs() << "kraftwerk-extract: no debug info loaded for " << inputPath
           << " (state=" << session->debugState() << ")\n";
    return 1;
  }

  // Prepare string & function indexes up front (thread-safe reads afterwards).
  session->prepareStrings();
  std::vector<FunctionInfo> allFuncs = session->functions();

  // Build set of known internal function addresses for clean callee masking.
  std::set<uint64_t> knownFuncAddrs;
  for (const FunctionInfo &fi : allFuncs)
    knownFuncAddrs.insert(fi.addr);

  // Determine target functions to extract.
  std::vector<uint64_t> targets;
  if (!onlyFuncs.empty()) {
    for (const std::string &spec : onlyFuncs) {
      if (auto addr = session->addressOf(spec)) {
        targets.push_back(*addr);
      } else {
        errs() << "kraftwerk-extract: unknown function '" << spec << "'\n";
        return 1;
      }
    }
  } else {
    for (const FunctionInfo &fi : allFuncs) {
      if (strippedImg.importAt(fi.addr))
        continue;
      // Only extract functions that have a real ground-truth name (from debug
      // info, ELF/PE symbol table, or user annotations). Skip non-function
      // debug symbols (read-only tables / vftables inside .text).
      std::string rawName;
      if (auto ds = session->debugSymbolAt(fi.addr)) {
        if (!ds->isFunction || ds->name.empty())
          continue;
        rawName = ds->name;
      } else if (auto it = userNames.find(fi.addr); it != userNames.end() && !it->second.empty()) {
        rawName = it->second;
      } else if (auto sym = strippedImg.symbolAt(fi.addr); sym && !sym->empty()) {
        rawName = *sym;
      }
      if (isPlaceholderName(rawName))
        continue;
      if (skipBoilerplate && isNonCodeOrBoilerplateSymbol(rawName, cleanGtName(rawName)))
        continue;
      targets.push_back(fi.addr);
    }
    if (maxFunctions > 0 && targets.size() > maxFunctions) {
      // Deterministic sample across the whole binary so capping large DLLs
      // doesn't bias toward CRT/init functions at the start of .text.
      std::sort(targets.begin(), targets.end(), [](uint64_t a, uint64_t b) {
        return detUnitHash(rngSeed, a, 0x517cc1b727220a95ULL) <
               detUnitHash(rngSeed, b, 0x517cc1b727220a95ULL);
      });
      targets.resize(maxFunctions);
      std::sort(targets.begin(), targets.end());
    }
  }

  // Open output stream.
  std::unique_ptr<raw_fd_ostream> fileOut;
  raw_ostream *out = &outs();
  if (outputPath != "-") {
    std::error_code ec;
    fileOut = std::make_unique<raw_fd_ostream>(outputPath, ec, sys::fs::OF_Text);
    if (ec) {
      errs() << "kraftwerk-extract: cannot open output '" << outputPath
             << "': " << ec.message() << "\n";
      return 1;
    }
    out = fileOut.get();
  }

  initializeLiftPipeline();

  const std::string binaryBase = sys::path::filename(inputPath).str();
  const std::string proj = projectName.empty() ? binaryBase : projectName.getValue();
  const std::string abi = abiOverride.empty() ? std::string(session->defaultAbi()) : abiOverride.getValue();
  const std::string arch = archName(strippedImg.arch());
  const std::string format = strippedImg.isPE() ? "pe" : strippedImg.isMachO() ? "macho" : "elf";
  const std::shared_ptr<const BinaryImage> gtImg = session->image();
  const PrototypeDB &gtDb = PrototypeDB::forImage(*gtImg);

  std::atomic<size_t> nextIdx{0};
  std::atomic<unsigned> emitted{0}, skipped{0}, failed{0};
  std::mutex outMu;

  unsigned workers = std::max(1u, std::min<unsigned>(numJobs, std::max<size_t>(1, targets.size())));

  auto worker = [&]() {
    Disassembler dis;
    while (true) {
      size_t idx = nextIdx.fetch_add(1);
      if (idx >= targets.size())
        break;
      uint64_t addr = targets[idx];

      // 1. Gather ground truth metadata.
      std::string rawName;
      std::string gtSource = "symbol";
      if (auto it = userNames.find(addr); it != userNames.end() && !it->second.empty()) {
        rawName = it->second;
        gtSource = "user";
      } else if (auto ds = session->debugSymbolAt(addr); ds && !ds->name.empty()) {
        rawName = ds->name;
        gtSource = debugKind;
      } else if (auto sym = strippedImg.symbolAt(addr); sym && !sym->empty()) {
        rawName = *sym;
        gtSource = "symbol";
      }
      if (isPlaceholderName(rawName)) {
        ++skipped;
        continue;
      }
      std::string gtName = cleanGtName(rawName);

      // 2. Lift in stripped mode (no debug types, no register vars, masked internal symbols).
      LiftRequest req;
      req.addr = addr;
      req.name = "sub_" + hexBare(addr);
      req.abi = abi;
      req.optimize = true;
      req.resolve = resolveIndirect;
      req.mba = enableMba;
      req.returnRax = true;
      req.wantLLVM = false;
      req.wantLLVMOpt = true;
      req.wantAsm = false;
      req.nameOf = [&](uint64_t t) -> std::string {
        if (strippedImg.importAt(t))
          return ""; // keep real import names (malloc, CreateFileW, ...)
        if (t == addr)
          return "sub_" + hexBare(t);
        bool mask = maskCallees >= 1.0 ||
                    (maskCallees > 0.0 && detUnitHash(rngSeed, addr, t) < maskCallees);
        if (mask)
          return knownFuncAddrs.count(t) ? ("sub_" + hexBare(t)) : ("dat_" + hexBare(t));
        // Unmasked internal target: use session's known name if available.
        return session->liftNameAt(t);
      };

      LiftResult r = runLift(strippedImg, req);
      if (!r.ok || r.pseudoC.text.empty()) {
        ++failed;
        continue;
      }
      if (r.ops < minOps) {
        ++skipped;
        continue;
      }

      std::string strippedCode = stripIncludes(r.pseudoC.text);
      if (maxCodeChars > 0 && strippedCode.size() > maxCodeChars) {
        ++skipped;
        continue;
      }

      std::string sigLine;
      for (const LiftDiagnostic &dg : r.diagnostics)
        if (StringRef(dg.message).starts_with("C signature"))
          sigLine = dg.message;

      // 3. Collect referenced imports and strings (same logic as runNaming).
      std::set<std::string> strs, imps;
      FunctionExtent ext = dis.walk(strippedImg, addr, 5000);
      for (uint64_t ia : ext.instructions) {
        Insn in = dis.decode(strippedImg, ia);
        if (in.memRef) {
          if (auto str = session->stringAt(*in.memRef); str && strs.size() < 25)
            strs.insert(utf8Prefix(str->text, 120));
          if (auto imp = strippedImg.importAt(*in.memRef))
            imps.insert(*imp);
        }
      }

      // 4. Align stripped pseudo-C variables to ground truth.
      std::vector<std::string> strippedVars = pseudoVariables(r.pseudoC.text);
      std::vector<std::string> strippedParams = pseudoParams(r.pseudoC.text);
      std::set<std::string> strippedVarSet(strippedVars.begin(), strippedVars.end());
      auto keys = stableVarKeys(r.pseudoC.text, r.pseudoC.lineAddrs);

      std::map<std::string, std::string> gtVarMap;   // stripped_var -> gt_name
      std::map<std::string, std::string> gtVarTypes; // stripped_var -> gt_type
      std::set<std::string> usedGtNames;
      auto recordVar = [&](const std::string &from, const std::string &to,
                           const std::string &ty) {
        if (!strippedVarSet.count(from))
          return;
        if (!ty.empty() && !gtVarTypes.count(from))
          gtVarTypes[from] = ty;
        if (to.empty() || to == from || !isCIdentifier(to) || isCReserved(to))
          return;
        if (gtVarMap.count(from) || usedGtNames.count(to))
          return;
        gtVarMap[from] = to;
        usedGtNames.insert(to);
      };

      // 4a. Prototype & parameter alignment (from debug overlay or C++ mangling).
      std::optional<Prototype> proto = gtDb.functionAt(addr);
      if (!proto)
        proto = prototypeFromMangledName(rawName);

      std::vector<std::string> structDefs;
      std::set<std::string> seenStructs;
      auto collectRecord = [&](const std::string &typeSpelling) {
        if (typeSpelling.empty())
          return;
        const RecordType *rec = gtDb.recordForType(typeSpelling, /*throughPointer=*/true);
        if (rec && !rec->name.empty() && !rec->fields.empty() &&
            seenStructs.insert(rec->name).second) {
          structDefs.push_back(rec->text());
        }
      };

      if (proto) {
        collectRecord(proto->ret.spelling);
        for (size_t i = 0; i < proto->params.size(); ++i) {
          collectRecord(proto->params[i].second.spelling);
          if (i < strippedParams.size())
            recordVar(strippedParams[i], proto->params[i].first,
                      proto->params[i].second.spelling);
        }
      }

      // 4b. Stack-slot locals from debug info / applied types.
      // AppliedVar::offset is relative to entry SP (negative for local_X/buf_X,
      // positive for arg_X). PseudoC prints address-taken stack slots as buf_X.
      for (const PrototypeDB::AppliedVar &av : gtDb.appliedLocals(addr)) {
        if (av.rec && !av.rec->name.empty() && !av.rec->fields.empty() &&
            seenStructs.insert(av.rec->name).second)
          structDefs.push_back(av.rec->text());
        else
          collectRecord(av.type);
        if (av.offset < 0) {
          std::string h = utohexstr(uint64_t(-av.offset), /*LowerCase=*/true);
          if (strippedVarSet.count("local_" + h))
            recordVar("local_" + h, av.var, av.type);
          else if (strippedVarSet.count("buf_" + h))
            recordVar("buf_" + h, av.var, av.type);
        } else if (av.offset > 0) {
          std::string h = utohexstr(uint64_t(av.offset), /*LowerCase=*/true);
          if (strippedVarSet.count("arg_" + h))
            recordVar("arg_" + h, av.var, av.type);
        }
      }

      // 4c. Register-held temporaries from debug location ranges (varLocs).
      auto regVars = extractRegisterVars(r.pseudoC.text, r.pseudoC.lineAddrs,
                                         strippedImg, *session);
      for (const auto &[tmpName, dbgName] : regVars)
        recordVar(tmpName, dbgName, "");

      // 4d. User variable renames from Studio project DB (if --use-project-db).
      if (useProjectDb) {
        auto storedVars = session->varNames(addr);
        if (!storedVars.empty()) {
          auto resolved = resolveVarNames(storedVars, keys);
          for (const auto &[from, to] : resolved)
            recordVar(from, to, "");
        }
      }

      // 5. Optional second lift with debug info enabled (--include-gt-c).
      std::string gtCode;
      if (includeGtC) {
        LiftRequest gtReq;
        gtReq.addr = addr;
        gtReq.name = session->liftName(addr);
        gtReq.abi = abi;
        gtReq.optimize = true;
        gtReq.resolve = resolveIndirect;
        gtReq.mba = enableMba;
        gtReq.returnRax = true;
        gtReq.wantLLVM = false;
        gtReq.wantLLVMOpt = true;
        gtReq.wantAsm = false;
        gtReq.nameOf = [&](uint64_t t) { return session->liftNameAt(t); };
        gtReq.registerVarsFrom = [&](uint64_t t) { return session->registerVarNamesAt(t); };
        LiftResult gr = runLift(*gtImg, gtReq);
        if (gr.ok && !gr.pseudoC.text.empty())
          gtCode = stripIncludes(gr.pseudoC.text);
      }

      // 6. Build JSON record.
      json::Array jImports, jStrings, jStrippedVars, jStrippedParams, jStructs;
      for (const auto &im : imps)
        jImports.push_back(im);
      for (const auto &st : strs)
        jStrings.push_back(st);
      for (const auto &sv : strippedVars)
        jStrippedVars.push_back(sv);
      for (const auto &sp : strippedParams)
        jStrippedParams.push_back(sp);
      for (const auto &sd : structDefs)
        jStructs.push_back(sd);

      json::Object jVarMap, jVarTypes;
      for (const auto &[k, v] : gtVarMap)
        jVarMap[k] = v;
      for (const auto &[k, v] : gtVarTypes)
        jVarTypes[k] = v;

      json::Object jGt{
          {"name", gtName},
          {"source", gtSource},
          {"variables", std::move(jVarMap)},
          {"has_locals", !gtVarMap.empty()},
      };
      if (rawName != gtName)
        jGt["raw_name"] = rawName;
      if (proto)
        jGt["prototype"] = proto->text();
      if (!jVarTypes.empty())
        jGt["variable_types"] = std::move(jVarTypes);
      if (!jStructs.empty())
        jGt["structs"] = std::move(jStructs);
      if (auto it = userComments.find(addr); it != userComments.end() && !it->second.empty())
        jGt["comment"] = it->second;
      if (!gtCode.empty())
        jGt["typed_c"] = std::move(gtCode);

      json::Object rec{
          {"project", proj},
          {"binary", binaryBase},
          {"format", format},
          {"arch", arch},
          {"abi", abi},
          {"debug_kind", debugKind},
          {"addr", hexAddr(addr)},
          {"instructions", int64_t(r.instructions)},
          {"ir_ops", int64_t(r.ops)},
          {"sig_line", sigLine},
          {"imports", std::move(jImports)},
          {"strings", std::move(jStrings)},
          {"stripped_vars", std::move(jStrippedVars)},
          {"stripped_params", std::move(jStrippedParams)},
          {"stripped_c", std::move(strippedCode)},
          {"gt", std::move(jGt)},
      };
      if (!compilerTag.empty())
        rec["compiler"] = compilerTag.getValue();
      if (includeIR && !r.llvmOpt.text.empty())
        rec["stripped_ir"] = trimLlvmIr(r.llvmOpt.text);

      std::string line;
      {
        raw_string_ostream os(line);
        os << json::Value(std::move(rec)) << "\n";
      }
      {
        std::lock_guard<std::mutex> g(outMu);
        *out << line;
      }
      ++emitted;
    }
  };

  std::vector<std::thread> pool;
  for (unsigned i = 1; i < workers; ++i)
    pool.emplace_back(worker);
  worker();
  for (auto &t : pool)
    t.join();

  out->flush();
  if (!quiet) {
    errs() << "kraftwerk-extract: " << binaryBase << " (" << debugKind << "): "
           << emitted.load() << " emitted, " << skipped.load() << " skipped, "
           << failed.load() << " failed (of " << targets.size() << " candidates)\n";
  }
  return 0;
}
