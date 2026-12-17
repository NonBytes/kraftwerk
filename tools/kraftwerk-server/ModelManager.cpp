//===- ModelManager.cpp - Local llama-server & OSS index manager ----------===//
//
// Kraftwerk™ © 2026 Peter Garba
//
//===----------------------------------------------------------------------===//

#include "ModelManager.h"

#include "kraftwerk/Service/OssIndex.h"

#include "httplib.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <thread>

#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace llvm;
using namespace kraftwerk::server;

namespace {

std::string homeDir() {
  if (const char *h = std::getenv("HOME"); h && *h)
    return std::string(h);
#ifdef _WIN32
  if (const char *h = std::getenv("USERPROFILE"); h && *h)
    return std::string(h);
#endif
  return ".";
}

std::string configFilePath() {
  SmallString<256> p(homeDir());
  sys::path::append(p, ".config", "kraftwerk", "models.json");
  return std::string(p);
}

std::string defaultModelsDir() {
  SmallString<256> p(homeDir());
  sys::path::append(p, ".cache", "kraftwerk", "models");
  return std::string(p);
}

std::string defaultCacheDir() {
  SmallString<256> p(homeDir());
  sys::path::append(p, ".cache", "kraftwerk");
  return std::string(p);
}

std::string defaultOssIndexFile() {
  SmallString<256> p(homeDir());
  sys::path::append(p, ".cache", "kraftwerk", "oss-index.db");
  return std::string(p);
}

std::string runCapture(StringRef program, const std::vector<std::string> &args,
                       unsigned timeoutSec = 10) {
  SmallString<128> tmp;
  if (sys::fs::createTemporaryFile("kw-cmd", "txt", tmp))
    return {};
  SmallVector<StringRef> argv;
  argv.push_back(program);
  for (const std::string &a : args)
    argv.push_back(a);
  std::optional<StringRef> redirs[3] = {std::nullopt, StringRef(tmp),
                                        StringRef(tmp)};
  sys::ExecuteAndWait(program, argv, std::nullopt, redirs, timeoutSec);
  std::string out;
  if (auto buf = MemoryBuffer::getFile(tmp))
    out = (*buf)->getBuffer().str();
  sys::fs::remove(tmp);
  return out;
}

} // namespace

const std::vector<ModelPreset> &ModelManager::presets() {
  static const std::vector<ModelPreset> kPresets = {
      {
          "qwen3-8b-v1",
          "Qwen3-8B v1 + DFlash (Recommended)",
          "Primary RE naming & Studio agent model (6.3 GB Q6_K + 1.1 GB DFlash drafter, 100% valid JSON, ~166 t/s).",
          "llm",
          {
              {"pgarba/kraftwerk-re-qwen3-8b-v1-gguf",
               "kraftwerk-re-qwen3-8b-v1-q6_k.gguf", "llm",
               6730000000ULL},
              {"pgarba/kraftwerk-re-qwen3-8b-v1-gguf",
               "qwen3-8b-dflash-b16-q8_0.gguf", "draft",
               1120000000ULL},
          },
      },
      {
          "bolt-e4b-v1",
          "Nemotron-3.5-Bolt-E4B v1 (Fast Batch)",
          "Compact ~4.5B active model (5.8 GB Q6_K, no drafter needed, 2.1x faster batched naming, low collisions).",
          "llm",
          {
              {"pgarba/kraftwerk-re-bolt-e4b-v1-gguf",
               "kraftwerk-re-bolt-e4b-v1-q6_k.gguf", "llm",
               6170000000ULL},
          },
      },
      {
          "oss-embed-v1",
          "Model B · OSS Function Encoder + Index",
          "Contrastive Qwen3-Embedding-0.6B (610 MB Q8_0) + prebuilt multi-version oss-index.db for stripped OSS & CVE matching.",
          "embed",
          {
              {"pgarba/kraftwerk-re-oss-embed-0.6b-v1-gguf",
               "kraftwerk-re-oss-embed-0.6b-v1-q8_0.gguf", "embed",
               639000000ULL},
              {"pgarba/kraftwerk-re-oss-embed-0.6b-v1-gguf",
               "oss-index.db", "oss_index",
               80000000ULL},
          },
      },
  };
  return kPresets;
}

ModelManager::ModelManager() {
  cfg_.modelsDir = defaultModelsDir();
  cfg_.ossIndexPath = service::resolveOssIndexPath();
  if (cfg_.ossIndexPath.empty())
    cfg_.ossIndexPath = defaultOssIndexFile();
  llmSlot_.logPath = defaultCacheDir() + "/llama-llm.log";
  embedSlot_.logPath = defaultCacheDir() + "/llama-embed.log";
}

ModelManager::~ModelManager() { stopAll(); }

void ModelManager::loadConfig() {
  std::lock_guard<std::mutex> g(mu_);
  std::string path = configFilePath();
  auto buf = MemoryBuffer::getFile(path);
  if (!buf)
    return;
  auto parsed = json::parse((*buf)->getBuffer());
  if (!parsed) {
    consumeError(parsed.takeError());
    return;
  }
  const json::Object *o = parsed->getAsObject();
  if (!o)
    return;
  if (auto s = o->getString("llamaServerBin"))
    cfg_.llamaServerBin = s->str();
  if (auto s = o->getString("modelsDir"); s && !s->empty())
    cfg_.modelsDir = s->str();
  if (auto s = o->getString("gpuDevice"))
    cfg_.gpuDevice = s->str();
  if (auto s = o->getString("llmModel"))
    cfg_.llmModel = s->str();
  if (auto s = o->getString("llmDraft"))
    cfg_.llmDraft = s->str();
  if (auto s = o->getString("llmSpecType"); s && !s->empty())
    cfg_.llmSpecType = s->str();
  if (auto n = o->getInteger("llmPort"))
    cfg_.llmPort = unsigned(std::clamp<int64_t>(*n, 1024, 65535));
  if (auto n = o->getInteger("llmCtxSize"))
    cfg_.llmCtxSize = unsigned(std::clamp<int64_t>(*n, 2048, 131072));
  if (auto n = o->getInteger("llmParallel"))
    cfg_.llmParallel = unsigned(std::clamp<int64_t>(*n, 1, 16));
  if (auto n = o->getInteger("llmReasoningBudget"))
    cfg_.llmReasoningBudget = int(std::clamp<int64_t>(*n, -1, 32768));
  if (auto s = o->getString("embedModel"))
    cfg_.embedModel = s->str();
  if (auto n = o->getInteger("embedPort"))
    cfg_.embedPort = unsigned(std::clamp<int64_t>(*n, 1024, 65535));
  if (auto s = o->getString("embedEndpoint"))
    cfg_.embedEndpoint = s->str();
  if (auto s = o->getString("ossIndexPath"); s && !s->empty())
    cfg_.ossIndexPath = s->str();
}

void ModelManager::saveConfig() const {
  std::string path = configFilePath();
  sys::fs::create_directories(sys::path::parent_path(path));
  json::Object o{
      {"llamaServerBin", cfg_.llamaServerBin},
      {"modelsDir", cfg_.modelsDir},
      {"gpuDevice", cfg_.gpuDevice},
      {"llmModel", cfg_.llmModel},
      {"llmDraft", cfg_.llmDraft},
      {"llmSpecType", cfg_.llmSpecType},
      {"llmPort", int64_t(cfg_.llmPort)},
      {"llmCtxSize", int64_t(cfg_.llmCtxSize)},
      {"llmParallel", int64_t(cfg_.llmParallel)},
      {"llmReasoningBudget", int64_t(cfg_.llmReasoningBudget)},
      {"embedModel", cfg_.embedModel},
      {"embedPort", int64_t(cfg_.embedPort)},
      {"embedEndpoint", cfg_.embedEndpoint},
      {"ossIndexPath", cfg_.ossIndexPath},
  };
  std::error_code ec;
  raw_fd_ostream os(path, ec);
  if (ec)
    return;
  os << formatv("{0:2}\n", json::Value(std::move(o)));
}

ModelsConfig ModelManager::getConfig() const {
  std::lock_guard<std::mutex> g(mu_);
  return cfg_;
}

void ModelManager::updateConfig(const json::Object &patch) {
  std::lock_guard<std::mutex> g(mu_);
  bool binChanged = false;
  if (auto s = patch.getString("llamaServerBin")) {
    if (cfg_.llamaServerBin != s->str())
      binChanged = true;
    cfg_.llamaServerBin = s->str();
  }
  if (auto s = patch.getString("modelsDir"); s && !s->empty())
    cfg_.modelsDir = s->str();
  if (auto s = patch.getString("gpuDevice"))
    cfg_.gpuDevice = s->str();
  if (auto s = patch.getString("llmModel"))
    cfg_.llmModel = s->str();
  if (auto s = patch.getString("llmDraft"))
    cfg_.llmDraft = s->str();
  if (auto s = patch.getString("llmSpecType"); s && !s->empty())
    cfg_.llmSpecType = s->str();
  if (auto n = patch.getInteger("llmPort"))
    cfg_.llmPort = unsigned(std::clamp<int64_t>(*n, 1024, 65535));
  if (auto n = patch.getInteger("llmCtxSize"))
    cfg_.llmCtxSize = unsigned(std::clamp<int64_t>(*n, 2048, 131072));
  if (auto n = patch.getInteger("llmParallel"))
    cfg_.llmParallel = unsigned(std::clamp<int64_t>(*n, 1, 16));
  if (auto n = patch.getInteger("llmReasoningBudget"))
    cfg_.llmReasoningBudget = int(std::clamp<int64_t>(*n, -1, 32768));
  if (auto s = patch.getString("embedModel"))
    cfg_.embedModel = s->str();
  if (auto n = patch.getInteger("embedPort"))
    cfg_.embedPort = unsigned(std::clamp<int64_t>(*n, 1024, 65535));
  if (auto s = patch.getString("embedEndpoint"))
    cfg_.embedEndpoint = s->str();
  if (auto s = patch.getString("ossIndexPath"))
    cfg_.ossIndexPath = s->str();
  if (binChanged)
    gpusProbed_ = false;
  saveConfig();
}

std::string ModelManager::resolveLlamaBinLocked() const {
  if (!cfg_.llamaServerBin.empty() && sys::fs::can_execute(cfg_.llamaServerBin))
    return cfg_.llamaServerBin;
  if (const char *env = std::getenv("LLAMA_SERVER_BIN");
      env && *env && sys::fs::can_execute(env))
    return std::string(env);
  if (auto p = sys::findProgramByName("llama-server"))
    return *p;
  return {};
}

std::vector<json::Object> ModelManager::probeGpusLocked(bool force) {
  auto parseMiB = [](StringRef s) -> std::pair<uint64_t, uint64_t> {
    // Parse trailing "(24560 MiB, 24509 MiB free)" if present.
    size_t lp = s.rfind('(');
    size_t rp = s.rfind(')');
    if (lp == StringRef::npos || rp == StringRef::npos || rp <= lp)
      return {0, 0};
    StringRef inner = s.slice(lp + 1, rp);
    auto extractNumBefore = [](StringRef seg) -> uint64_t {
      size_t pos = seg.find("MiB");
      if (pos == StringRef::npos)
        return 0;
      StringRef num = seg.take_front(pos).trim();
      size_t start = num.size();
      while (start > 0 && std::isdigit(static_cast<unsigned char>(num[start - 1])))
        --start;
      uint64_t v = 0;
      if (num.drop_front(start).getAsInteger(10, v))
        return 0;
      return v;
    };
    auto [first, second] = inner.split(',');
    uint64_t total = extractNumBefore(first);
    uint64_t freeMem = second.empty() ? total : extractNumBefore(second);
    return {total, freeMem};
  };

  if (!gpusProbed_ || force) {
    cachedGpus_.clear();
    gpusProbed_ = true;
    std::string bin = resolveLlamaBinLocked();
    if (!bin.empty()) {
      std::string out = runCapture(bin, {"--list-devices"}, 8);
      StringRef rest(out);
      while (!rest.empty()) {
        auto [line, next] = rest.split('\n');
        rest = next;
        line = line.trim();
        // Matches lines like: "Vulkan1: AMD Radeon RX 7900 XTX (RADV NAVI31) (24560 MiB, 24509 MiB free)"
        if (line.starts_with("Vulkan") || line.starts_with("ROCm") ||
            line.starts_with("CUDA")) {
          auto [dev, desc] = line.split(':');
          StringRef backend, idx;
          if (dev.starts_with("Vulkan")) {
            backend = "Vulkan";
            idx = dev.drop_front(6);
          } else if (dev.starts_with("ROCm")) {
            backend = "ROCm";
            idx = dev.drop_front(4);
          } else if (dev.starts_with("CUDA")) {
            backend = "CUDA";
            idx = dev.drop_front(4);
          }
          if (!idx.empty()) {
            auto [totalMiB, freeMiB] = parseMiB(line);
            cachedGpus_.push_back(GpuDevice{backend.str(), idx.str(),
                                            line.str(), totalMiB, freeMiB});
          }
        }
      }
    }
  }
  std::vector<json::Object> arr;
  for (const GpuDevice &g : cachedGpus_)
    arr.push_back(json::Object{
        {"id", g.id},
        {"backend", g.backend},
        {"label", g.label},
        {"totalMiB", int64_t(g.totalMiB)},
        {"freeMiB", int64_t(g.freeMiB)},
    });
  return arr;
}

const ModelManager::GpuDevice *ModelManager::bestGpuLocked() const {
  const GpuDevice *best = nullptr;
  for (const GpuDevice &g : cachedGpus_) {
    if (!best || g.freeMiB > best->freeMiB ||
        (g.freeMiB == best->freeMiB && g.totalMiB > best->totalMiB))
      best = &g;
  }
  return best;
}

bool ModelManager::isPidAlive(int64_t pid) const {
  if (pid <= 0)
    return false;
#ifdef _WIN32
  return false;
#else
  int status = 0;
  pid_t r = waitpid(static_cast<pid_t>(pid), &status, WNOHANG);
  if (r == static_cast<pid_t>(pid))
    return false;
  return kill(static_cast<pid_t>(pid), 0) == 0;
#endif
}

void ModelManager::reapIfDeadLocked(ManagedSlot &slot) {
  if (slot.pid <= 0)
    return;
#ifndef _WIN32
  int status = 0;
  pid_t r = waitpid(static_cast<pid_t>(slot.pid), &status, WNOHANG);
  bool dead = false;
  std::string exitNote;
  if (r == static_cast<pid_t>(slot.pid)) {
    dead = true;
    if (WIFEXITED(status))
      exitNote = "llama-server exited with code " + std::to_string(WEXITSTATUS(status));
    else if (WIFSIGNALED(status))
      exitNote = "llama-server killed by signal " + std::to_string(WTERMSIG(status));
  } else if (kill(static_cast<pid_t>(slot.pid), 0) != 0) {
    dead = true;
    exitNote = "llama-server exited unexpectedly";
  }
  if (!dead)
    return;
  slot.pid = 0;
  if (slot.lastError.empty()) {
    std::string tail = readLogTail(slot.logPath, 4000);
    std::string bestLine;
    StringRef rest(tail);
    while (!rest.empty()) {
      auto [line, next] = rest.split('\n');
      rest = next;
      line = line.trim();
      if (line.contains("ErrorOutOfDeviceMemory") ||
          line.contains("failed to allocate") ||
          line.contains("failed to create context") ||
          line.contains("failed to load") ||
          line.contains("exiting due to"))
        bestLine = line.str();
    }
    slot.lastError = bestLine.empty() ? exitNote : (exitNote + ": " + bestLine);
  }
#endif
}

bool ModelManager::probeHealth(unsigned port, std::string *statusOut) {
  if (port == 0)
    return false;
  httplib::Client cli("127.0.0.1", int(port));
  cli.set_connection_timeout(0, 400000); // 400 ms
  cli.set_read_timeout(0, 800000);
  auto res = cli.Get("/health");
  if (!res)
    return false;
  if (statusOut)
    *statusOut = res->body;
  return res->status == 200;
}

std::string ModelManager::readLogTail(StringRef path, size_t maxBytes) {
  auto buf = MemoryBuffer::getFile(path);
  if (!buf)
    return {};
  StringRef s = (*buf)->getBuffer();
  if (s.size() > maxBytes)
    s = s.take_back(maxBytes);
  return s.str();
}

std::string ModelManager::presetDestPathLocked(const ModelPresetFile &f) const {
  if (f.role == "oss_index")
    return cfg_.ossIndexPath.empty() ? defaultOssIndexFile() : cfg_.ossIndexPath;
  SmallString<256> p(cfg_.modelsDir.empty() ? defaultModelsDir() : cfg_.modelsDir);
  sys::path::append(p, f.filename);
  return std::string(p);
}

json::Object ModelManager::ossIndexInfoLocked() const {
  std::string path = cfg_.ossIndexPath;
  if (path.empty())
    path = service::resolveOssIndexPath();
  json::Object o{{"path", path}, {"exists", false}};
  if (path.empty() || !sys::fs::exists(path))
    return o;
  o["exists"] = true;
  uint64_t sz = 0;
  if (!sys::fs::file_size(path, sz))
    o["sizeBytes"] = int64_t(sz);
  if (auto idx = service::OssIndex::open(path)) {
    o["projects"] = int64_t((*idx)->projectCount());
    o["signatures"] = int64_t((*idx)->signatureCount());
    o["embeddingDim"] = int64_t((*idx)->embeddingDim());
    o["embeddingModel"] = (*idx)->embeddingModel();
  } else {
    o["error"] = toString(idx.takeError());
  }
  return o;
}

json::Object ModelManager::slotStatusLocked(const char *name, ManagedSlot &slot,
                                            unsigned cfgPort) {
  reapIfDeadLocked(slot);
  unsigned p = slot.pid > 0 ? slot.port : cfgPort;
  std::string healthBody;
  bool healthy = probeHealth(p, &healthBody);
  bool managed = slot.pid > 0;
  return json::Object{
      {"slot", name},
      {"managed", managed},
      {"pid", slot.pid},
      {"port", int64_t(p)},
      {"endpoint", "http://127.0.0.1:" + std::to_string(p) + "/v1"},
      {"reachable", healthy},
      {"loading", managed && !healthy},
      {"model", managed ? slot.model : (StringRef(name) == "llm" ? cfg_.llmModel : cfg_.embedModel)},
      {"draft", managed ? slot.draft : (StringRef(name) == "llm" ? cfg_.llmDraft : std::string())},
      {"lastError", slot.lastError},
      {"logTail", readLogTail(slot.logPath, 4000)},
  };
}

json::Object ModelManager::statusJson(bool refreshGpus) {
  std::lock_guard<std::mutex> g(mu_);
  std::string bin = resolveLlamaBinLocked();
  auto gpus = probeGpusLocked(refreshGpus);

  // Discover local .gguf files in modelsDir.
  json::Array localFiles;
  if (!cfg_.modelsDir.empty() && sys::fs::is_directory(cfg_.modelsDir)) {
    std::error_code ec;
    std::vector<std::pair<std::string, uint64_t>> found;
    for (sys::fs::directory_iterator it(cfg_.modelsDir, ec), end;
         !ec && it != end; it.increment(ec)) {
      StringRef p = it->path();
      if (!p.ends_with(".gguf"))
        continue;
      uint64_t sz = 0;
      sys::fs::file_size(p, sz);
      found.push_back({p.str(), sz});
    }
    std::sort(found.begin(), found.end());
    for (const auto &[p, sz] : found)
      localFiles.push_back(json::Object{
          {"path", p},
          {"name", sys::path::filename(p).str()},
          {"sizeBytes", int64_t(sz)},
      });
  }

  // Preset availability.
  json::Array jPresets;
  for (const ModelPreset &pr : presets()) {
    bool allPresent = true;
    uint64_t totalBytes = 0;
    json::Array jFiles;
    for (const ModelPresetFile &f : pr.files) {
      std::string dest = presetDestPathLocked(f);
      bool present = sys::fs::exists(dest);
      allPresent &= present;
      totalBytes += f.approxBytes;
      jFiles.push_back(json::Object{
          {"repo", f.repo},
          {"filename", f.filename},
          {"role", f.role},
          {"dest", dest},
          {"present", present},
          {"approxBytes", int64_t(f.approxBytes)},
      });
    }
    jPresets.push_back(json::Object{
        {"id", pr.id},
        {"label", pr.label},
        {"description", pr.description},
        {"slot", pr.slot},
        {"installed", allPresent},
        {"approxBytes", int64_t(totalBytes)},
        {"files", std::move(jFiles)},
    });
  }

  json::Array jGpus;
  for (auto &go : gpus)
    jGpus.push_back(std::move(go));

  return json::Object{
      {"offline", std::getenv("KRAFTWERK_OFFLINE") != nullptr},
      {"llamaServerFound", !bin.empty()},
      {"llamaServerBinResolved", bin},
      {"config",
       json::Object{
           {"llamaServerBin", cfg_.llamaServerBin},
           {"modelsDir", cfg_.modelsDir},
           {"gpuDevice", cfg_.gpuDevice},
           {"llmModel", cfg_.llmModel},
           {"llmDraft", cfg_.llmDraft},
           {"llmSpecType", cfg_.llmSpecType},
           {"llmPort", int64_t(cfg_.llmPort)},
           {"llmCtxSize", int64_t(cfg_.llmCtxSize)},
           {"llmParallel", int64_t(cfg_.llmParallel)},
           {"llmReasoningBudget", int64_t(cfg_.llmReasoningBudget)},
           {"embedModel", cfg_.embedModel},
           {"embedPort", int64_t(cfg_.embedPort)},
           {"embedEndpoint", cfg_.embedEndpoint},
           {"ossIndexPath", cfg_.ossIndexPath},
       }},
      {"gpus", std::move(jGpus)},
      {"localFiles", std::move(localFiles)},
      {"ossIndex", ossIndexInfoLocked()},
      {"llm", slotStatusLocked("llm", llmSlot_, cfg_.llmPort)},
      {"embed", slotStatusLocked("embed", embedSlot_, cfg_.embedPort)},
      {"presets", std::move(jPresets)},
      {"download",
       json::Object{
           {"running", dl_.running},
           {"done", dl_.done},
           {"cancelled", dl_.cancelled},
           {"presetId", dl_.presetId},
           {"currentFile", dl_.currentFile},
           {"fileIndex", int64_t(dl_.fileIndex)},
           {"fileTotal", int64_t(dl_.fileTotal)},
           {"bytesDownloaded", int64_t(dl_.bytesDownloaded)},
           {"bytesExpected", int64_t(dl_.bytesExpected)},
           {"error", dl_.error},
       }},
  };
}

std::string ModelManager::startSlot(StringRef slotName,
                                    const json::Object *overrides) {
  if (overrides)
    updateConfig(*overrides);

  bool isLlm = (slotName == "llm");
  if (!isLlm && slotName != "embed")
    return "unknown slot (expected 'llm' or 'embed')";

  // Stop existing child in this slot first.
  stopSlot(slotName);

  std::lock_guard<std::mutex> g(mu_);
  std::string bin = resolveLlamaBinLocked();
  if (bin.empty())
    return "llama-server not found (set llama-server path in Models settings or add it to PATH)";

  // Ensure GPU devices are known so multi-GPU "Auto" pins to the largest-VRAM
  // GPU instead of splitting onto a small display card and OOMing.
  probeGpusLocked(false);
  std::string chosenGpuId = cfg_.gpuDevice;
  std::string chosenBackend = "Vulkan";
  if (chosenGpuId.empty() && cachedGpus_.size() > 1) {
    if (const GpuDevice *best = bestGpuLocked()) {
      chosenGpuId = best->id;
      chosenBackend = best->backend;
    }
  } else if (!chosenGpuId.empty()) {
    for (const GpuDevice &gd : cachedGpus_) {
      if (gd.id == chosenGpuId) {
        chosenBackend = gd.backend;
        break;
      }
    }
  }

  std::string modelPath = isLlm ? cfg_.llmModel : cfg_.embedModel;
  if (modelPath.empty() || !sys::fs::exists(modelPath))
    return "GGUF model file not found: '" + modelPath + "'";

  unsigned port = isLlm ? cfg_.llmPort : cfg_.embedPort;
  ManagedSlot &slot = isLlm ? llmSlot_ : embedSlot_;
  slot.lastError.clear();

  std::vector<std::string> args;
  args.push_back(bin);
  args.push_back("-m");
  args.push_back(modelPath);
  args.push_back("--host");
  args.push_back("127.0.0.1");
  args.push_back("--port");
  args.push_back(std::to_string(port));
  args.push_back("-ngl");
  args.push_back("99");

  if (isLlm) {
    if (!cfg_.llmDraft.empty() && sys::fs::exists(cfg_.llmDraft)) {
      args.push_back("-md");
      args.push_back(cfg_.llmDraft);
      args.push_back("--spec-type");
      args.push_back(cfg_.llmSpecType.empty() ? "draft-dflash" : cfg_.llmSpecType);
      args.push_back("-ngld");
      args.push_back("99");
    }
    args.push_back("--ctx-size");
    args.push_back(std::to_string(cfg_.llmCtxSize));
    args.push_back("--parallel");
    args.push_back(std::to_string(cfg_.llmParallel));
    args.push_back("--flash-attn");
    args.push_back("on");
    args.push_back("--reasoning-budget");
    args.push_back(std::to_string(cfg_.llmReasoningBudget));
    args.push_back("--jinja");
  } else {
    args.push_back("--embedding");
    args.push_back("--pooling");
    args.push_back("last");
    args.push_back("--ctx-size");
    args.push_back("16384");
    args.push_back("--batch-size");
    args.push_back("8192");
    args.push_back("--ubatch-size");
    args.push_back("8192");
    args.push_back("--parallel");
    args.push_back("1");
  }

  sys::fs::create_directories(sys::path::parent_path(slot.logPath));

#ifdef _WIN32
  slot.lastError = "managed llama-server launch is currently supported on Linux/macOS";
  return slot.lastError;
#else
  int fd = ::open(slot.logPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    slot.lastError = "failed to open log file " + slot.logPath;
    return slot.lastError;
  }
  pid_t pid = ::fork();
  if (pid < 0) {
    ::close(fd);
    slot.lastError = "fork() failed";
    return slot.lastError;
  }
  if (pid == 0) {
    ::setsid();
    ::dup2(fd, STDOUT_FILENO);
    ::dup2(fd, STDERR_FILENO);
    if (fd > 2)
      ::close(fd);
    if (!chosenGpuId.empty()) {
      const char *envVar = "GGML_VK_VISIBLE_DEVICES";
      if (chosenBackend == "ROCm")
        envVar = "HIP_VISIBLE_DEVICES";
      else if (chosenBackend == "CUDA")
        envVar = "CUDA_VISIBLE_DEVICES";
      ::setenv(envVar, chosenGpuId.c_str(), 1);
    }
    std::vector<char *> cargs;
    cargs.reserve(args.size() + 1);
    for (std::string &a : args)
      cargs.push_back(a.data());
    cargs.push_back(nullptr);
    ::execv(bin.c_str(), cargs.data());
    ::_exit(127);
  }
  ::close(fd);
  slot.pid = static_cast<int64_t>(pid);
  slot.port = port;
  slot.model = modelPath;
  slot.draft = isLlm ? cfg_.llmDraft : "";
  if (!isLlm) {
    cfg_.embedEndpoint = "http://127.0.0.1:" + std::to_string(port) + "/v1";
    saveConfig();
  }
  return {};
#endif
}

void ModelManager::stopSlot(StringRef slotName) {
  int64_t pid = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    ManagedSlot &slot = (slotName == "llm") ? llmSlot_ : embedSlot_;
    pid = slot.pid;
    slot.pid = 0;
  }
  if (pid <= 0)
    return;
#ifndef _WIN32
  ::kill(static_cast<pid_t>(pid), SIGTERM);
  for (int i = 0; i < 20; ++i) {
    int st = 0;
    if (::waitpid(static_cast<pid_t>(pid), &st, WNOHANG) ==
        static_cast<pid_t>(pid))
      return;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  ::kill(static_cast<pid_t>(pid), SIGKILL);
  int st = 0;
  ::waitpid(static_cast<pid_t>(pid), &st, 0);
#endif
}

void ModelManager::stopAll() {
  cancelDownload();
  stopSlot("llm");
  stopSlot("embed");
}

std::string ModelManager::startDownload(StringRef presetId) {
  if (std::getenv("KRAFTWERK_OFFLINE"))
    return "offline (KRAFTWERK_OFFLINE is set): downloads are disabled";

  const ModelPreset *found = nullptr;
  for (const ModelPreset &p : presets())
    if (p.id == presetId)
      found = &p;
  if (!found)
    return "unknown preset: " + presetId.str();

  auto curl = sys::findProgramByName("curl");
  if (!curl)
    return "curl not found on PATH";

  std::vector<std::pair<ModelPresetFile, std::string>> plan;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (dl_.running)
      return "another download is already running";
    for (const ModelPresetFile &f : found->files)
      plan.push_back({f, presetDestPathLocked(f)});
    dl_ = DownloadState{};
    dl_.running = true;
    dl_.presetId = found->id;
    dl_.fileTotal = unsigned(plan.size());
  }

  std::string curlBin = *curl;
  std::string presetCopy = found->id;
  std::thread([this, curlBin, presetCopy, plan]() {
    for (size_t i = 0; i < plan.size(); ++i) {
      const auto &[f, dest] = plan[i];
      {
        std::lock_guard<std::mutex> g(mu_);
        if (dl_.cancelled)
          break;
        dl_.fileIndex = unsigned(i + 1);
        dl_.currentFile = f.filename;
        dl_.bytesDownloaded = 0;
        dl_.bytesExpected = f.approxBytes;
      }
      if (sys::fs::exists(dest)) {
        uint64_t sz = 0;
        sys::fs::file_size(dest, sz);
        std::lock_guard<std::mutex> g(mu_);
        dl_.bytesDownloaded = sz;
        continue;
      }
      sys::fs::create_directories(sys::path::parent_path(dest));
      std::string part = dest + ".part";
      std::string url = "https://huggingface.co/" + f.repo + "/resolve/main/" +
                        f.filename;
#ifdef _WIN32
      {
        std::lock_guard<std::mutex> g(mu_);
        dl_.error = "background download is currently supported on Linux/macOS";
        break;
      }
#else
      pid_t pid = ::fork();
      if (pid < 0) {
        std::lock_guard<std::mutex> g(mu_);
        dl_.error = "fork() failed for curl";
        break;
      }
      if (pid == 0) {
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
          ::dup2(devnull, STDOUT_FILENO);
          ::dup2(devnull, STDERR_FILENO);
          if (devnull > 2)
            ::close(devnull);
        }
        std::vector<std::string> cargs = {
            curlBin, "-sSfL", "--proto", "=https", "--proto-redir", "=https",
            "-C", "-", "-A", "kraftwerk-studio", "-o", part, url,
        };
        std::vector<char *> argv;
        for (std::string &a : cargs)
          argv.push_back(a.data());
        argv.push_back(nullptr);
        ::execv(curlBin.c_str(), argv.data());
        ::_exit(127);
      }
      {
        std::lock_guard<std::mutex> g(mu_);
        dl_.curlPid = static_cast<int64_t>(pid);
      }
      int status = 0;
      for (;;) {
        pid_t r = ::waitpid(pid, &status, WNOHANG);
        uint64_t sz = 0;
        if (!sys::fs::file_size(part, sz)) {
          std::lock_guard<std::mutex> g(mu_);
          dl_.bytesDownloaded = sz;
        }
        if (r == pid)
          break;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
      }
      {
        std::lock_guard<std::mutex> g(mu_);
        dl_.curlPid = 0;
        if (dl_.cancelled) {
          sys::fs::remove(part);
          break;
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
          dl_.error = "curl failed downloading " + f.filename +
                      " (exit " + std::to_string(WEXITSTATUS(status)) + ")";
          break;
        }
      }
      if (std::error_code ec = sys::fs::rename(part, dest)) {
        std::lock_guard<std::mutex> g(mu_);
        dl_.error = "failed saving " + dest + ": " + ec.message();
        break;
      }
#endif
    }

    // Auto-wire downloaded files into config so Start works immediately.
    std::lock_guard<std::mutex> g(mu_);
    if (dl_.error.empty() && !dl_.cancelled) {
      for (const auto &[f, dest] : plan) {
        if (!sys::fs::exists(dest))
          continue;
        if (f.role == "llm") {
          cfg_.llmModel = dest;
          if (plan.size() == 1)
            cfg_.llmDraft.clear();
        } else if (f.role == "draft") {
          cfg_.llmDraft = dest;
        } else if (f.role == "embed") {
          cfg_.embedModel = dest;
        } else if (f.role == "oss_index") {
          cfg_.ossIndexPath = dest;
        }
      }
      saveConfig();
    }
    dl_.running = false;
    dl_.done = true;
  }).detach();

  return {};
}

json::Object ModelManager::downloadJson() const {
  std::lock_guard<std::mutex> g(mu_);
  return json::Object{
      {"running", dl_.running},
      {"done", dl_.done},
      {"cancelled", dl_.cancelled},
      {"presetId", dl_.presetId},
      {"currentFile", dl_.currentFile},
      {"fileIndex", int64_t(dl_.fileIndex)},
      {"fileTotal", int64_t(dl_.fileTotal)},
      {"bytesDownloaded", int64_t(dl_.bytesDownloaded)},
      {"bytesExpected", int64_t(dl_.bytesExpected)},
      {"error", dl_.error},
  };
}

void ModelManager::cancelDownload() {
  int64_t pid = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (!dl_.running)
      return;
    dl_.cancelled = true;
    pid = dl_.curlPid;
  }
#ifndef _WIN32
  if (pid > 0)
    ::kill(static_cast<pid_t>(pid), SIGTERM);
#endif
}

std::string ModelManager::effectiveOssIndexPath() const {
  std::lock_guard<std::mutex> g(mu_);
  return service::resolveOssIndexPath(cfg_.ossIndexPath);
}

std::string ModelManager::effectiveEmbedEndpoint(bool requireReachable) const {
  std::string ep;
  unsigned port = 0;
  {
    std::lock_guard<std::mutex> g(mu_);
    ep = cfg_.embedEndpoint;
    port = embedSlot_.pid > 0 ? embedSlot_.port : cfg_.embedPort;
  }
  if (ep.empty() && port > 0)
    ep = "http://127.0.0.1:" + std::to_string(port) + "/v1";
  if (!requireReachable)
    return ep;
  if (port > 0 && probeHealth(port))
    return "http://127.0.0.1:" + std::to_string(port) + "/v1";
  return {};
}

std::string ModelManager::llmEndpoint() const {
  std::lock_guard<std::mutex> g(mu_);
  unsigned port = llmSlot_.pid > 0 ? llmSlot_.port : cfg_.llmPort;
  return "http://127.0.0.1:" + std::to_string(port) + "/v1";
}
