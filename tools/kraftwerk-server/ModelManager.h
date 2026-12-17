//===- ModelManager.h - Local llama-server & OSS index manager -*- C++ -*-===//
//
// Kraftwerk™ © 2026 Peter Garba
//
// Manages local Model A (naming/agent LLM) and Model B (OSS function embedding)
// llama-server subprocesses, GPU device discovery (`--list-devices`), local
// GGUF & `oss-index.db` discovery, and opt-in Hugging Face preset downloads.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVER_MODEL_MANAGER_H
#define KRAFTWERK_SERVER_MODEL_MANAGER_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace kraftwerk::server {

struct ModelPresetFile {
  std::string repo;
  std::string filename;
  std::string role; // "llm", "draft", "embed", "oss_index"
  uint64_t approxBytes = 0;
};

struct ModelPreset {
  std::string id;
  std::string label;
  std::string description;
  std::string slot; // "llm" or "embed"
  std::vector<ModelPresetFile> files;
};

struct ModelsConfig {
  std::string llamaServerBin;
  std::string modelsDir;
  std::string gpuDevice; // e.g. "" (auto), "0", "1" -> GGML_VK_VISIBLE_DEVICES

  // Model A (Naming & Agent LLM)
  std::string llmModel;
  std::string llmDraft;
  std::string llmSpecType = "draft-dflash";
  unsigned llmPort = 8080;
  unsigned llmCtxSize = 32768;
  unsigned llmParallel = 1;
  int llmReasoningBudget = 0;

  // Model B (OSS Function Embeddings & Index)
  std::string embedModel;
  unsigned embedPort = 8081;
  std::string embedEndpoint; // auto-updated when started, or user-configured
  std::string ossIndexPath;
};

class ModelManager {
public:
  ModelManager();
  ~ModelManager();

  /// Loads ~/.config/kraftwerk/models.json (or initializes defaults).
  void loadConfig();
  void saveConfig() const;

  ModelsConfig getConfig() const;
  void updateConfig(const llvm::json::Object &patch);

  /// Full JSON status for GET /api/models/status.
  llvm::json::Object statusJson(bool refreshGpus = false);

  /// Starts the managed `llama-server` for slot "llm" or "embed".
  /// Returns empty string on success, else an error message.
  std::string startSlot(llvm::StringRef slot,
                        const llvm::json::Object *overrides = nullptr);

  /// Stops the managed `llama-server` for slot "llm" or "embed".
  void stopSlot(llvm::StringRef slot);

  /// Stops all managed child processes (called at shutdown / signal).
  void stopAll();

  /// Opt-in download of a built-in HF preset (respects KRAFTWERK_OFFLINE).
  std::string startDownload(llvm::StringRef presetId);
  llvm::json::Object downloadJson() const;
  void cancelDownload();

  /// Effective OSS index path and active Model B embedding endpoint (empty if
  /// not running/reachable) for automatic use in `/api/cve` and `/api/oss/identify`.
  std::string effectiveOssIndexPath() const;
  std::string effectiveEmbedEndpoint(bool requireReachable = true) const;
  std::string llmEndpoint() const;

  static const std::vector<ModelPreset> &presets();

private:
  struct ManagedSlot {
    int64_t pid = 0; // POSIX pid_t (0 = none)
    unsigned port = 0;
    std::string model;
    std::string draft;
    std::string logPath;
    std::string lastError;
  };

  struct DownloadState {
    bool running = false;
    bool done = false;
    bool cancelled = false;
    std::string presetId;
    std::string currentFile;
    unsigned fileIndex = 0;
    unsigned fileTotal = 0;
    uint64_t bytesDownloaded = 0;
    uint64_t bytesExpected = 0;
    std::string error;
    int64_t curlPid = 0;
  };

  struct GpuDevice {
    std::string backend; // "Vulkan", "ROCm", "CUDA"
    std::string id;      // "0", "1", ...
    std::string label;   // full --list-devices line
    uint64_t totalMiB = 0;
    uint64_t freeMiB = 0;
  };

  std::string resolveLlamaBinLocked() const;
  std::vector<llvm::json::Object> probeGpusLocked(bool force);
  const GpuDevice *bestGpuLocked() const;
  bool isPidAlive(int64_t pid) const;
  void reapIfDeadLocked(ManagedSlot &slot);
  static bool probeHealth(unsigned port, std::string *statusOut = nullptr);
  static std::string readLogTail(llvm::StringRef path, size_t maxBytes = 6000);
  llvm::json::Object slotStatusLocked(const char *name, ManagedSlot &slot,
                                      unsigned cfgPort);
  llvm::json::Object ossIndexInfoLocked() const;
  std::string presetDestPathLocked(const ModelPresetFile &f) const;

  mutable std::mutex mu_;
  ModelsConfig cfg_;
  ManagedSlot llmSlot_;
  ManagedSlot embedSlot_;
  bool gpusProbed_ = false;
  std::vector<GpuDevice> cachedGpus_;
  DownloadState dl_;
};

} // namespace kraftwerk::server

#endif // KRAFTWERK_SERVER_MODEL_MANAGER_H
