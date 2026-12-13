//===- Guids.h - Windows GUID detector (binary & string) ---------*- C++ -*-===//
//
// Detects Windows/RFC-4122 GUIDs in native binaries:
//  - 16-byte binary GUID structs referenced by code/data in non-executable
//    segments (with strict RFC 4122 / known-GUID validation to avoid false
//    positives from pointers, strings, or tables).
//  - Textual GUID strings (ASCII & UTF-16LE, with or without braces).
// Resolves well-known Windows COM/Shell/DirectX/WMI/TaskScheduler GUID names
// and attaches code cross-references for Studio navigation.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_GUIDS_H
#define KRAFTWERK_SERVICE_GUIDS_H

#include "kraftwerk/Service/Session.h"

#include <cstdint>
#include <string>
#include <vector>

namespace kraftwerk::service {

struct GuidXref {
  uint64_t from = 0;
  uint64_t funcAddr = 0;
  std::string funcName;
  std::string kind; // "data", "call", "jump"
};

struct DetectedGuid {
  uint64_t addr = 0;
  std::string guid;      ///< lowercase "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
  std::string label;     ///< "GUID0", "GUID1", ... or known Windows name
  std::string knownName; ///< e.g. "IID_IUnknown", empty if unknown
  std::string kind;      ///< "binary" or "string"
  std::vector<GuidXref> xrefs;
};

/// Format 16 raw bytes in Microsoft mixed-endian GUID layout as lowercase
/// "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx".
std::string formatWindowsGuid(const uint8_t bytes[16]);

/// Look up a well-known Windows GUID name (case-insensitive), or "" if unknown.
std::string lookupKnownWindowsGuid(llvm::StringRef guidLower);

/// Scan `session` for referenced binary GUIDs and textual GUID strings,
/// returning them sorted by address with their code xrefs.
std::vector<DetectedGuid> detectGuids(Session &session);

} // namespace kraftwerk::service

#endif
