//===- Guids.cpp - Windows GUID detector (binary & string) -------*- C++ -*-===//

#include "kraftwerk/Service/Guids.h"
#include "kraftwerk/Support/BinaryImage.h"

#include "llvm/Support/Endian.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <set>
#include <unordered_map>

namespace kraftwerk::service {

std::string formatWindowsGuid(const uint8_t b[16]) {
  uint32_t d1 = llvm::support::endian::read32le(b);
  uint16_t d2 = llvm::support::endian::read16le(b + 4);
  uint16_t d3 = llvm::support::endian::read16le(b + 6);
  char buf[40];
  std::snprintf(buf, sizeof(buf),
                "%08x-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                d1, d2, d3, b[8], b[9], b[10], b[11], b[12], b[13], b[14],
                b[15]);
  return buf;
}

std::string lookupKnownWindowsGuid(llvm::StringRef guidLower) {
  static const std::unordered_map<std::string, const char *> kKnown = {
      // Core COM / OLE
      {"00000000-0000-0000-c000-000000000046", "IID_IUnknown"},
      {"00000001-0000-0000-c000-000000000046", "IID_IClassFactory"},
      {"00020400-0000-0000-c000-000000000046", "IID_IDispatch"},
      {"0000000c-0000-0000-c000-000000000046", "IID_IStream"},
      {"0000000b-0000-0000-c000-000000000046", "IID_IStorage"},
      {"0000010b-0000-0000-c000-000000000046", "IID_IPersistFile"},
      {"0000010c-0000-0000-c000-000000000046", "IID_IPersist"},
      {"00000109-0000-0000-c000-000000000046", "IID_IPersistStream"},
      {"00021401-0000-0000-c000-000000000046", "CLSID_ShellLink"},
      {"000214ee-0000-0000-c000-000000000046", "IID_IShellLinkA"},
      {"000214f9-0000-0000-c000-000000000046", "IID_IShellLinkW"},
      {"000214e6-0000-0000-c000-000000000046", "IID_IShellFolder"},
      {"43826d1e-e718-42ee-bc55-a1e261c37bfe", "IID_IShellItem"},
      // WMI
      {"4590f811-1d3a-11d0-891f-00aa004b2e24", "CLSID_WbemLocator"},
      {"dc12a687-737f-11cf-884d-00aa004b2e24", "IID_IWbemLocator"},
      {"9556dc99-828c-11cf-a37e-00aa003240c7", "IID_IWbemServices"},
      // Task Scheduler
      {"0f87369f-a4e5-4cfc-bd3e-73e6154572dd", "CLSID_TaskScheduler"},
      {"2faba4c7-4da9-4013-9697-20cc3fd40f85", "IID_ITaskService"},
      // Known Folders
      {"b4bfcc3a-db2c-424c-b029-7fe99a87c641", "FOLDERID_Desktop"},
      {"fdd39ad0-238f-46af-adb4-6c85480369c7", "FOLDERID_Documents"},
      {"374de290-123f-4565-9164-39c4925e467b", "FOLDERID_Downloads"},
      {"3eb685db-65f9-4cf6-a03a-e3ef65729f3d", "FOLDERID_RoamingAppData"},
      {"f1b32785-6fba-4fcf-9d55-7b8e7f157091", "FOLDERID_LocalAppData"},
      {"62ab5d82-fdc1-4dc3-a9dd-070d1d495d97", "FOLDERID_ProgramData"},
      {"905e63b6-c1bf-494e-b29c-65b732d3d21a", "FOLDERID_ProgramFiles"},
      {"7c5a40ef-a0fb-4bfc-874a-c0f2e0b9fa8e", "FOLDERID_ProgramFilesX86"},
      {"1ac14e77-02e7-4e5d-b744-2eb1ae5198b7", "FOLDERID_System"},
      {"f38bf404-1d43-42f2-9305-67de0b28fc23", "FOLDERID_Windows"},
      {"5e6c858f-0e22-4760-9afe-ea3317b67173", "FOLDERID_Profile"},
      // DirectX / DXGI
      {"db6f6ddb-ac77-4e88-8253-819df9bbf140", "IID_ID3D11Device"},
      {"7b7166ec-21c7-44ae-b21a-c9ae321ae369", "IID_IDXGIFactory"},
      {"770aae78-f26f-4dba-a829-253c83d1b387", "IID_IDXGIFactory1"},
      {"50c83a1c-e072-4c48-87b0-3630fa36a6d0", "IID_IDXGIFactory2"},
      {"1bc6ea02-ef36-464f-bf0c-21ca39e5168a", "IID_IDXGIFactory4"},
      {"189819f1-1db6-4b57-be54-1821339b85f7", "IID_ID3D12Device"},
      // Networking / BITS / WinHTTP / Firewall
      {"4991d34b-80a1-4291-83b6-3328366b9097", "CLSID_BackgroundCopyManager"},
      {"5ce34c0d-0dc9-4c1f-897c-daa1b78cee7c", "IID_IBackgroundCopyManager"},
      {"e2b3c97f-6ae1-41ac-817a-f6f92166d7dd", "CLSID_NetFwPolicy2"},
      {"98325047-c671-4174-8d81-defcd3f03186", "IID_INetFwPolicy2"},
      // Cryptography / WinTrust
      {"00aac56b-cd44-11d0-8cc2-00c04fc295ee", "WINTRUST_ACTION_GENERIC_VERIFY_V2"},
      // Audio / WASAPI
      {"bcde0395-e52f-467c-8e3d-c4579291692e", "CLSID_MMDeviceEnumerator"},
      {"a95664d2-9614-4f35-a746-de8db63617e6", "IID_IMMDeviceEnumerator"},
  };
  auto it = kKnown.find(guidLower.str());
  return it == kKnown.end() ? "" : it->second;
}

namespace {

bool isHexChar(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
         (c >= 'A' && c <= 'F');
}

/// Extract a canonical lowercase GUID from a string if it contains an
/// 8-4-4-4-12 hex pattern (standalone, braced `{...}`, or inside a path).
/// Returns the byte offset of the GUID (or its leading '{') within `text`.
bool extractStringGuid(llvm::StringRef text, std::string &outGuid,
                       size_t &outStart) {
  if (text.size() < 36)
    return false;
  for (size_t start = 0; start + 36 <= text.size(); ++start) {
    if (start > 0 && isHexChar(text[start - 1]))
      continue;
    if (start + 36 < text.size() && isHexChar(text[start + 36]))
      continue;
    llvm::StringRef s = text.slice(start, start + 36);
    if (s[8] != '-' || s[13] != '-' || s[18] != '-' || s[23] != '-')
      continue;
    bool ok = true;
    outGuid.resize(36);
    for (size_t i = 0; i < 36; ++i) {
      if (i == 8 || i == 13 || i == 18 || i == 23) {
        outGuid[i] = '-';
        continue;
      }
      if (!isHexChar(s[i])) {
        ok = false;
        break;
      }
      outGuid[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    if (ok) {
      outStart = (start > 0 && text[start - 1] == '{') ? (start - 1) : start;
      return true;
    }
  }
  return false;
}

bool isDataSegment(const BinaryImage::Segment &seg) {
  if (seg.executable || seg.bytes.empty())
    return false;
  if (seg.name == ".reloc" || seg.name == ".pdata" || seg.name == ".rsrc")
    return false;
  return true;
}

bool isLikelyImagePointer(const BinaryImage &img, uint64_t val) {
  if (val < 0x10000)
    return false;
  for (const auto &seg : img.segments()) {
    if (val >= seg.addr && val < seg.addr + seg.bytes.size())
      return true;
  }
  return false;
}

/// Strict heuristic for a 16-byte binary Windows GUID at a code-referenced address.
bool looksLikeBinaryGuid(const BinaryImage &img, const uint8_t b[16],
                         const std::string &formatted,
                         std::string &knownNameOut) {
  knownNameOut = lookupKnownWindowsGuid(formatted);
  if (!knownNameOut.empty())
    return true;

  // Reject all-zero or all-0xFF
  bool allZero = true, allFF = true;
  uint8_t seen[256] = {};
  unsigned distinct = 0;
  unsigned printableAscii = 0;
  for (int i = 0; i < 16; ++i) {
    if (b[i] != 0) allZero = false;
    if (b[i] != 0xFF) allFF = false;
    if (!seen[b[i]]) {
      seen[b[i]] = 1;
      ++distinct;
    }
    if ((b[i] >= 0x20 && b[i] <= 0x7E) || b[i] == 0)
      ++printableAscii;
  }
  if (allZero || allFF)
    return false;
  // Reject strings / short ASCII tables
  if (printableAscii >= 14)
    return false;
  // Require reasonable byte diversity
  if (distinct < 8)
    return false;

  // Reject pointer pairs (e.g. vtables, struct descriptors, pointer arrays)
  uint64_t q0 = llvm::support::endian::read64le(b);
  uint64_t q1 = llvm::support::endian::read64le(b + 8);
  if (isLikelyImagePointer(img, q0) || isLikelyImagePointer(img, q1))
    return false;

  // Check RFC 4122 version (1..8) and variant (10xxxxxx = 0x80..0xBF)
  uint16_t d3 = llvm::support::endian::read16le(b + 6);
  uint8_t ver = static_cast<uint8_t>((d3 >> 12) & 0x0Fu);
  uint8_t var = b[8];
  if (ver >= 1 && ver <= 8 && (var & 0xC0u) == 0x80u)
    return true;

  return false;
}

const char *xrefKindName(XrefKind k) {
  switch (k) {
  case XrefKind::Call: return "call";
  case XrefKind::Jump: return "jump";
  case XrefKind::Data: return "data";
  }
  return "data";
}

} // namespace

std::vector<DetectedGuid> detectGuids(Session &session) {
  std::vector<DetectedGuid> results;
  auto img = session.image();
  if (!img)
    return results;

  session.prepareXrefs();
  session.prepareStrings();

  // Build map of function names for annotating xrefs
  std::unordered_map<uint64_t, std::string> funcNames;
  for (const auto &f : session.functions())
    funcNames[f.addr] = f.name;
  for (const auto &[a, n] : session.names())
    funcNames[a] = n;

  auto convertXrefs = [&](const std::vector<Xref> &raw) {
    std::vector<GuidXref> out;
    out.reserve(raw.size());
    for (const auto &x : raw) {
      GuidXref gx;
      gx.from = x.from;
      gx.funcAddr = x.function;
      gx.kind = xrefKindName(x.kind);
      if (x.function != 0) {
        auto it = funcNames.find(x.function);
        gx.funcName = it != funcNames.end() ? it->second : "";
      }
      out.push_back(std::move(gx));
    }
    return out;
  };

  std::set<uint64_t> seenAddrs;

  // 1. Textual GUID strings (ASCII & UTF-16LE)
  for (const auto &s : session.strings()) {
    std::string g;
    size_t matchOff = 0;
    if (!extractStringGuid(s.text, g, matchOff))
      continue;
    uint64_t gAddr = s.addr;
    auto xrefs = session.xrefsTo(gAddr);
    if (xrefs.empty() && matchOff > 0) {
      uint64_t subAddr = s.addr + matchOff * (s.wide ? 2 : 1);
      auto subXrefs = session.xrefsTo(subAddr);
      if (!subXrefs.empty()) {
        gAddr = subAddr;
        xrefs = std::move(subXrefs);
      }
    }
    seenAddrs.insert(gAddr);
    DetectedGuid dg;
    dg.addr = gAddr;
    dg.guid = g;
    dg.knownName = lookupKnownWindowsGuid(g);
    dg.kind = "string";
    dg.xrefs = convertXrefs(xrefs);
    results.push_back(std::move(dg));
  }

  // 2. Binary 16-byte GUID structs referenced from code/data
  auto targets = session.dataXrefTargets();
  for (const auto &[addr, xrefs] : targets) {
    if (seenAddrs.count(addr))
      continue;
    if ((addr & 3u) != 0)
      continue;
    // Skip addresses that are already known strings
    if (session.stringAt(addr, /*wait=*/false))
      continue;
    // Must be in a readable non-executable data segment with >= 16 bytes
    const uint8_t *ptr = nullptr;
    for (const auto &seg : img->segments()) {
      if (!isDataSegment(seg))
        continue;
      if (addr >= seg.addr && addr + 16 <= seg.addr + seg.bytes.size()) {
        ptr = seg.bytes.data() + (addr - seg.addr);
        break;
      }
    }
    if (!ptr)
      continue;

    std::string formatted = formatWindowsGuid(ptr);
    std::string known;
    if (!looksLikeBinaryGuid(*img, ptr, formatted, known))
      continue;

    // Require at least one code xref (from a function) unless it's a known GUID
    bool hasCodeXref = false;
    for (const auto &x : xrefs) {
      if (x.function != 0) {
        hasCodeXref = true;
        break;
      }
    }
    if (!hasCodeXref && known.empty())
      continue;

    seenAddrs.insert(addr);
    DetectedGuid dg;
    dg.addr = addr;
    dg.guid = std::move(formatted);
    dg.knownName = std::move(known);
    dg.kind = "binary";
    dg.xrefs = convertXrefs(xrefs);
    results.push_back(std::move(dg));
  }

  std::sort(results.begin(), results.end(),
            [](const DetectedGuid &a, const DetectedGuid &b) {
              return a.addr < b.addr;
            });

  unsigned idx = 0;
  for (auto &dg : results) {
    dg.label = dg.knownName.empty() ? ("GUID" + std::to_string(idx++))
                                    : dg.knownName;
  }

  return results;
}

} // namespace kraftwerk::service
