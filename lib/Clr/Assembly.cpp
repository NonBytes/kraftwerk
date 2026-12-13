//===- Assembly.cpp - ECMA-335 PE/CLI & metadata reader ----------*- C++ -*-===//

#include "kraftwerk/Clr/Assembly.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"

#include <zlib.h>

#include <algorithm>
#include <cstring>

namespace kraftwerk::clr {

namespace {

uint16_t rd16(llvm::ArrayRef<uint8_t> b, size_t off) {
  if (off + 2 > b.size())
    return 0;
  return llvm::support::endian::read16le(b.data() + off);
}

uint32_t rd32(llvm::ArrayRef<uint8_t> b, size_t off) {
  if (off + 4 > b.size())
    return 0;
  return llvm::support::endian::read32le(b.data() + off);
}

uint64_t rd64(llvm::ArrayRef<uint8_t> b, size_t off) {
  if (off + 8 > b.size())
    return 0;
  return llvm::support::endian::read64le(b.data() + off);
}

/// Convert UTF-16LE bytes to UTF-8.
std::string utf16LeToUtf8(llvm::ArrayRef<uint8_t> bytes) {
  std::string out;
  out.reserve(bytes.size() / 2);
  for (size_t i = 0; i + 1 < bytes.size(); i += 2) {
    uint32_t cp = rd16(bytes, i);
    // Surrogate pair
    if (cp >= 0xD800 && cp <= 0xDBFF && i + 3 < bytes.size()) {
      uint32_t lo = rd16(bytes, i + 2);
      if (lo >= 0xDC00 && lo <= 0xDFFF) {
        cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
        i += 2;
      }
    }
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
      out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  return out;
}

/// Decompress raw deflate (windowBits = -15) or zlib stream.
bool inflateBytes(llvm::ArrayRef<uint8_t> in, size_t expectedSize,
                  bool rawDeflate, std::vector<uint8_t> &out) {
  if (expectedSize > 256u * 1024u * 1024u)
    return false;
  out.resize(expectedSize);
  z_stream zs{};
  zs.next_in = const_cast<Bytef *>(in.data());
  zs.avail_in = static_cast<uInt>(in.size());
  zs.next_out = out.data();
  zs.avail_out = static_cast<uInt>(out.size());
  if (inflateInit2(&zs, rawDeflate ? -MAX_WBITS : MAX_WBITS) != Z_OK)
    return false;
  int rc = inflate(&zs, Z_FINISH);
  inflateEnd(&zs);
  if (rc != Z_STREAM_END && rc != Z_OK)
    return false;
  out.resize(zs.total_out);
  return true;
}

/// .NET single-file bundle signature (32 bytes, SHA-256 of ".net core bundle").
constexpr uint8_t kBundleSignature[32] = {
    0x8b, 0x12, 0x02, 0xb9, 0x6a, 0x61, 0x20, 0x38,
    0x72, 0x7b, 0x93, 0x02, 0x14, 0xd7, 0xa0, 0x32,
    0x13, 0xf5, 0xb9, 0xe6, 0xef, 0xae, 0x33, 0x18,
    0xee, 0x3b, 0x2d, 0xce, 0x24, 0xb3, 0x6a, 0xae};

/// Read 7-bit encoded string length (BinaryReader.ReadString format).
bool read7BitString(llvm::ArrayRef<uint8_t> b, size_t &pos, std::string &out) {
  uint32_t len = 0;
  unsigned shift = 0;
  while (pos < b.size() && shift < 35) {
    uint8_t c = b[pos++];
    len |= static_cast<uint32_t>(c & 0x7Fu) << shift;
    if ((c & 0x80u) == 0)
      break;
    shift += 7;
  }
  if (pos + len > b.size())
    return false;
  out.assign(reinterpret_cast<const char *>(b.data() + pos), len);
  pos += len;
  return true;
}

/// Coded index definitions (ECMA-335 II.24.2.6).
struct CodedIndexDef {
  uint8_t tagBits;
  uint8_t numTables;
  TableId tables[32];
};

constexpr CodedIndexDef kTypeDefOrRef = {
    2, 3, {TableId::TypeDef, TableId::TypeRef, TableId::TypeSpec}};
constexpr CodedIndexDef kHasConstant = {
    2, 3, {TableId::Field, TableId::Param, TableId::Property}};
constexpr CodedIndexDef kHasCustomAttribute = {
    5, 22, {TableId::MethodDef, TableId::Field, TableId::TypeRef,
            TableId::TypeDef, TableId::Param, TableId::InterfaceImpl,
            TableId::MemberRef, TableId::Module, TableId::DeclSecurity,
            TableId::Property, TableId::Event, TableId::StandAloneSig,
            TableId::ModuleRef, TableId::TypeSpec, TableId::Assembly,
            TableId::AssemblyRef, TableId::File, TableId::ExportedType,
            TableId::ManifestResource, TableId::GenericParam,
            TableId::GenericParamConstraint, TableId::MethodSpec}};
constexpr CodedIndexDef kHasFieldMarshal = {
    1, 2, {TableId::Field, TableId::Param}};
constexpr CodedIndexDef kHasDeclSecurity = {
    2, 3, {TableId::TypeDef, TableId::MethodDef, TableId::Assembly}};
constexpr CodedIndexDef kMemberRefParent = {
    3, 5, {TableId::TypeDef, TableId::TypeRef, TableId::ModuleRef,
           TableId::MethodDef, TableId::TypeSpec}};
constexpr CodedIndexDef kHasSemantics = {
    1, 2, {TableId::Event, TableId::Property}};
constexpr CodedIndexDef kMethodDefOrRef = {
    1, 2, {TableId::MethodDef, TableId::MemberRef}};
constexpr CodedIndexDef kMemberForwarded = {
    1, 2, {TableId::Field, TableId::MethodDef}};
constexpr CodedIndexDef kImplementation = {
    2, 3, {TableId::File, TableId::AssemblyRef, TableId::ExportedType}};
constexpr CodedIndexDef kCustomAttributeType = {
    3, 5, {TableId::MaxTable, TableId::MaxTable, TableId::MethodDef,
           TableId::MemberRef, TableId::MaxTable}};
constexpr CodedIndexDef kResolutionScope = {
    2, 4, {TableId::Module, TableId::ModuleRef, TableId::AssemblyRef,
           TableId::TypeRef}};
constexpr CodedIndexDef kTypeOrMethodDef = {
    1, 2, {TableId::TypeDef, TableId::MethodDef}};
constexpr CodedIndexDef kHasCustomDebugInformation = {
    5, 27, {TableId::MethodDef, TableId::Field, TableId::TypeRef,
            TableId::TypeDef, TableId::Param, TableId::InterfaceImpl,
            TableId::MemberRef, TableId::Module, TableId::DeclSecurity,
            TableId::Property, TableId::Event, TableId::StandAloneSig,
            TableId::ModuleRef, TableId::TypeSpec, TableId::Assembly,
            TableId::AssemblyRef, TableId::File, TableId::ExportedType,
            TableId::ManifestResource, TableId::GenericParam,
            TableId::GenericParamConstraint, TableId::MethodSpec,
            TableId::Document, TableId::LocalScope, TableId::LocalVariable,
            TableId::LocalConstant, TableId::ImportScope}};

struct TableCursor {
  llvm::ArrayRef<uint8_t> data;
  size_t pos = 0;
  uint32_t rowCounts[64] = {};
  bool bigStrings = false;
  bool bigGuid = false;
  bool bigBlob = false;

  uint8_t u8() { return pos < data.size() ? data[pos++] : 0; }
  uint16_t u16() {
    if (pos + 2 > data.size()) {
      pos = data.size();
      return 0;
    }
    uint16_t v = rd16(data, pos);
    pos += 2;
    return v;
  }
  uint32_t u32() {
    if (pos + 4 > data.size()) {
      pos = data.size();
      return 0;
    }
    uint32_t v = rd32(data, pos);
    pos += 4;
    return v;
  }
  uint32_t strIdx() { return bigStrings ? u32() : u16(); }
  uint32_t guidIdx() { return bigGuid ? u32() : u16(); }
  uint32_t blobIdx() { return bigBlob ? u32() : u16(); }

  uint32_t simpleIdx(TableId tid) {
    uint32_t cnt = rowCounts[static_cast<uint8_t>(tid)];
    return cnt >= 0x10000u ? u32() : u16();
  }

  uint32_t codedIdxRaw(const CodedIndexDef &def) {
    uint32_t maxRows = 0;
    for (uint8_t i = 0; i < def.numTables; ++i) {
      if (def.tables[i] != TableId::MaxTable)
        maxRows = std::max(maxRows, rowCounts[static_cast<uint8_t>(def.tables[i])]);
    }
    uint32_t limit = 1u << (16 - def.tagBits);
    return maxRows >= limit ? u32() : u16();
  }

  uint32_t codedIdx(const CodedIndexDef &def) {
    uint32_t raw = codedIdxRaw(def);
    if (raw == 0)
      return 0;
    uint32_t tag = raw & ((1u << def.tagBits) - 1u);
    uint32_t rid = raw >> def.tagBits;
    if (tag >= def.numTables || def.tables[tag] == TableId::MaxTable)
      return 0;
    return makeToken(def.tables[tag], rid);
  }
};

} // namespace

//===--- Single-file bundle detection & extraction ------------------------===//

bool Assembly::parseSingleFileBundle(llvm::ArrayRef<uint8_t> bytes,
                                     std::vector<BundleEntry> &outEntries) {
  outEntries.clear();
  if (bytes.size() < 64)
    return false;
  // Search for the 32-byte bundle signature.
  const uint8_t *found = std::search(bytes.begin(), bytes.end(),
                                     std::begin(kBundleSignature),
                                     std::end(kBundleSignature));
  if (found == bytes.end())
    return false;
  size_t sigOff = static_cast<size_t>(found - bytes.begin());
  if (sigOff < 8)
    return false;
  uint64_t headerOffset = rd64(bytes, sigOff - 8);
  if (headerOffset == 0 || headerOffset + 12 > bytes.size())
    return false;

  size_t pos = static_cast<size_t>(headerOffset);
  uint32_t majorVer = rd32(bytes, pos);
  pos += 4;
  uint32_t minorVer = rd32(bytes, pos);
  pos += 4;
  (void)minorVer;
  if (majorVer < 1 || majorVer > 10)
    return false;
  uint32_t fileCount = rd32(bytes, pos);
  pos += 4;
  if (fileCount == 0 || fileCount > 100000)
    return false;

  std::string bundleId;
  if (!read7BitString(bytes, pos, bundleId))
    return false;

  if (majorVer >= 2) {
    // v2+ header has depsJson (offset,size), runtimeConfigJson (offset,size), flags (uint64)
    if (pos + 40 > bytes.size())
      return false;
    pos += 40;
  }

  outEntries.reserve(fileCount);
  for (uint32_t i = 0; i < fileCount; ++i) {
    BundleEntry e;
    if (pos + 16 > bytes.size())
      return false;
    e.offset = rd64(bytes, pos);
    pos += 8;
    e.size = rd64(bytes, pos);
    pos += 8;
    if (majorVer >= 6) {
      if (pos + 8 > bytes.size())
        return false;
      e.compressedSize = rd64(bytes, pos);
      pos += 8;
    }
    if (pos >= bytes.size())
      return false;
    e.type = bytes[pos++];
    if (!read7BitString(bytes, pos, e.relativePath))
      return false;
    outEntries.push_back(std::move(e));
  }
  return !outEntries.empty();
}

llvm::Expected<std::vector<uint8_t>>
Assembly::extractBundleEntry(llvm::ArrayRef<uint8_t> bundleBytes,
                             const BundleEntry &entry) {
  uint64_t rawLen = entry.compressedSize > 0 ? entry.compressedSize : entry.size;
  if (entry.offset > bundleBytes.size() ||
      rawLen > bundleBytes.size() - entry.offset)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "bundle entry out of bounds: " +
                                       entry.relativePath);
  llvm::ArrayRef<uint8_t> slice(bundleBytes.data() + entry.offset,
                                static_cast<size_t>(rawLen));
  if (entry.compressedSize == 0)
    return std::vector<uint8_t>(slice.begin(), slice.end());

  std::vector<uint8_t> out;
  if (!inflateBytes(slice, static_cast<size_t>(entry.size),
                    /*rawDeflate=*/false, out) &&
      !inflateBytes(slice, static_cast<size_t>(entry.size),
                    /*rawDeflate=*/true, out))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "failed to decompress bundle entry: " +
                                       entry.relativePath);
  return out;
}

//===--- Fast detection & open --------------------------------------------===//

static bool hasCliHeader(llvm::ArrayRef<uint8_t> b) {
  if (b.size() < 0x40 || b[0] != 'M' || b[1] != 'Z')
    return false;
  uint32_t peOff = rd32(b, 0x3C);
  if (peOff + 0x18 > b.size())
    return false;
  if (b[peOff] != 'P' || b[peOff + 1] != 'E' || b[peOff + 2] != 0 ||
      b[peOff + 3] != 0)
    return false;
  uint16_t optSize = rd16(b, peOff + 20);
  size_t optOff = peOff + 24;
  if (optOff + optSize > b.size() || optSize < 0x70)
    return false;
  uint16_t magic = rd16(b, optOff);
  size_t ddOff = 0;
  uint32_t numDD = 0;
  if (magic == 0x10B) { // PE32
    if (optSize < 0x60 + 15 * 8)
      return false;
    numDD = rd32(b, optOff + 0x5C);
    ddOff = optOff + 0x60;
  } else if (magic == 0x20B) { // PE32+
    if (optSize < 0x70 + 15 * 8)
      return false;
    numDD = rd32(b, optOff + 0x6C);
    ddOff = optOff + 0x70;
  } else {
    return false;
  }
  if (numDD <= 14)
    return false;
  uint32_t cliRva = rd32(b, ddOff + 14 * 8);
  uint32_t cliSize = rd32(b, ddOff + 14 * 8 + 4);
  return cliRva != 0 && cliSize >= 0x48;
}

bool Assembly::looksLikeDotNet(llvm::StringRef path) {
  auto bufOrErr = llvm::MemoryBuffer::getFile(path);
  if (!bufOrErr)
    return false;
  llvm::ArrayRef<uint8_t> bytes(
      reinterpret_cast<const uint8_t *>((*bufOrErr)->getBufferStart()),
      (*bufOrErr)->getBufferSize());
  if (hasCliHeader(bytes))
    return true;
  std::vector<BundleEntry> entries;
  return parseSingleFileBundle(bytes, entries);
}

llvm::Expected<std::unique_ptr<Assembly>> Assembly::open(llvm::StringRef path) {
  auto bufOrErr = llvm::MemoryBuffer::getFile(path);
  if (!bufOrErr)
    return llvm::createStringError(bufOrErr.getError(),
                                   "cannot open assembly: " + path);
  const auto &buf = *bufOrErr;
  std::vector<uint8_t> bytes(
      reinterpret_cast<const uint8_t *>(buf->getBufferStart()),
      reinterpret_cast<const uint8_t *>(buf->getBufferEnd()));

  std::vector<BundleEntry> bundle;
  if (!hasCliHeader(bytes) && parseSingleFileBundle(bytes, bundle)) {
    // Pick the entry assembly matching the host stem, or the first .dll entry.
    std::string stem = llvm::sys::path::stem(path).str();
    const BundleEntry *chosen = nullptr;
    for (const auto &e : bundle) {
      if (e.type == 1 &&
          llvm::StringRef(e.relativePath).equals_insensitive(stem + ".dll")) {
        chosen = &e;
        break;
      }
    }
    if (!chosen) {
      for (const auto &e : bundle) {
        if (e.type == 1 && llvm::StringRef(e.relativePath).ends_with_insensitive(".dll")) {
          chosen = &e;
          break;
        }
      }
    }
    if (!chosen)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "single-file bundle contains no managed assembly");
    auto extracted = extractBundleEntry(bytes, *chosen);
    if (!extracted)
      return extracted.takeError();
    auto asmOrErr = parse(std::move(*extracted),
                          (path + "!" + chosen->relativePath).str());
    if (!asmOrErr)
      return asmOrErr;
    (*asmOrErr)->bundleFiles = std::move(bundle);
    return asmOrErr;
  }

  auto asmOrErr = parse(std::move(bytes), path.str());
  if (!asmOrErr)
    return asmOrErr;

  // Try loading a companion Portable PDB (<stem>.pdb) if no embedded PDB was loaded.
  if ((*asmOrErr)->methodDebugMap.empty()) {
    llvm::SmallString<256> pdbPath(path);
    llvm::sys::path::replace_extension(pdbPath, ".pdb");
    if (auto pdbBuf = llvm::MemoryBuffer::getFile(pdbPath)) {
      llvm::ArrayRef<uint8_t> pdbBytes(
          reinterpret_cast<const uint8_t *>((*pdbBuf)->getBufferStart()),
          (*pdbBuf)->getBufferSize());
      (*asmOrErr)->loadPortablePdb(pdbBytes);
    }
  }
  return asmOrErr;
}

llvm::Expected<std::unique_ptr<Assembly>>
Assembly::parse(std::vector<uint8_t> bytes, std::string sourceName) {
  std::unique_ptr<Assembly> a(new Assembly());
  a->path = std::move(sourceName);
  a->fileBytes = std::move(bytes);
  if (auto err = a->parsePE())
    return std::move(err);
  if (auto err = a->parseMetadata())
    return std::move(err);
  a->postProcessTables();
  a->tryLoadEmbeddedPdb();
  return std::move(a);
}

//===--- PE & CLI header parsing ------------------------------------------===//

std::optional<uint32_t> Assembly::rvaToFileOffset(uint32_t rva) const {
  for (const auto &s : peSections) {
    uint32_t span = std::max(s.virtualSize, s.rawSize);
    if (rva >= s.virtualAddress && rva < s.virtualAddress + span) {
      uint32_t delta = rva - s.virtualAddress;
      if (delta < s.rawSize && s.rawPointer + delta < fileBytes.size())
        return s.rawPointer + delta;
    }
  }
  // Fallback for headers/unmapped RVAs directly within file
  if (rva < fileBytes.size() && peSections.empty())
    return rva;
  return std::nullopt;
}

llvm::ArrayRef<uint8_t> Assembly::sliceAtRva(uint32_t rva, size_t maxLen) const {
  auto off = rvaToFileOffset(rva);
  if (!off || *off >= fileBytes.size())
    return {};
  size_t avail = fileBytes.size() - *off;
  return llvm::ArrayRef<uint8_t>(fileBytes.data() + *off,
                                 std::min(avail, maxLen));
}

llvm::Error Assembly::parsePE() {
  llvm::ArrayRef<uint8_t> b = fileBytes;
  if (b.size() < 0x40 || b[0] != 'M' || b[1] != 'Z')
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "not a PE file (missing MZ)");
  uint32_t peOff = rd32(b, 0x3C);
  if (peOff + 24 > b.size() || b[peOff] != 'P' || b[peOff + 1] != 'E' ||
      b[peOff + 2] != 0 || b[peOff + 3] != 0)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid PE signature");

  uint16_t numSections = rd16(b, peOff + 6);
  uint16_t optSize = rd16(b, peOff + 20);
  size_t optOff = peOff + 24;
  if (optOff + optSize > b.size())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "PE optional header truncated");

  uint16_t magic = rd16(b, optOff);
  size_t ddOff = 0;
  uint32_t numDD = 0;
  if (magic == 0x10B) {
    pe32Plus = false;
    numDD = rd32(b, optOff + 0x5C);
    ddOff = optOff + 0x60;
  } else if (magic == 0x20B) {
    pe32Plus = true;
    numDD = rd32(b, optOff + 0x6C);
    ddOff = optOff + 0x70;
  } else {
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "unknown PE optional header magic");
  }

  // Parse sections
  size_t secOff = optOff + optSize;
  peSections.reserve(numSections);
  for (uint16_t i = 0; i < numSections; ++i) {
    if (secOff + 40 > b.size())
      break;
    PeSection s;
    char nameBuf[9] = {};
    std::memcpy(nameBuf, b.data() + secOff, 8);
    s.name = nameBuf;
    s.virtualSize = rd32(b, secOff + 8);
    s.virtualAddress = rd32(b, secOff + 12);
    s.rawSize = rd32(b, secOff + 16);
    s.rawPointer = rd32(b, secOff + 20);
    s.characteristics = rd32(b, secOff + 36);
    peSections.push_back(std::move(s));
    secOff += 40;
  }

  // Debug directory (index 6)
  if (numDD > 6 && ddOff + 7 * 8 <= optOff + optSize) {
    debugDirRva = rd32(b, ddOff + 6 * 8);
    debugDirSize = rd32(b, ddOff + 6 * 8 + 4);
  }

  // CLI header (index 14)
  if (numDD <= 14 || ddOff + 15 * 8 > optOff + optSize)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "PE has no CLI header directory");
  uint32_t cliRva = rd32(b, ddOff + 14 * 8);
  uint32_t cliSize = rd32(b, ddOff + 14 * 8 + 4);
  if (cliRva == 0 || cliSize < 0x48)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "PE is not a .NET assembly (empty CLI header)");

  auto cliSlice = sliceAtRva(cliRva, 0x48);
  if (cliSlice.size() < 0x48)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "CLI header out of bounds");

  cliHeader.cb = rd32(cliSlice, 0);
  cliHeader.majorRuntimeVersion = rd16(cliSlice, 4);
  cliHeader.minorRuntimeVersion = rd16(cliSlice, 6);
  cliHeader.metadataRva = rd32(cliSlice, 8);
  cliHeader.metadataSize = rd32(cliSlice, 12);
  cliHeader.flags = rd32(cliSlice, 16);
  cliHeader.entryPointToken = rd32(cliSlice, 20);
  cliHeader.resourcesRva = rd32(cliSlice, 24);
  cliHeader.resourcesSize = rd32(cliSlice, 28);
  cliHeader.strongNameRva = rd32(cliSlice, 32);
  cliHeader.strongNameSize = rd32(cliSlice, 36);
  return llvm::Error::success();
}

//===--- Metadata root & streams ------------------------------------------===//

llvm::Error Assembly::parseMetadata() {
  auto md = sliceAtRva(cliHeader.metadataRva, cliHeader.metadataSize);
  if (md.size() < 16)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "CLI metadata root truncated");
  if (rd32(md, 0) != 0x424A5342u) // "BSJB"
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "invalid CLI metadata signature (expected BSJB)");

  uint32_t verLen = rd32(md, 12);
  if (16 + verLen + 4 > md.size())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "CLI metadata version string truncated");
  {
    const char *vs = reinterpret_cast<const char *>(md.data() + 16);
    size_t actualLen = strnlen(vs, verLen);
    mdVersion.assign(vs, actualLen);
  }

  size_t pos = 16 + verLen;
  // Align to 4 bytes
  pos = (pos + 3u) & ~size_t(3u);
  if (pos + 4 > md.size())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "CLI metadata stream count truncated");
  pos += 2; // flags (reserved)
  uint16_t numStreams = rd16(md, pos);
  pos += 2;

  std::map<std::string, int> seenStreams;
  for (uint16_t i = 0; i < numStreams; ++i) {
    if (pos + 8 > md.size())
      break;
    uint32_t sOff = rd32(md, pos);
    uint32_t sSize = rd32(md, pos + 4);
    pos += 8;
    std::string sName;
    while (pos < md.size() && md[pos] != 0)
      sName.push_back(static_cast<char>(md[pos++]));
    if (pos < md.size())
      ++pos; // NUL
    pos = (pos + 3u) & ~size_t(3u);

    if (++seenStreams[sName] > 1)
      anomalyFindings.push_back("duplicate metadata stream: " + sName);

    if (sOff > md.size()) {
      anomalyFindings.push_back("stream offset out of bounds: " + sName);
      continue;
    }
    size_t clampedSize = std::min<size_t>(sSize, md.size() - sOff);
    llvm::ArrayRef<uint8_t> sData(md.data() + sOff, clampedSize);

    if (sName == "#~" || sName == "#-") {
      if (sName == "#-")
        anomalyFindings.push_back("uncompressed metadata tables stream (#-)");
      tablesStream = sData;
    } else if (sName == "#Strings") {
      stringsHeap = sData;
    } else if (sName == "#US") {
      usHeap = sData;
    } else if (sName == "#Blob") {
      blobHeap = sData;
    } else if (sName == "#GUID") {
      guidHeap = sData;
    } else if (sName != "#Pdb" && sName != "#JTD") {
      anomalyFindings.push_back("extra metadata stream: " + sName);
    }
  }

  if (tablesStream.empty())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "missing #~/#- metadata tables stream");
  return parseTables(tablesStream);
}

//===--- Metadata tables (#~ / #-) ----------------------------------------===//

llvm::Error Assembly::parseTables(llvm::ArrayRef<uint8_t> stream) {
  if (stream.size() < 24)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "#~ stream header truncated");
  TableCursor c;
  c.data = stream;
  uint8_t heapSizes = stream[6];
  c.bigStrings = (heapSizes & 0x01u) != 0;
  c.bigGuid = (heapSizes & 0x02u) != 0;
  c.bigBlob = (heapSizes & 0x04u) != 0;
  uint64_t validMask = rd64(stream, 8);
  c.pos = 24;

  for (unsigned t = 0; t < 64; ++t) {
    if ((validMask >> t) & 1ull)
      c.rowCounts[t] = c.u32();
  }
  // Extra 4 bytes in #- streams when bit 0x40 of heapSizes is set
  if (heapSizes & 0x40u)
    c.u32();

  auto allocTable = [&](auto &vec, TableId tid) -> uint32_t {
    uint32_t n = c.rowCounts[static_cast<uint8_t>(tid)];
    if (n > 2000000u) {
      anomalyFindings.push_back("clamped bogus row count in table " +
                                std::to_string(static_cast<unsigned>(tid)));
      n = 0;
    }
    vec.resize(n + 1); // 1-based RIDs
    return n;
  };

  // Walk tables in exact ECMA-335 numerical order (0x00 .. 0x2C).
  // 0x00 Module
  if (uint32_t n = allocTable(moduleTable, TableId::Module)) {
    for (uint32_t i = 1; i <= n; ++i) {
      moduleTable[i].generation = c.u16();
      moduleTable[i].name = getString(c.strIdx()).str();
      moduleTable[i].mvidIdx = c.guidIdx();
      c.guidIdx(); // EncId
      c.guidIdx(); // EncBaseId
    }
  }
  // 0x01 TypeRef
  if (uint32_t n = allocTable(typeRefTable, TableId::TypeRef)) {
    for (uint32_t i = 1; i <= n; ++i) {
      typeRefTable[i].resolutionScope = c.codedIdx(kResolutionScope);
      typeRefTable[i].name = getString(c.strIdx()).str();
      typeRefTable[i].ns = getString(c.strIdx()).str();
    }
  }
  // 0x02 TypeDef
  if (uint32_t n = allocTable(typeDefTable, TableId::TypeDef)) {
    for (uint32_t i = 1; i <= n; ++i) {
      typeDefTable[i].flags = c.u32();
      typeDefTable[i].name = getString(c.strIdx()).str();
      typeDefTable[i].ns = getString(c.strIdx()).str();
      typeDefTable[i].extends = c.codedIdx(kTypeDefOrRef);
      typeDefTable[i].fieldList = c.simpleIdx(TableId::Field);
      typeDefTable[i].methodList = c.simpleIdx(TableId::MethodDef);
    }
  }
  // 0x03 FieldPtr (uncompressed #- only)
  for (uint32_t i = 0; i < c.rowCounts[0x03]; ++i)
    c.simpleIdx(TableId::Field);
  // 0x04 Field
  if (uint32_t n = allocTable(fieldTable, TableId::Field)) {
    for (uint32_t i = 1; i <= n; ++i) {
      fieldTable[i].flags = c.u16();
      fieldTable[i].name = getString(c.strIdx()).str();
      fieldTable[i].sigBlob = c.blobIdx();
    }
  }
  // 0x05 MethodPtr
  for (uint32_t i = 0; i < c.rowCounts[0x05]; ++i)
    c.simpleIdx(TableId::MethodDef);
  // 0x06 MethodDef
  if (uint32_t n = allocTable(methodTable, TableId::MethodDef)) {
    for (uint32_t i = 1; i <= n; ++i) {
      methodTable[i].rva = c.u32();
      methodTable[i].implFlags = c.u16();
      methodTable[i].flags = c.u16();
      methodTable[i].name = getString(c.strIdx()).str();
      methodTable[i].sigBlob = c.blobIdx();
      methodTable[i].paramList = c.simpleIdx(TableId::Param);
    }
  }
  // 0x07 ParamPtr
  for (uint32_t i = 0; i < c.rowCounts[0x07]; ++i)
    c.simpleIdx(TableId::Param);
  // 0x08 Param
  if (uint32_t n = allocTable(paramTable, TableId::Param)) {
    for (uint32_t i = 1; i <= n; ++i) {
      paramTable[i].flags = c.u16();
      paramTable[i].sequence = c.u16();
      paramTable[i].name = getString(c.strIdx()).str();
    }
  }
  // 0x09 InterfaceImpl
  if (uint32_t n = allocTable(interfaceImplTable, TableId::InterfaceImpl)) {
    for (uint32_t i = 1; i <= n; ++i) {
      interfaceImplTable[i].classRid = c.simpleIdx(TableId::TypeDef);
      interfaceImplTable[i].interfaceTok = c.codedIdx(kTypeDefOrRef);
    }
  }
  // 0x0A MemberRef
  if (uint32_t n = allocTable(memberRefTable, TableId::MemberRef)) {
    for (uint32_t i = 1; i <= n; ++i) {
      memberRefTable[i].classTok = c.codedIdx(kMemberRefParent);
      memberRefTable[i].name = getString(c.strIdx()).str();
      memberRefTable[i].sigBlob = c.blobIdx();
    }
  }
  // 0x0B Constant
  if (uint32_t n = allocTable(constantTable, TableId::Constant)) {
    for (uint32_t i = 1; i <= n; ++i) {
      constantTable[i].type = c.u8();
      c.u8(); // padding
      constantTable[i].parentTok = c.codedIdx(kHasConstant);
      constantTable[i].valueBlob = c.blobIdx();
    }
  }
  // 0x0C CustomAttribute
  if (uint32_t n = allocTable(customAttrTable, TableId::CustomAttribute)) {
    for (uint32_t i = 1; i <= n; ++i) {
      customAttrTable[i].parentTok = c.codedIdx(kHasCustomAttribute);
      customAttrTable[i].typeTok = c.codedIdx(kCustomAttributeType);
      customAttrTable[i].valueBlob = c.blobIdx();
    }
  }
  // 0x0D FieldMarshal
  for (uint32_t i = 0; i < c.rowCounts[0x0D]; ++i) {
    c.codedIdx(kHasFieldMarshal);
    c.blobIdx();
  }
  // 0x0E DeclSecurity
  for (uint32_t i = 0; i < c.rowCounts[0x0E]; ++i) {
    c.u16();
    c.codedIdx(kHasDeclSecurity);
    c.blobIdx();
  }
  // 0x0F ClassLayout
  for (uint32_t i = 0; i < c.rowCounts[0x0F]; ++i) {
    c.u16();
    c.u32();
    c.simpleIdx(TableId::TypeDef);
  }
  // 0x10 FieldLayout
  for (uint32_t i = 0; i < c.rowCounts[0x10]; ++i) {
    c.u32();
    c.simpleIdx(TableId::Field);
  }
  // 0x11 StandAloneSig
  if (uint32_t n = allocTable(standAloneSigTable, TableId::StandAloneSig)) {
    for (uint32_t i = 1; i <= n; ++i)
      standAloneSigTable[i].sigBlob = c.blobIdx();
  }
  // 0x12 EventMap
  std::vector<std::pair<uint32_t, uint32_t>> eventMaps;
  for (uint32_t i = 0; i < c.rowCounts[0x12]; ++i) {
    uint32_t parent = c.simpleIdx(TableId::TypeDef);
    uint32_t list = c.simpleIdx(TableId::Event);
    eventMaps.push_back({parent, list});
  }
  // 0x13 EventPtr
  for (uint32_t i = 0; i < c.rowCounts[0x13]; ++i)
    c.simpleIdx(TableId::Event);
  // 0x14 Event
  if (uint32_t n = allocTable(eventTable, TableId::Event)) {
    for (uint32_t i = 1; i <= n; ++i) {
      eventTable[i].flags = c.u16();
      eventTable[i].name = getString(c.strIdx()).str();
      eventTable[i].eventTypeTok = c.codedIdx(kTypeDefOrRef);
    }
  }
  // 0x15 PropertyMap
  std::vector<std::pair<uint32_t, uint32_t>> propMaps;
  for (uint32_t i = 0; i < c.rowCounts[0x15]; ++i) {
    uint32_t parent = c.simpleIdx(TableId::TypeDef);
    uint32_t list = c.simpleIdx(TableId::Property);
    propMaps.push_back({parent, list});
  }
  // 0x16 PropertyPtr
  for (uint32_t i = 0; i < c.rowCounts[0x16]; ++i)
    c.simpleIdx(TableId::Property);
  // 0x17 Property
  if (uint32_t n = allocTable(propertyTable, TableId::Property)) {
    for (uint32_t i = 1; i <= n; ++i) {
      propertyTable[i].flags = c.u16();
      propertyTable[i].name = getString(c.strIdx()).str();
      propertyTable[i].sigBlob = c.blobIdx();
    }
  }
  // 0x18 MethodSemantics
  if (uint32_t n = allocTable(methodSemanticsTable, TableId::MethodSemantics)) {
    for (uint32_t i = 1; i <= n; ++i) {
      methodSemanticsTable[i].semantics = c.u16();
      methodSemanticsTable[i].methodRid = c.simpleIdx(TableId::MethodDef);
      methodSemanticsTable[i].associationTok = c.codedIdx(kHasSemantics);
    }
  }
  // 0x19 MethodImpl
  for (uint32_t i = 0; i < c.rowCounts[0x19]; ++i) {
    c.simpleIdx(TableId::TypeDef);
    c.codedIdx(kMethodDefOrRef);
    c.codedIdx(kMethodDefOrRef);
  }
  // 0x1A ModuleRef
  if (uint32_t n = allocTable(moduleRefTable, TableId::ModuleRef)) {
    for (uint32_t i = 1; i <= n; ++i)
      moduleRefTable[i].name = getString(c.strIdx()).str();
  }
  // 0x1B TypeSpec
  if (uint32_t n = allocTable(typeSpecTable, TableId::TypeSpec)) {
    for (uint32_t i = 1; i <= n; ++i)
      typeSpecTable[i].sigBlob = c.blobIdx();
  }
  // 0x1C ImplMap
  if (uint32_t n = allocTable(implMapTable, TableId::ImplMap)) {
    for (uint32_t i = 1; i <= n; ++i) {
      implMapTable[i].mappingFlags = c.u16();
      implMapTable[i].memberForwardedTok = c.codedIdx(kMemberForwarded);
      implMapTable[i].importName = getString(c.strIdx()).str();
      implMapTable[i].importScopeRid = c.simpleIdx(TableId::ModuleRef);
    }
  }
  // 0x1D FieldRVA
  if (uint32_t n = allocTable(fieldRVATable, TableId::FieldRVA)) {
    for (uint32_t i = 1; i <= n; ++i) {
      fieldRVATable[i].rva = c.u32();
      fieldRVATable[i].fieldRid = c.simpleIdx(TableId::Field);
    }
  }
  // 0x1E EncLog / 0x1F EncMap
  for (uint32_t i = 0; i < c.rowCounts[0x1E]; ++i) { c.u32(); c.u32(); }
  for (uint32_t i = 0; i < c.rowCounts[0x1F]; ++i) { c.u32(); }
  // 0x20 Assembly
  if (uint32_t n = allocTable(assemblyTable, TableId::Assembly)) {
    for (uint32_t i = 1; i <= n; ++i) {
      assemblyTable[i].hashAlgId = c.u32();
      assemblyTable[i].major = c.u16();
      assemblyTable[i].minor = c.u16();
      assemblyTable[i].build = c.u16();
      assemblyTable[i].revision = c.u16();
      assemblyTable[i].flags = c.u32();
      c.blobIdx(); // PublicKey
      assemblyTable[i].name = getString(c.strIdx()).str();
      assemblyTable[i].culture = getString(c.strIdx()).str();
    }
  }
  // 0x21 AssemblyProcessor / 0x22 AssemblyOS
  for (uint32_t i = 0; i < c.rowCounts[0x21]; ++i) { c.u32(); }
  for (uint32_t i = 0; i < c.rowCounts[0x22]; ++i) { c.u32(); c.u32(); c.u32(); }
  // 0x23 AssemblyRef
  if (uint32_t n = allocTable(assemblyRefTable, TableId::AssemblyRef)) {
    for (uint32_t i = 1; i <= n; ++i) {
      assemblyRefTable[i].major = c.u16();
      assemblyRefTable[i].minor = c.u16();
      assemblyRefTable[i].build = c.u16();
      assemblyRefTable[i].revision = c.u16();
      assemblyRefTable[i].flags = c.u32();
      c.blobIdx(); // PublicKeyOrToken
      assemblyRefTable[i].name = getString(c.strIdx()).str();
      assemblyRefTable[i].culture = getString(c.strIdx()).str();
      c.blobIdx(); // HashValue
    }
  }
  // 0x24 AssemblyRefProcessor / 0x25 AssemblyRefOS
  for (uint32_t i = 0; i < c.rowCounts[0x24]; ++i) {
    c.u32();
    c.simpleIdx(TableId::AssemblyRef);
  }
  for (uint32_t i = 0; i < c.rowCounts[0x25]; ++i) {
    c.u32(); c.u32(); c.u32();
    c.simpleIdx(TableId::AssemblyRef);
  }
  // 0x26 File
  for (uint32_t i = 0; i < c.rowCounts[0x26]; ++i) {
    c.u32(); c.strIdx(); c.blobIdx();
  }
  // 0x27 ExportedType
  for (uint32_t i = 0; i < c.rowCounts[0x27]; ++i) {
    c.u32(); c.u32(); c.strIdx(); c.strIdx(); c.codedIdx(kImplementation);
  }
  // 0x28 ManifestResource
  if (uint32_t n = allocTable(manifestResourceTable, TableId::ManifestResource)) {
    for (uint32_t i = 1; i <= n; ++i) {
      manifestResourceTable[i].offset = c.u32();
      manifestResourceTable[i].flags = c.u32();
      manifestResourceTable[i].name = getString(c.strIdx()).str();
      manifestResourceTable[i].implementationTok = c.codedIdx(kImplementation);
    }
  }
  // 0x29 NestedClass
  if (uint32_t n = allocTable(nestedClassTable, TableId::NestedClass)) {
    for (uint32_t i = 1; i <= n; ++i) {
      nestedClassTable[i].nestedClassRid = c.simpleIdx(TableId::TypeDef);
      nestedClassTable[i].enclosingClassRid = c.simpleIdx(TableId::TypeDef);
    }
  }
  // 0x2A GenericParam
  if (uint32_t n = allocTable(genericParamTable, TableId::GenericParam)) {
    for (uint32_t i = 1; i <= n; ++i) {
      genericParamTable[i].number = c.u16();
      genericParamTable[i].flags = c.u16();
      genericParamTable[i].ownerTok = c.codedIdx(kTypeOrMethodDef);
      genericParamTable[i].name = getString(c.strIdx()).str();
    }
  }
  // 0x2B MethodSpec
  if (uint32_t n = allocTable(methodSpecTable, TableId::MethodSpec)) {
    for (uint32_t i = 1; i <= n; ++i) {
      methodSpecTable[i].methodTok = c.codedIdx(kMethodDefOrRef);
      methodSpecTable[i].instantiationBlob = c.blobIdx();
    }
  }
  // 0x2C GenericParamConstraint
  for (uint32_t i = 0; i < c.rowCounts[0x2C]; ++i) {
    c.simpleIdx(TableId::GenericParam);
    c.codedIdx(kTypeDefOrRef);
  }

  // Assign owners to properties and events from PropertyMap / EventMap
  for (size_t i = 0; i < propMaps.size(); ++i) {
    uint32_t start = propMaps[i].second;
    uint32_t end = (i + 1 < propMaps.size()) ? propMaps[i + 1].second
                                             : static_cast<uint32_t>(propertyTable.size());
    for (uint32_t p = start; p < end && p < propertyTable.size(); ++p)
      propertyTable[p].ownerTypeRid = propMaps[i].first;
  }
  for (size_t i = 0; i < eventMaps.size(); ++i) {
    uint32_t start = eventMaps[i].second;
    uint32_t end = (i + 1 < eventMaps.size()) ? eventMaps[i + 1].second
                                              : static_cast<uint32_t>(eventTable.size());
    for (uint32_t e = start; e < end && e < eventTable.size(); ++e)
      eventTable[e].ownerTypeRid = eventMaps[i].first;
  }

  return llvm::Error::success();
}

void Assembly::postProcessTables() {
  // Compute TypeDef field/method end ranges and owner back-links
  for (size_t i = 1; i < typeDefTable.size(); ++i) {
    auto &td = typeDefTable[i];
    td.fieldEnd = (i + 1 < typeDefTable.size())
                      ? typeDefTable[i + 1].fieldList
                      : static_cast<uint32_t>(fieldTable.size());
    td.methodEnd = (i + 1 < typeDefTable.size())
                       ? typeDefTable[i + 1].methodList
                       : static_cast<uint32_t>(methodTable.size());
    for (uint32_t f = td.fieldList; f < td.fieldEnd && f < fieldTable.size(); ++f)
      fieldTable[f].ownerTypeRid = static_cast<uint32_t>(i);
    for (uint32_t m = td.methodList; m < td.methodEnd && m < methodTable.size(); ++m)
      methodTable[m].ownerTypeRid = static_cast<uint32_t>(i);
  }

  // Compute MethodDef param ranges
  for (size_t i = 1; i < methodTable.size(); ++i) {
    methodTable[i].paramEnd = (i + 1 < methodTable.size())
                                  ? methodTable[i + 1].paramList
                                  : static_cast<uint32_t>(paramTable.size());
  }

  // Link NestedClass -> enclosingTypeRid
  for (size_t i = 1; i < nestedClassTable.size(); ++i) {
    uint32_t nested = nestedClassTable[i].nestedClassRid;
    uint32_t enclosing = nestedClassTable[i].enclosingClassRid;
    if (nested > 0 && nested < typeDefTable.size())
      typeDefTable[nested].enclosingTypeRid = enclosing;
  }

  // Link FieldRVA -> FieldRow::rva
  for (size_t i = 1; i < fieldRVATable.size(); ++i) {
    uint32_t fid = fieldRVATable[i].fieldRid;
    if (fid > 0 && fid < fieldTable.size())
      fieldTable[fid].rva = fieldRVATable[i].rva;
  }

  // Link MethodSemantics -> PropertyRow / EventRow
  for (size_t i = 1; i < methodSemanticsTable.size(); ++i) {
    const auto &ms = methodSemanticsTable[i];
    TableId tid = tokenTable(ms.associationTok);
    uint32_t rid = tokenRid(ms.associationTok);
    if (tid == TableId::Property && rid > 0 && rid < propertyTable.size()) {
      if (ms.semantics & 0x0002u) // Getter
        propertyTable[rid].getterRid = ms.methodRid;
      if (ms.semantics & 0x0001u) // Setter
        propertyTable[rid].setterRid = ms.methodRid;
    } else if (tid == TableId::Event && rid > 0 && rid < eventTable.size()) {
      if (ms.semantics & 0x0008u) eventTable[rid].addRid = ms.methodRid;
      if (ms.semantics & 0x0010u) eventTable[rid].removeRid = ms.methodRid;
      if (ms.semantics & 0x0020u) eventTable[rid].raiseRid = ms.methodRid;
    }
  }

  // Index P/Invoke ImplMap by MethodDef RID
  for (size_t i = 1; i < implMapTable.size(); ++i) {
    if (tokenTable(implMapTable[i].memberForwardedTok) == TableId::MethodDef)
      pinvokeByMethodRid[tokenRid(implMapTable[i].memberForwardedTok)] = i;
  }

  // Index Constant by parent token
  for (size_t i = 1; i < constantTable.size(); ++i)
    constantByParentTok[constantTable[i].parentTok] = i;
}

//===--- Heap accessors ---------------------------------------------------===//

llvm::StringRef Assembly::getString(uint32_t offset) const {
  if (offset >= stringsHeap.size())
    return "";
  const char *p = reinterpret_cast<const char *>(stringsHeap.data() + offset);
  size_t maxLen = stringsHeap.size() - offset;
  return llvm::StringRef(p, strnlen(p, maxLen));
}

std::string Assembly::getUserString(uint32_t offset) const {
  if (offset == 0 || offset >= usHeap.size())
    return "";
  BlobReader r(usHeap.slice(offset));
  uint32_t len = 0;
  if (!r.readCompressedUInt(len) || len < 2)
    return "";
  size_t start = offset + r.offset();
  if (start >= usHeap.size())
    return "";
  size_t avail = std::min<size_t>(len, usHeap.size() - start);
  // Last byte is the terminal flag byte; UTF-16LE chars are the preceding even bytes.
  size_t charBytes = (avail >= 1) ? ((avail - 1) & ~size_t(1u)) : 0;
  return utf16LeToUtf8(usHeap.slice(start, charBytes));
}

llvm::ArrayRef<uint8_t> Assembly::getBlob(uint32_t offset) const {
  if (offset == 0 || offset >= blobHeap.size())
    return {};
  BlobReader r(blobHeap.slice(offset));
  uint32_t len = 0;
  if (!r.readCompressedUInt(len))
    return {};
  size_t start = offset + r.offset();
  if (start >= blobHeap.size())
    return {};
  return blobHeap.slice(start, std::min<size_t>(len, blobHeap.size() - start));
}

std::string Assembly::getGuidHex(uint32_t index1Based) const {
  if (index1Based == 0)
    return "";
  size_t off = static_cast<size_t>(index1Based - 1) * 16;
  if (off + 16 > guidHeap.size())
    return "";
  return llvm::toHex(llvm::ArrayRef<uint8_t>(guidHeap.data() + off, 16), true);
}

std::vector<std::pair<uint32_t, std::string>> Assembly::allUserStrings() const {
  std::vector<std::pair<uint32_t, std::string>> result;
  size_t pos = 1; // offset 0 is always empty
  while (pos < usHeap.size()) {
    BlobReader r(usHeap.slice(pos));
    uint32_t len = 0;
    if (!r.readCompressedUInt(len))
      break;
    size_t hdrLen = r.offset();
    if (len >= 2 && pos + hdrLen + len <= usHeap.size()) {
      size_t charBytes = (len - 1) & ~size_t(1u);
      std::string s = utf16LeToUtf8(usHeap.slice(pos + hdrLen, charBytes));
      if (!s.empty())
        result.push_back({(kUserStringTable << 24) | static_cast<uint32_t>(pos),
                          std::move(s)});
    }
    pos += hdrLen + len;
    if (hdrLen + len == 0)
      break;
  }
  return result;
}

//===--- Name & token formatting ------------------------------------------===//

std::string Assembly::assemblyName() const {
  if (assemblyTable.size() > 1 && !assemblyTable[1].name.empty())
    return assemblyTable[1].name;
  if (moduleTable.size() > 1 && !moduleTable[1].name.empty())
    return moduleTable[1].name;
  return llvm::sys::path::filename(path).str();
}

std::string Assembly::typeDefFullName(uint32_t rid) const {
  if (rid == 0 || rid >= typeDefTable.size())
    return "?Type";
  const auto &td = typeDefTable[rid];
  if (td.enclosingTypeRid != 0 && td.enclosingTypeRid != rid)
    return typeDefFullName(td.enclosingTypeRid) + "+" + td.name;
  if (!td.ns.empty())
    return td.ns + "." + td.name;
  return td.name;
}

std::vector<std::string> Assembly::genericParamNames(uint32_t ownerToken) const {
  std::vector<std::pair<uint16_t, std::string>> found;
  for (size_t i = 1; i < genericParamTable.size(); ++i) {
    if (genericParamTable[i].ownerTok == ownerToken)
      found.push_back({genericParamTable[i].number, genericParamTable[i].name});
  }
  std::sort(found.begin(), found.end());
  std::vector<std::string> out;
  out.reserve(found.size());
  for (auto &p : found)
    out.push_back(std::move(p.second));
  return out;
}

std::string Assembly::formatTokenIL(uint32_t token) const {
  TableId tid = tokenTable(token);
  uint32_t rid = tokenRid(token);
  if (static_cast<uint32_t>(tid) == kUserStringTable)
    return "\"" + getUserString(rid) + "\"";

  switch (tid) {
  case TableId::TypeDef:
    if (rid > 0 && rid < typeDefTable.size())
      return typeDefFullName(rid);
    break;
  case TableId::TypeRef:
    if (rid > 0 && rid < typeRefTable.size()) {
      const auto &tr = typeRefTable[rid];
      std::string scope;
      if (tokenTable(tr.resolutionScope) == TableId::AssemblyRef) {
        uint32_t arid = tokenRid(tr.resolutionScope);
        if (arid > 0 && arid < assemblyRefTable.size())
          scope = "[" + assemblyRefTable[arid].name + "]";
      } else if (tokenTable(tr.resolutionScope) == TableId::TypeRef) {
        return formatTokenIL(tr.resolutionScope) + "/" + tr.name;
      }
      return scope + (tr.ns.empty() ? tr.name : (tr.ns + "." + tr.name));
    }
    break;
  case TableId::TypeSpec:
    if (rid > 0 && rid < typeSpecTable.size()) {
      ClrTypePtr t;
      if (decodeTypeSpec(getBlob(typeSpecTable[rid].sigBlob), t) && t)
        return t->formatIL(this);
    }
    break;
  case TableId::MethodDef:
    if (rid > 0 && rid < methodTable.size()) {
      const auto &m = methodTable[rid];
      std::string owner = m.ownerTypeRid ? typeDefFullName(m.ownerTypeRid) : "";
      MethodSig sig;
      if (decodeMethodDefSig(rid, sig)) {
        std::string ret = sig.returnType ? sig.returnType->formatIL(this) : "void";
        std::string s = (sig.hasThis ? "instance " : "") + ret + " " +
                        (owner.empty() ? "" : (owner + "::")) + m.name + "(";
        for (size_t i = 0; i < sig.params.size(); ++i) {
          if (i) s += ", ";
          s += sig.params[i] ? sig.params[i]->formatIL(this) : "?";
        }
        s += ")";
        return s;
      }
      return (owner.empty() ? "" : (owner + "::")) + m.name;
    }
    break;
  case TableId::Field:
    if (rid > 0 && rid < fieldTable.size()) {
      const auto &f = fieldTable[rid];
      std::string owner = f.ownerTypeRid ? typeDefFullName(f.ownerTypeRid) : "";
      FieldSig sig;
      std::string ty = decodeFieldDefSig(rid, sig) && sig.type
                           ? sig.type->formatIL(this) + " "
                           : "";
      return ty + (owner.empty() ? "" : (owner + "::")) + f.name;
    }
    break;
  case TableId::MemberRef:
    if (rid > 0 && rid < memberRefTable.size()) {
      const auto &mr = memberRefTable[rid];
      std::string owner = formatTokenIL(mr.classTok);
      MethodSig msig;
      if (decodeMemberRefMethodSig(rid, msig)) {
        std::string ret = msig.returnType ? msig.returnType->formatIL(this) : "void";
        std::string s = (msig.hasThis ? "instance " : "") + ret + " " +
                        owner + "::" + mr.name + "(";
        for (size_t i = 0; i < msig.params.size(); ++i) {
          if (i) s += ", ";
          s += msig.params[i] ? msig.params[i]->formatIL(this) : "?";
        }
        s += ")";
        return s;
      }
      FieldSig fsig;
      if (decodeMemberRefFieldSig(rid, fsig) && fsig.type)
        return fsig.type->formatIL(this) + " " + owner + "::" + mr.name;
      return owner + "::" + mr.name;
    }
    break;
  case TableId::MethodSpec:
    if (rid > 0 && rid < methodSpecTable.size()) {
      const auto &ms = methodSpecTable[rid];
      std::string base = formatTokenIL(ms.methodTok);
      MethodSpecSig spec;
      if (decodeMethodSpec(getBlob(ms.instantiationBlob), spec)) {
        std::string args = "<";
        for (size_t i = 0; i < spec.genericArgs.size(); ++i) {
          if (i) args += ", ";
          args += spec.genericArgs[i] ? spec.genericArgs[i]->formatIL(this) : "?";
        }
        args += ">";
        size_t paren = base.find('(');
        if (paren != std::string::npos)
          return base.substr(0, paren) + args + base.substr(paren);
        return base + args;
      }
      return base;
    }
    break;
  case TableId::StandAloneSig:
    if (rid > 0 && rid < standAloneSigTable.size()) {
      MethodSig msig;
      if (decodeMethodSig(getBlob(standAloneSigTable[rid].sigBlob), msig))
        return msig.formatIL(this);
    }
    break;
  default:
    break;
  }
  return "token(0x" + llvm::utohexstr(token) + ")";
}

std::string Assembly::formatTokenCSharp(uint32_t token) const {
  TableId tid = tokenTable(token);
  uint32_t rid = tokenRid(token);
  switch (tid) {
  case TableId::TypeDef:
    if (rid > 0 && rid < typeDefTable.size())
      return typeDefFullName(rid);
    break;
  case TableId::TypeRef:
    if (rid > 0 && rid < typeRefTable.size()) {
      const auto &tr = typeRefTable[rid];
      if (tokenTable(tr.resolutionScope) == TableId::TypeRef)
        return formatTokenCSharp(tr.resolutionScope) + "." + tr.name;
      return tr.ns.empty() ? tr.name : (tr.ns + "." + tr.name);
    }
    break;
  case TableId::TypeSpec:
    if (rid > 0 && rid < typeSpecTable.size()) {
      ClrTypePtr t;
      if (decodeTypeSpec(getBlob(typeSpecTable[rid].sigBlob), t) && t)
        return t->formatCSharp(this);
    }
    break;
  case TableId::MethodDef:
    if (rid > 0 && rid < methodTable.size()) {
      const auto &m = methodTable[rid];
      std::string owner = m.ownerTypeRid ? typeDefFullName(m.ownerTypeRid) : "";
      return owner.empty() ? m.name : (owner + "." + m.name);
    }
    break;
  case TableId::Field:
    if (rid > 0 && rid < fieldTable.size()) {
      const auto &f = fieldTable[rid];
      std::string owner = f.ownerTypeRid ? typeDefFullName(f.ownerTypeRid) : "";
      return owner.empty() ? f.name : (owner + "." + f.name);
    }
    break;
  case TableId::MemberRef:
    if (rid > 0 && rid < memberRefTable.size()) {
      const auto &mr = memberRefTable[rid];
      return formatTokenCSharp(mr.classTok) + "." + mr.name;
    }
    break;
  case TableId::MethodSpec:
    if (rid > 0 && rid < methodSpecTable.size()) {
      const auto &ms = methodSpecTable[rid];
      std::string base = formatTokenCSharp(ms.methodTok);
      MethodSpecSig spec;
      if (decodeMethodSpec(getBlob(ms.instantiationBlob), spec)) {
        base += "<";
        for (size_t i = 0; i < spec.genericArgs.size(); ++i) {
          if (i) base += ", ";
          base += spec.genericArgs[i] ? spec.genericArgs[i]->formatCSharp(this) : "?";
        }
        base += ">";
      }
      return base;
    }
    break;
  default:
    break;
  }
  return "token_0x" + llvm::utohexstr(token);
}

//===--- Signature helpers ------------------------------------------------===//

bool Assembly::decodeMethodDefSig(uint32_t rid, MethodSig &out) const {
  if (rid == 0 || rid >= methodTable.size())
    return false;
  return decodeMethodSig(getBlob(methodTable[rid].sigBlob), out);
}

bool Assembly::decodeMemberRefMethodSig(uint32_t rid, MethodSig &out) const {
  if (rid == 0 || rid >= memberRefTable.size())
    return false;
  return decodeMethodSig(getBlob(memberRefTable[rid].sigBlob), out);
}

bool Assembly::decodeMemberRefFieldSig(uint32_t rid, FieldSig &out) const {
  if (rid == 0 || rid >= memberRefTable.size())
    return false;
  return decodeFieldSig(getBlob(memberRefTable[rid].sigBlob), out);
}

bool Assembly::decodeFieldDefSig(uint32_t rid, FieldSig &out) const {
  if (rid == 0 || rid >= fieldTable.size())
    return false;
  return decodeFieldSig(getBlob(fieldTable[rid].sigBlob), out);
}

bool Assembly::decodeLocals(uint32_t standAloneSigTok, LocalVarSig &out) const {
  if (tokenTable(standAloneSigTok) != TableId::StandAloneSig)
    return false;
  uint32_t rid = tokenRid(standAloneSigTok);
  if (rid == 0 || rid >= standAloneSigTable.size())
    return false;
  return decodeLocalVarSig(getBlob(standAloneSigTable[rid].sigBlob), out);
}

//===--- Method bodies & exception clauses --------------------------------===//

std::optional<MethodBody> Assembly::readMethodBody(uint32_t methodRid) const {
  if (methodRid == 0 || methodRid >= methodTable.size())
    return std::nullopt;
  const auto &m = methodTable[methodRid];
  if (m.rva == 0)
    return std::nullopt;
  // CodeTypeMask (bits 0..1): 0 = IL, 1 = Native, 2 = OPTIL, 3 = Runtime
  if ((m.implFlags & 0x0003u) != 0)
    return std::nullopt;

  auto fileOffOpt = rvaToFileOffset(m.rva);
  if (!fileOffOpt || *fileOffOpt >= fileBytes.size())
    return std::nullopt;

  uint32_t off = *fileOffOpt;
  uint8_t b0 = fileBytes[off];
  MethodBody body;
  body.rva = m.rva;
  body.fileOffset = off;

  if ((b0 & 0x03u) == 0x02u) {
    // Tiny header
    body.isFat = false;
    body.maxStack = 8;
    uint32_t codeSize = b0 >> 2;
    if (off + 1 + codeSize > fileBytes.size())
      return std::nullopt;
    body.code = llvm::ArrayRef<uint8_t>(fileBytes.data() + off + 1, codeSize);
    return body;
  }

  if ((b0 & 0x03u) == 0x03u) {
    // Fat header (12 bytes minimum)
    if (off + 12 > fileBytes.size())
      return std::nullopt;
    uint16_t flagsAndSize = rd16(fileBytes, off);
    uint16_t flags = flagsAndSize & 0x0FFFu;
    uint32_t hdrDwords = flagsAndSize >> 12;
    uint32_t hdrBytes = hdrDwords * 4;
    if (hdrBytes < 12)
      hdrBytes = 12;
    body.isFat = true;
    body.initLocals = (flags & 0x0010u) != 0;
    body.maxStack = rd16(fileBytes, off + 2);
    uint32_t codeSize = rd32(fileBytes, off + 4);
    body.localVarSigTok = rd32(fileBytes, off + 8);
    if (off + hdrBytes + codeSize > fileBytes.size())
      return std::nullopt;
    body.code =
        llvm::ArrayRef<uint8_t>(fileBytes.data() + off + hdrBytes, codeSize);

    // Extra sections (CorILMethod_MoreSects = 0x0008)
    if (flags & 0x0008u) {
      size_t secPos = (off + hdrBytes + codeSize + 3u) & ~size_t(3u);
      while (secPos + 4 <= fileBytes.size()) {
        uint8_t kind = fileBytes[secPos];
        bool isFatSect = (kind & 0x40u) != 0;
        bool moreSects = (kind & 0x80u) != 0;
        uint32_t dataSize = 0;
        if (isFatSect) {
          dataSize = rd32(fileBytes, secPos) >> 8;
        } else {
          dataSize = fileBytes[secPos + 1];
        }
        if (dataSize < 4 || secPos + dataSize > fileBytes.size())
          break;
        if ((kind & 0x3Fu) == 0x01u) { // EHTable
          if (isFatSect) {
            uint32_t numClauses = (dataSize - 4) / 24;
            for (uint32_t i = 0; i < numClauses; ++i) {
              size_t p = secPos + 4 + i * 24;
              ExceptionClause ec;
              ec.kind = static_cast<ExceptionClauseKind>(rd32(fileBytes, p));
              ec.tryOffset = rd32(fileBytes, p + 4);
              ec.tryLength = rd32(fileBytes, p + 8);
              ec.handlerOffset = rd32(fileBytes, p + 12);
              ec.handlerLength = rd32(fileBytes, p + 16);
              uint32_t tokOrFilter = rd32(fileBytes, p + 20);
              if (ec.kind == ExceptionClauseKind::Filter)
                ec.filterOffset = tokOrFilter;
              else
                ec.classToken = tokOrFilter;
              body.ehClauses.push_back(ec);
            }
          } else {
            uint32_t numClauses = (dataSize - 4) / 12;
            for (uint32_t i = 0; i < numClauses; ++i) {
              size_t p = secPos + 4 + i * 12;
              ExceptionClause ec;
              ec.kind = static_cast<ExceptionClauseKind>(rd16(fileBytes, p));
              ec.tryOffset = rd16(fileBytes, p + 2);
              ec.tryLength = fileBytes[p + 4];
              ec.handlerOffset = rd16(fileBytes, p + 5);
              ec.handlerLength = fileBytes[p + 7];
              uint32_t tokOrFilter = rd32(fileBytes, p + 8);
              if (ec.kind == ExceptionClauseKind::Filter)
                ec.filterOffset = tokOrFilter;
              else
                ec.classToken = tokOrFilter;
              body.ehClauses.push_back(ec);
            }
          }
        }
        if (!moreSects)
          break;
        secPos = (secPos + dataSize + 3u) & ~size_t(3u);
      }
    }
    return body;
  }
  return std::nullopt;
}

llvm::ArrayRef<uint8_t> Assembly::readResourceData(uint32_t resourceRid) const {
  if (resourceRid == 0 || resourceRid >= manifestResourceTable.size())
    return {};
  const auto &r = manifestResourceTable[resourceRid];
  if (r.implementationTok != 0) // external resource
    return {};
  if (cliHeader.resourcesRva == 0 || cliHeader.resourcesSize == 0)
    return {};
  auto resAll = sliceAtRva(cliHeader.resourcesRva, cliHeader.resourcesSize);
  if (r.offset + 4 > resAll.size())
    return {};
  uint32_t len = rd32(resAll, r.offset);
  if (r.offset + 4 + len > resAll.size())
    return {};
  return resAll.slice(r.offset + 4, len);
}

const ImplMapRow *Assembly::pinvokeForMethod(uint32_t methodRid) const {
  auto it = pinvokeByMethodRid.find(methodRid);
  if (it == pinvokeByMethodRid.end())
    return nullptr;
  return &implMapTable[it->second];
}

const ConstantRow *Assembly::constantForToken(uint32_t parentTok) const {
  auto it = constantByParentTok.find(parentTok);
  if (it == constantByParentTok.end())
    return nullptr;
  return &constantTable[it->second];
}

const MethodDebugInfo *Assembly::debugInfoForMethod(uint32_t methodRid) const {
  auto it = methodDebugMap.find(methodRid);
  return it == methodDebugMap.end() ? nullptr : &it->second;
}

//===--- Portable PDB reader ----------------------------------------------===//

void Assembly::tryLoadEmbeddedPdb() {
  if (debugDirRva == 0 || debugDirSize < 28)
    return;
  auto dir = sliceAtRva(debugDirRva, debugDirSize);
  size_t count = dir.size() / 28;
  for (size_t i = 0; i < count; ++i) {
    size_t p = i * 28;
    uint32_t type = rd32(dir, p + 12);
    uint32_t sizeOfData = rd32(dir, p + 16);
    uint32_t ptrToRaw = rd32(dir, p + 24);
    if (type == 17 && sizeOfData >= 8 && ptrToRaw + sizeOfData <= fileBytes.size()) {
      // Embedded Portable PDB: "MPDB" + uint32 uncompressedSize + raw deflate stream
      if (std::memcmp(fileBytes.data() + ptrToRaw, "MPDB", 4) == 0) {
        uint32_t uncompSize = rd32(fileBytes, ptrToRaw + 4);
        llvm::ArrayRef<uint8_t> comp(fileBytes.data() + ptrToRaw + 8,
                                     sizeOfData - 8);
        std::vector<uint8_t> pdbBytes;
        if (inflateBytes(comp, uncompSize, /*rawDeflate=*/true, pdbBytes))
          loadPortablePdb(pdbBytes);
      }
    }
  }
}

bool Assembly::loadPortablePdb(llvm::ArrayRef<uint8_t> pdb) {
  if (pdb.size() < 20 || rd32(pdb, 0) != 0x424A5342u)
    return false;
  uint32_t verLen = rd32(pdb, 12);
  size_t pos = (16 + verLen + 3u) & ~size_t(3u);
  if (pos + 4 > pdb.size())
    return false;
  uint16_t numStreams = rd16(pdb, pos + 2);
  pos += 4;

  llvm::ArrayRef<uint8_t> pStrings, pBlob, pTables, pPdb;
  for (uint16_t i = 0; i < numStreams; ++i) {
    if (pos + 8 > pdb.size())
      break;
    uint32_t sOff = rd32(pdb, pos);
    uint32_t sSize = rd32(pdb, pos + 4);
    pos += 8;
    std::string sName;
    while (pos < pdb.size() && pdb[pos] != 0)
      sName.push_back(static_cast<char>(pdb[pos++]));
    if (pos < pdb.size()) ++pos;
    pos = (pos + 3u) & ~size_t(3u);
    if (sOff > pdb.size()) continue;
    llvm::ArrayRef<uint8_t> slice(pdb.data() + sOff,
                                  std::min<size_t>(sSize, pdb.size() - sOff));
    if (sName == "#~") pTables = slice;
    else if (sName == "#Strings") pStrings = slice;
    else if (sName == "#Blob") pBlob = slice;
    else if (sName == "#Pdb") pPdb = slice;
  }
  if (pTables.size() < 24)
    return false;

  auto getPdbStr = [&](uint32_t off) -> std::string {
    if (off >= pStrings.size()) return "";
    const char *s = reinterpret_cast<const char *>(pStrings.data() + off);
    return std::string(s, strnlen(s, pStrings.size() - off));
  };
  auto getPdbBlob = [&](uint32_t off) -> llvm::ArrayRef<uint8_t> {
    if (off == 0 || off >= pBlob.size()) return {};
    BlobReader r(pBlob.slice(off));
    uint32_t len = 0;
    if (!r.readCompressedUInt(len)) return {};
    size_t st = off + r.offset();
    if (st >= pBlob.size()) return {};
    return pBlob.slice(st, std::min<size_t>(len, pBlob.size() - st));
  };

  TableCursor c;
  c.data = pTables;
  uint8_t heapSizes = pTables[6];
  c.bigStrings = (heapSizes & 0x01u) != 0;
  c.bigGuid = (heapSizes & 0x02u) != 0;
  c.bigBlob = (heapSizes & 0x04u) != 0;
  uint64_t validMask = rd64(pTables, 8);
  c.pos = 24;

  // Read referenced PE table row counts from #Pdb stream so MethodDef/etc. widths match.
  if (pPdb.size() >= 32) {
    uint64_t refMask = rd64(pPdb, 24);
    size_t pPos = 32;
    for (unsigned t = 0; t < 64; ++t) {
      if ((refMask >> t) & 1ull) {
        if (pPos + 4 <= pPdb.size()) {
          c.rowCounts[t] = rd32(pPdb, pPos);
          pPos += 4;
        }
      }
    }
  }
  for (unsigned t = 0; t < 64; ++t) {
    if ((validMask >> t) & 1ull)
      c.rowCounts[t] = c.u32();
  }

  // 0x30 Document
  std::vector<std::string> docs(c.rowCounts[0x30] + 1);
  for (uint32_t i = 1; i <= c.rowCounts[0x30]; ++i) {
    uint32_t nameBlob = c.blobIdx();
    c.guidIdx(); // HashAlgorithm
    c.blobIdx(); // Hash
    c.guidIdx(); // Language
    // Decode document name blob (separator byte + compressed blob parts)
    auto nb = getPdbBlob(nameBlob);
    if (!nb.empty()) {
      char sep = static_cast<char>(nb[0]);
      BlobReader dr(nb.slice(1));
      std::string pathStr;
      bool first = true;
      while (!dr.eof()) {
        uint32_t partOff = 0;
        if (!dr.readCompressedUInt(partOff))
          break;
        if (!first) pathStr.push_back(sep);
        first = false;
        auto pb = getPdbBlob(partOff);
        pathStr.append(reinterpret_cast<const char *>(pb.data()), pb.size());
      }
      docs[i] = std::move(pathStr);
    }
  }

  // 0x31 MethodDebugInformation (1-to-1 with MethodDef RID)
  for (uint32_t i = 1; i <= c.rowCounts[0x31]; ++i) {
    uint32_t docRid = c.simpleIdx(TableId::Document);
    uint32_t seqBlob = c.blobIdx();
    if (seqBlob == 0)
      continue;
    auto sb = getPdbBlob(seqBlob);
    BlobReader sr(sb);
    uint32_t localSig = 0;
    if (!sr.readCompressedUInt(localSig))
      continue;
    uint32_t curDoc = docRid;
    if (curDoc == 0)
      sr.readCompressedUInt(curDoc);

    uint32_t ilOff = 0;
    uint32_t prevLine = 0;
    uint32_t prevCol = 0;
    bool firstSp = true;
    while (!sr.eof()) {
      uint32_t deltaIl = 0;
      if (!sr.readCompressedUInt(deltaIl))
        break;
      if (!firstSp && deltaIl == 0) {
        // Document record
        sr.readCompressedUInt(curDoc);
        continue;
      }
      ilOff = firstSp ? deltaIl : (ilOff + deltaIl);
      uint32_t deltaLines = 0;
      if (!sr.readCompressedUInt(deltaLines))
        break;
      int32_t deltaCols = 0;
      if (deltaLines == 0) {
        uint32_t u = 0;
        if (!sr.readCompressedUInt(u)) break;
        deltaCols = static_cast<int32_t>(u);
      } else {
        if (!sr.readCompressedInt(deltaCols)) break;
      }
      if (deltaLines == 0 && deltaCols == 0)
        continue; // hidden sequence point (0xFEEFEE)

      if (firstSp) {
        if (!sr.readCompressedUInt(prevLine) || !sr.readCompressedUInt(prevCol))
          break;
        firstSp = false;
      } else {
        int32_t dLine = 0, dCol = 0;
        if (!sr.readCompressedInt(dLine) || !sr.readCompressedInt(dCol))
          break;
        prevLine = static_cast<uint32_t>(static_cast<int32_t>(prevLine) + dLine);
        prevCol = static_cast<uint32_t>(static_cast<int32_t>(prevCol) + dCol);
      }
      MethodDebugInfo::SeqPoint sp;
      sp.ilOffset = ilOff;
      sp.startLine = prevLine;
      sp.endLine = prevLine + deltaLines;
      sp.startCol = static_cast<uint16_t>(prevCol);
      sp.endCol = static_cast<uint16_t>(static_cast<int32_t>(prevCol) + deltaCols);
      if (curDoc > 0 && curDoc < docs.size())
        sp.document = docs[curDoc];
      methodDebugMap[i].sequencePoints.push_back(std::move(sp));
    }
  }

  // 0x32 LocalScope
  struct ScopeRow {
    uint32_t methodRid;
    uint32_t varList;
    uint32_t startOff;
    uint32_t length;
  };
  std::vector<ScopeRow> scopes(c.rowCounts[0x32] + 1);
  for (uint32_t i = 1; i <= c.rowCounts[0x32]; ++i) {
    scopes[i].methodRid = c.simpleIdx(TableId::MethodDef);
    c.simpleIdx(TableId::ImportScope);
    scopes[i].varList = c.simpleIdx(TableId::LocalVariable);
    c.simpleIdx(TableId::LocalConstant);
    scopes[i].startOff = c.u32();
    scopes[i].length = c.u32();
  }

  // 0x33 LocalVariable
  struct VarRow {
    uint16_t attrs;
    uint16_t index;
    std::string name;
  };
  std::vector<VarRow> vars(c.rowCounts[0x33] + 1);
  for (uint32_t i = 1; i <= c.rowCounts[0x33]; ++i) {
    vars[i].attrs = c.u16();
    vars[i].index = c.u16();
    vars[i].name = getPdbStr(c.strIdx());
  }

  for (uint32_t i = 1; i < scopes.size(); ++i) {
    uint32_t start = scopes[i].varList;
    uint32_t end = (i + 1 < scopes.size()) ? scopes[i + 1].varList
                                           : static_cast<uint32_t>(vars.size());
    for (uint32_t v = start; v < end && v < vars.size(); ++v) {
      if (vars[v].name.empty())
        continue;
      MethodDebugInfo::LocalName ln;
      ln.index = vars[v].index;
      ln.name = vars[v].name;
      ln.startOffset = scopes[i].startOff;
      ln.endOffset = scopes[i].startOff + scopes[i].length;
      methodDebugMap[scopes[i].methodRid].locals.push_back(std::move(ln));
    }
  }

  return !methodDebugMap.empty();
}

} // namespace kraftwerk::clr
