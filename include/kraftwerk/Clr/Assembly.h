//===- Assembly.h - ECMA-335 PE/CLI & metadata reader ------------*- C++ -*-===//
//
// Bounds-checked, protector-tolerant reader for .NET PE/CLI assemblies
// (ECMA-335 Part II), including single-file apphost bundles and embedded
// Portable PDB debug info.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_CLR_ASSEMBLY_H
#define KRAFTWERK_CLR_ASSEMBLY_H

#include "kraftwerk/Clr/Signature.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace kraftwerk::clr {

/// Metadata table IDs (ECMA-335 II.22 + Portable PDB).
enum class TableId : uint8_t {
  Module = 0x00,
  TypeRef = 0x01,
  TypeDef = 0x02,
  FieldPtr = 0x03,
  Field = 0x04,
  MethodPtr = 0x05,
  MethodDef = 0x06,
  ParamPtr = 0x07,
  Param = 0x08,
  InterfaceImpl = 0x09,
  MemberRef = 0x0A,
  Constant = 0x0B,
  CustomAttribute = 0x0C,
  FieldMarshal = 0x0D,
  DeclSecurity = 0x0E,
  ClassLayout = 0x0F,
  FieldLayout = 0x10,
  StandAloneSig = 0x11,
  EventMap = 0x12,
  EventPtr = 0x13,
  Event = 0x14,
  PropertyMap = 0x15,
  PropertyPtr = 0x16,
  Property = 0x17,
  MethodSemantics = 0x18,
  MethodImpl = 0x19,
  ModuleRef = 0x1A,
  TypeSpec = 0x1B,
  ImplMap = 0x1C,
  FieldRVA = 0x1D,
  EncLog = 0x1E,
  EncMap = 0x1F,
  Assembly = 0x20,
  AssemblyProcessor = 0x21,
  AssemblyOS = 0x22,
  AssemblyRef = 0x23,
  AssemblyRefProcessor = 0x24,
  AssemblyRefOS = 0x25,
  File = 0x26,
  ExportedType = 0x27,
  ManifestResource = 0x28,
  NestedClass = 0x29,
  GenericParam = 0x2A,
  MethodSpec = 0x2B,
  GenericParamConstraint = 0x2C,
  // Portable PDB tables
  Document = 0x30,
  MethodDebugInformation = 0x31,
  LocalScope = 0x32,
  LocalVariable = 0x33,
  LocalConstant = 0x34,
  ImportScope = 0x35,
  StateMachineMethod = 0x36,
  CustomDebugInformation = 0x37,
  MaxTable = 0x40,
};

inline uint32_t makeToken(TableId table, uint32_t rid) {
  return (static_cast<uint32_t>(table) << 24) | (rid & 0x00FFFFFFu);
}
inline TableId tokenTable(uint32_t token) {
  return static_cast<TableId>(token >> 24);
}
inline uint32_t tokenRid(uint32_t token) { return token & 0x00FFFFFFu; }

constexpr uint32_t kUserStringTable = 0x70;

//===--- Metadata row types -----------------------------------------------===//

struct ModuleRow {
  uint16_t generation = 0;
  std::string name;
  uint32_t mvidIdx = 0;
};

struct AssemblyRow {
  uint32_t hashAlgId = 0;
  uint16_t major = 0, minor = 0, build = 0, revision = 0;
  uint32_t flags = 0;
  std::string name;
  std::string culture;
};

struct AssemblyRefRow {
  uint16_t major = 0, minor = 0, build = 0, revision = 0;
  uint32_t flags = 0;
  std::string name;
  std::string culture;
};

struct TypeRefRow {
  uint32_t resolutionScope = 0; // decoded token
  std::string name;
  std::string ns;
};

struct TypeDefRow {
  uint32_t flags = 0;
  std::string name;
  std::string ns;
  uint32_t extends = 0; // decoded token (TypeDef/TypeRef/TypeSpec)
  uint32_t fieldList = 0;
  uint32_t methodList = 0;

  // Derived ranges (1-based inclusive start, exclusive end)
  uint32_t fieldEnd = 0;
  uint32_t methodEnd = 0;
  uint32_t enclosingTypeRid = 0; // 0 if top-level
};

struct FieldRow {
  uint16_t flags = 0;
  std::string name;
  uint32_t sigBlob = 0;
  uint32_t ownerTypeRid = 0;
  uint32_t rva = 0; // from FieldRVA table if present
};

struct MethodDefRow {
  uint32_t rva = 0;
  uint16_t implFlags = 0;
  uint16_t flags = 0;
  std::string name;
  uint32_t sigBlob = 0;
  uint32_t paramList = 0;
  uint32_t paramEnd = 0;
  uint32_t ownerTypeRid = 0;
};

struct ParamRow {
  uint16_t flags = 0;
  uint16_t sequence = 0;
  std::string name;
};

struct InterfaceImplRow {
  uint32_t classRid = 0;
  uint32_t interfaceTok = 0;
};

struct MemberRefRow {
  uint32_t classTok = 0; // MemberRefParent decoded token
  std::string name;
  uint32_t sigBlob = 0;
};

struct ConstantRow {
  uint8_t type = 0;
  uint32_t parentTok = 0;
  uint32_t valueBlob = 0;
};

struct CustomAttributeRow {
  uint32_t parentTok = 0;
  uint32_t typeTok = 0;
  uint32_t valueBlob = 0;
};

struct StandAloneSigRow {
  uint32_t sigBlob = 0;
};

struct PropertyRow {
  uint16_t flags = 0;
  std::string name;
  uint32_t sigBlob = 0;
  uint32_t ownerTypeRid = 0;
  uint32_t getterRid = 0;
  uint32_t setterRid = 0;
};

struct EventRow {
  uint16_t flags = 0;
  std::string name;
  uint32_t eventTypeTok = 0;
  uint32_t ownerTypeRid = 0;
  uint32_t addRid = 0;
  uint32_t removeRid = 0;
  uint32_t raiseRid = 0;
};

struct MethodSemanticsRow {
  uint16_t semantics = 0;
  uint32_t methodRid = 0;
  uint32_t associationTok = 0;
};

struct ModuleRefRow {
  std::string name;
};

struct TypeSpecRow {
  uint32_t sigBlob = 0;
};

struct ImplMapRow {
  uint16_t mappingFlags = 0;
  uint32_t memberForwardedTok = 0;
  std::string importName;
  uint32_t importScopeRid = 0; // ModuleRef RID
};

struct FieldRVARow {
  uint32_t rva = 0;
  uint32_t fieldRid = 0;
};

struct ManifestResourceRow {
  uint32_t offset = 0;
  uint32_t flags = 0;
  std::string name;
  uint32_t implementationTok = 0;
};

struct NestedClassRow {
  uint32_t nestedClassRid = 0;
  uint32_t enclosingClassRid = 0;
};

struct GenericParamRow {
  uint16_t number = 0;
  uint16_t flags = 0;
  uint32_t ownerTok = 0;
  std::string name;
};

struct MethodSpecRow {
  uint32_t methodTok = 0;
  uint32_t instantiationBlob = 0;
};

//===--- Method bodies & exception handling -------------------------------===//

enum class ExceptionClauseKind : uint32_t {
  Catch = 0x0000,
  Filter = 0x0001,
  Finally = 0x0002,
  Fault = 0x0004,
};

struct ExceptionClause {
  ExceptionClauseKind kind = ExceptionClauseKind::Catch;
  uint32_t tryOffset = 0;
  uint32_t tryLength = 0;
  uint32_t handlerOffset = 0;
  uint32_t handlerLength = 0;
  uint32_t classToken = 0;   // valid when kind == Catch
  uint32_t filterOffset = 0; // valid when kind == Filter
};

struct MethodBody {
  uint32_t rva = 0;
  uint32_t fileOffset = 0;
  uint16_t maxStack = 8;
  uint32_t localVarSigTok = 0;
  bool initLocals = false;
  bool isFat = false;
  llvm::ArrayRef<uint8_t> code;
  std::vector<ExceptionClause> ehClauses;
};

//===--- Portable PDB debug info ------------------------------------------===//

struct MethodDebugInfo {
  struct SeqPoint {
    uint32_t ilOffset = 0;
    uint32_t startLine = 0;
    uint32_t endLine = 0;
    uint16_t startCol = 0;
    uint16_t endCol = 0;
    std::string document;
  };
  struct LocalName {
    uint16_t index = 0;
    std::string name;
    uint32_t startOffset = 0;
    uint32_t endOffset = 0;
  };
  std::vector<SeqPoint> sequencePoints;
  std::vector<LocalName> locals;
};

//===--- PE section & CLI header ------------------------------------------===//

struct PeSection {
  std::string name;
  uint32_t virtualSize = 0;
  uint32_t virtualAddress = 0;
  uint32_t rawSize = 0;
  uint32_t rawPointer = 0;
  uint32_t characteristics = 0;
};

struct CliHeader {
  uint32_t cb = 0;
  uint16_t majorRuntimeVersion = 0;
  uint16_t minorRuntimeVersion = 0;
  uint32_t metadataRva = 0;
  uint32_t metadataSize = 0;
  uint32_t flags = 0;
  uint32_t entryPointToken = 0;
  uint32_t resourcesRva = 0;
  uint32_t resourcesSize = 0;
  uint32_t strongNameRva = 0;
  uint32_t strongNameSize = 0;
};

/// An entry inside a .NET single-file apphost bundle.
struct BundleEntry {
  std::string relativePath;
  uint64_t offset = 0;
  uint64_t size = 0;
  uint64_t compressedSize = 0;
  uint8_t type = 0; // 1=Assembly, 2=NativeBinary, 3=DepsJson, 4=RuntimeConfig, 5=Symbols
};

/// A loaded .NET assembly (ECMA-335 PE/CLI image).
class Assembly {
public:
  /// Fast check: returns true if the file is a PE with a CLI header or a .NET
  /// single-file bundle.
  static bool looksLikeDotNet(llvm::StringRef path);

  /// Load a .NET assembly from disk (supports single-file bundles by loading
  /// the main entry assembly, and loads companion/embedded Portable PDBs).
  static llvm::Expected<std::unique_ptr<Assembly>> open(llvm::StringRef path);

  /// Load a .NET assembly from an in-memory buffer.
  static llvm::Expected<std::unique_ptr<Assembly>>
  parse(std::vector<uint8_t> bytes, std::string sourceName = "<memory>");

  /// Check if `bytes` is a .NET single-file apphost bundle and list its entries.
  static bool parseSingleFileBundle(llvm::ArrayRef<uint8_t> bytes,
                                    std::vector<BundleEntry> &outEntries);

  /// Extract a single-file bundle entry's raw bytes (decompressing if needed).
  static llvm::Expected<std::vector<uint8_t>>
  extractBundleEntry(llvm::ArrayRef<uint8_t> bundleBytes,
                     const BundleEntry &entry);

  const std::string &sourcePath() const { return path; }
  const std::string &metadataVersion() const { return mdVersion; }
  bool isPE32Plus() const { return pe32Plus; }
  bool is32BitRequired() const { return (cliHeader.flags & 0x0002u) != 0; }
  bool isILOnly() const { return (cliHeader.flags & 0x0001u) != 0; }
  uint32_t pointerBits() const { return is32BitRequired() ? 32 : 64; }
  const CliHeader &cli() const { return cliHeader; }
  const std::vector<PeSection> &sections() const { return peSections; }
  const std::vector<std::string> &findings() const { return anomalyFindings; }
  const std::vector<BundleEntry> &bundleEntries() const { return bundleFiles; }
  llvm::ArrayRef<uint8_t> rawBytes() const { return fileBytes; }

  /// Convert an RVA to a file offset, or std::nullopt if out of range.
  std::optional<uint32_t> rvaToFileOffset(uint32_t rva) const;

  /// Read a slice of bytes at an RVA (bounds-checked against section & file).
  llvm::ArrayRef<uint8_t> sliceAtRva(uint32_t rva, size_t maxLen) const;

  //===--- Heap accessors -------------------------------------------------===//
  llvm::StringRef getString(uint32_t offset) const;
  std::string getUserString(uint32_t offset) const;
  llvm::ArrayRef<uint8_t> getBlob(uint32_t offset) const;
  std::string getGuidHex(uint32_t index1Based) const;

  /// Enumerate all non-empty user strings in `#US` as (token, utf8_text).
  std::vector<std::pair<uint32_t, std::string>> allUserStrings() const;

  //===--- Table accessors (1-based RIDs; index 0 is unused) --------------===//
  const std::vector<ModuleRow> &modules() const { return moduleTable; }
  const std::vector<AssemblyRow> &assemblies() const { return assemblyTable; }
  const std::vector<AssemblyRefRow> &assemblyRefs() const { return assemblyRefTable; }
  const std::vector<TypeRefRow> &typeRefs() const { return typeRefTable; }
  const std::vector<TypeDefRow> &typeDefs() const { return typeDefTable; }
  const std::vector<FieldRow> &fields() const { return fieldTable; }
  const std::vector<MethodDefRow> &methods() const { return methodTable; }
  const std::vector<ParamRow> &params() const { return paramTable; }
  const std::vector<InterfaceImplRow> &interfaceImpls() const { return interfaceImplTable; }
  const std::vector<MemberRefRow> &memberRefs() const { return memberRefTable; }
  const std::vector<ConstantRow> &constants() const { return constantTable; }
  const std::vector<CustomAttributeRow> &customAttributes() const { return customAttrTable; }
  const std::vector<StandAloneSigRow> &standAloneSigs() const { return standAloneSigTable; }
  const std::vector<PropertyRow> &properties() const { return propertyTable; }
  const std::vector<EventRow> &events() const { return eventTable; }
  const std::vector<MethodSemanticsRow> &methodSemantics() const { return methodSemanticsTable; }
  const std::vector<ModuleRefRow> &moduleRefs() const { return moduleRefTable; }
  const std::vector<TypeSpecRow> &typeSpecs() const { return typeSpecTable; }
  const std::vector<ImplMapRow> &implMaps() const { return implMapTable; }
  const std::vector<FieldRVARow> &fieldRVAs() const { return fieldRVATable; }
  const std::vector<ManifestResourceRow> &manifestResources() const { return manifestResourceTable; }
  const std::vector<NestedClassRow> &nestedClasses() const { return nestedClassTable; }
  const std::vector<GenericParamRow> &genericParams() const { return genericParamTable; }
  const std::vector<MethodSpecRow> &methodSpecs() const { return methodSpecTable; }

  /// Assembly name (from Assembly table, or Module name, or filename).
  std::string assemblyName() const;

  /// Full type name for a TypeDef RID (including nested enclosing types).
  std::string typeDefFullName(uint32_t rid) const;

  /// Generic parameter names for a TypeDef or MethodDef token.
  std::vector<std::string> genericParamNames(uint32_t ownerToken) const;

  /// Resolve any metadata token to a human-readable IL or C# reference string.
  std::string formatTokenIL(uint32_t token) const;
  std::string formatTokenCSharp(uint32_t token) const;

  /// Decode the signature of a MethodDef (1-based RID).
  bool decodeMethodDefSig(uint32_t rid, MethodSig &out) const;
  /// Decode the signature of a MemberRef (1-based RID) as a method or field.
  bool decodeMemberRefMethodSig(uint32_t rid, MethodSig &out) const;
  bool decodeMemberRefFieldSig(uint32_t rid, FieldSig &out) const;
  /// Decode the signature of a Field (1-based RID).
  bool decodeFieldDefSig(uint32_t rid, FieldSig &out) const;
  /// Decode the locals of a StandAloneSig token (0x11xxxxxx).
  bool decodeLocals(uint32_t standAloneSigTok, LocalVarSig &out) const;

  /// Parse a method body for a MethodDef RID (1-based). Returns std::nullopt
  /// if the method has no IL body (abstract, extern, native, RVA == 0).
  std::optional<MethodBody> readMethodBody(uint32_t methodRid) const;

  /// Read embedded resource data for a ManifestResource row (1-based RID).
  llvm::ArrayRef<uint8_t> readResourceData(uint32_t resourceRid) const;

  /// Portable PDB debug info for a MethodDef RID (1-based), if loaded.
  const MethodDebugInfo *debugInfoForMethod(uint32_t methodRid) const;

  /// Load a Portable PDB from raw bytes (either companion .pdb or embedded).
  bool loadPortablePdb(llvm::ArrayRef<uint8_t> pdbBytes);

  /// Look up P/Invoke ImplMap row for a MethodDef RID (1-based).
  const ImplMapRow *pinvokeForMethod(uint32_t methodRid) const;

  /// Look up Constant row for a Field/Param/Property token.
  const ConstantRow *constantForToken(uint32_t parentTok) const;

private:
  Assembly() = default;
  llvm::Error parsePE();
  llvm::Error parseMetadata();
  llvm::Error parseTables(llvm::ArrayRef<uint8_t> stream);
  void postProcessTables();
  void tryLoadEmbeddedPdb();

  std::string path;
  std::vector<uint8_t> fileBytes;
  bool pe32Plus = false;
  uint32_t debugDirRva = 0;
  uint32_t debugDirSize = 0;
  CliHeader cliHeader;
  std::vector<PeSection> peSections;
  std::vector<BundleEntry> bundleFiles;
  std::vector<std::string> anomalyFindings;

  std::string mdVersion;
  llvm::ArrayRef<uint8_t> stringsHeap;
  llvm::ArrayRef<uint8_t> usHeap;
  llvm::ArrayRef<uint8_t> blobHeap;
  llvm::ArrayRef<uint8_t> guidHeap;
  llvm::ArrayRef<uint8_t> tablesStream;

  std::vector<ModuleRow> moduleTable;
  std::vector<AssemblyRow> assemblyTable;
  std::vector<AssemblyRefRow> assemblyRefTable;
  std::vector<TypeRefRow> typeRefTable;
  std::vector<TypeDefRow> typeDefTable;
  std::vector<FieldRow> fieldTable;
  std::vector<MethodDefRow> methodTable;
  std::vector<ParamRow> paramTable;
  std::vector<InterfaceImplRow> interfaceImplTable;
  std::vector<MemberRefRow> memberRefTable;
  std::vector<ConstantRow> constantTable;
  std::vector<CustomAttributeRow> customAttrTable;
  std::vector<StandAloneSigRow> standAloneSigTable;
  std::vector<PropertyRow> propertyTable;
  std::vector<EventRow> eventTable;
  std::vector<MethodSemanticsRow> methodSemanticsTable;
  std::vector<ModuleRefRow> moduleRefTable;
  std::vector<TypeSpecRow> typeSpecTable;
  std::vector<ImplMapRow> implMapTable;
  std::vector<FieldRVARow> fieldRVATable;
  std::vector<ManifestResourceRow> manifestResourceTable;
  std::vector<NestedClassRow> nestedClassTable;
  std::vector<GenericParamRow> genericParamTable;
  std::vector<MethodSpecRow> methodSpecTable;

  std::map<uint32_t, MethodDebugInfo> methodDebugMap;
  std::map<uint32_t, size_t> pinvokeByMethodRid;
  std::map<uint32_t, size_t> constantByParentTok;
};

} // namespace kraftwerk::clr

#endif
