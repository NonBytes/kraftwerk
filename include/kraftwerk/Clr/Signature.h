//===- Signature.h - ECMA-335 signature & type representation ----*- C++ -*-===//
//
// Decodes ECMA-335 II.23.2 compressed integers and metadata signature blobs
// (MethodDefSig, MemberRefSig, FieldSig, LocalVarSig, PropertySig, TypeSpec,
// MethodSpec) into a structured type model with IL and C# formatting.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_CLR_SIGNATURE_H
#define KRAFTWERK_CLR_SIGNATURE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kraftwerk::clr {

class Assembly;

/// ECMA-335 II.23.1.16 Element types used in signatures.
enum class ElementType : uint8_t {
  End = 0x00,
  Void = 0x01,
  Boolean = 0x02,
  Char = 0x03,
  I1 = 0x04,
  U1 = 0x05,
  I2 = 0x06,
  U2 = 0x07,
  I4 = 0x08,
  U4 = 0x09,
  I8 = 0x0A,
  U8 = 0x0B,
  R4 = 0x0C,
  R8 = 0x0D,
  String = 0x0E,
  Ptr = 0x0F,
  ByRef = 0x10,
  ValueType = 0x11,
  Class = 0x12,
  Var = 0x13,          // Class generic parameter !N
  Array = 0x14,        // General multi-dimensional array
  GenericInst = 0x15,  // Generic instantiation
  TypedByRef = 0x16,
  I = 0x18,            // System.IntPtr (native int)
  U = 0x19,            // System.UIntPtr (native unsigned int)
  FnPtr = 0x1B,
  Object = 0x1C,
  SZArray = 0x1D,      // Single-dimensional zero-based array T[]
  MVar = 0x1E,         // Method generic parameter !!N
  CModReqd = 0x1F,
  CModOpt = 0x20,
  Internal = 0x21,
  Modifier = 0x40,
  Sentinel = 0x41,
  Pinned = 0x45,
};

struct ClrType;
using ClrTypePtr = std::shared_ptr<ClrType>;

struct ArrayShape {
  uint32_t rank = 1;
  std::vector<uint32_t> sizes;
  std::vector<int32_t> loBounds;
};

struct MethodSig {
  uint8_t callingConv = 0; // raw first byte
  bool hasThis = false;
  bool explicitThis = false;
  bool isGeneric = false;
  uint32_t genericParamCount = 0;
  ClrTypePtr returnType;
  std::vector<ClrTypePtr> params;
  std::vector<ClrTypePtr> varargParams;

  std::string formatIL(const Assembly *asmRef = nullptr) const;
  std::string formatCSharp(const Assembly *asmRef = nullptr) const;
};

struct ClrType {
  ElementType kind = ElementType::Void;
  uint32_t typeToken = 0;       // For Class / ValueType (decoded TypeDef/Ref/Spec token)
  uint32_t genericIndex = 0;    // For Var (!N) / MVar (!!N)
  bool isPinned = false;
  bool isByRef = false;
  ClrTypePtr element;           // For Ptr, ByRef, SZArray, Array, GenericInst base
  std::vector<ClrTypePtr> genericArgs; // For GenericInst
  ArrayShape arrayShape;        // For Array
  std::shared_ptr<MethodSig> fnPtrSig; // For FnPtr

  bool isVoid() const { return kind == ElementType::Void; }
  bool isPrimitiveInt() const;
  bool isFloat() const {
    return kind == ElementType::R4 || kind == ElementType::R8;
  }
  bool isValueType() const;
  bool isReferenceType() const;
  bool isManagedPtr() const { return kind == ElementType::ByRef; }
  bool isUnmanagedPtr() const { return kind == ElementType::Ptr; }

  /// Format in IL style (e.g. "int32", "string", "class [System.Runtime]System.Object").
  std::string formatIL(const Assembly *asmRef = nullptr) const;
  /// Format in C# style (e.g. "int", "string", "List<int>", "ref int", "byte[]").
  std::string formatCSharp(const Assembly *asmRef = nullptr,
                           llvm::ArrayRef<std::string> typeGenParams = {},
                           llvm::ArrayRef<std::string> methodGenParams = {}) const;

  static ClrTypePtr makePrimitive(ElementType kind);
  static ClrTypePtr makeClass(uint32_t token, bool isValueType = false);
  static ClrTypePtr makeSZArray(ClrTypePtr elem);
  static ClrTypePtr makeByRef(ClrTypePtr elem);
  static ClrTypePtr makePtr(ClrTypePtr elem);
};

struct FieldSig {
  ClrTypePtr type;
};

struct LocalVarSig {
  std::vector<ClrTypePtr> locals;
};

struct PropertySig {
  bool hasThis = false;
  ClrTypePtr type;
  std::vector<ClrTypePtr> params;
};

struct MethodSpecSig {
  std::vector<ClrTypePtr> genericArgs;
};

/// Cursor for reading ECMA-335 compressed metadata blobs.
class BlobReader {
public:
  explicit BlobReader(llvm::ArrayRef<uint8_t> data) : data(data) {}

  bool eof() const { return pos >= data.size(); }
  size_t remaining() const { return pos <= data.size() ? data.size() - pos : 0; }
  size_t offset() const { return pos; }

  bool readU8(uint8_t &out);
  bool readCompressedUInt(uint32_t &out);
  bool readCompressedInt(int32_t &out);

  /// Decode a TypeDefOrRefOrSpecEncoded compressed integer into a metadata token.
  bool readTypeDefOrRefOrSpecToken(uint32_t &outToken);

private:
  llvm::ArrayRef<uint8_t> data;
  size_t pos = 0;
};

/// Decode signatures from raw #Blob bytes. Returns false on truncated/malformed input.
bool decodeType(BlobReader &r, ClrTypePtr &out, unsigned depth = 0);
bool decodeMethodSig(llvm::ArrayRef<uint8_t> blob, MethodSig &out);
bool decodeFieldSig(llvm::ArrayRef<uint8_t> blob, FieldSig &out);
bool decodeLocalVarSig(llvm::ArrayRef<uint8_t> blob, LocalVarSig &out);
bool decodePropertySig(llvm::ArrayRef<uint8_t> blob, PropertySig &out);
bool decodeTypeSpec(llvm::ArrayRef<uint8_t> blob, ClrTypePtr &out);
bool decodeMethodSpec(llvm::ArrayRef<uint8_t> blob, MethodSpecSig &out);

} // namespace kraftwerk::clr

#endif
