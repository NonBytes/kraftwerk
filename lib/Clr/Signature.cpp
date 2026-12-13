//===- Signature.cpp - ECMA-335 signature & type decoder ---------*- C++ -*-===//

#include "kraftwerk/Clr/Signature.h"
#include "kraftwerk/Clr/Assembly.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <sstream>

namespace kraftwerk::clr {

bool BlobReader::readU8(uint8_t &out) {
  if (pos >= data.size())
    return false;
  out = data[pos++];
  return true;
}

bool BlobReader::readCompressedUInt(uint32_t &out) {
  if (pos >= data.size())
    return false;
  uint8_t b0 = data[pos++];
  if ((b0 & 0x80u) == 0) {
    out = b0;
    return true;
  }
  if ((b0 & 0xC0u) == 0x80u) {
    if (pos >= data.size())
      return false;
    uint8_t b1 = data[pos++];
    out = (static_cast<uint32_t>(b0 & 0x3Fu) << 8) | b1;
    return true;
  }
  if ((b0 & 0xE0u) == 0xC0u) {
    if (pos + 3 > data.size())
      return false;
    uint8_t b1 = data[pos++];
    uint8_t b2 = data[pos++];
    uint8_t b3 = data[pos++];
    out = (static_cast<uint32_t>(b0 & 0x1Fu) << 24) |
          (static_cast<uint32_t>(b1) << 16) |
          (static_cast<uint32_t>(b2) << 8) | b3;
    return true;
  }
  return false;
}

bool BlobReader::readCompressedInt(int32_t &out) {
  if (pos >= data.size())
    return false;
  uint8_t b0 = data[pos];
  uint32_t u = 0;
  if (!readCompressedUInt(u))
    return false;
  bool neg = (u & 1u) != 0;
  u >>= 1;
  if (!neg) {
    out = static_cast<int32_t>(u);
    return true;
  }
  if ((b0 & 0x80u) == 0) {
    out = static_cast<int32_t>(u) - 64;
  } else if ((b0 & 0xC0u) == 0x80u) {
    out = static_cast<int32_t>(u) - 8192;
  } else {
    out = static_cast<int32_t>(u) - 0x10000000;
  }
  return true;
}

bool BlobReader::readTypeDefOrRefOrSpecToken(uint32_t &outToken) {
  uint32_t coded = 0;
  if (!readCompressedUInt(coded))
    return false;
  uint32_t rid = coded >> 2;
  switch (coded & 3u) {
  case 0:
    outToken = makeToken(TableId::TypeDef, rid);
    return true;
  case 1:
    outToken = makeToken(TableId::TypeRef, rid);
    return true;
  case 2:
    outToken = makeToken(TableId::TypeSpec, rid);
    return true;
  default:
    return false;
  }
}

bool ClrType::isPrimitiveInt() const {
  switch (kind) {
  case ElementType::Boolean:
  case ElementType::Char:
  case ElementType::I1:
  case ElementType::U1:
  case ElementType::I2:
  case ElementType::U2:
  case ElementType::I4:
  case ElementType::U4:
  case ElementType::I8:
  case ElementType::U8:
  case ElementType::I:
  case ElementType::U:
    return true;
  default:
    return false;
  }
}

bool ClrType::isValueType() const {
  if (isPrimitiveInt() || isFloat() || kind == ElementType::ValueType ||
      kind == ElementType::TypedByRef)
    return true;
  if (kind == ElementType::GenericInst && element &&
      element->kind == ElementType::ValueType)
    return true;
  return false;
}

bool ClrType::isReferenceType() const {
  switch (kind) {
  case ElementType::String:
  case ElementType::Object:
  case ElementType::Class:
  case ElementType::SZArray:
  case ElementType::Array:
    return true;
  case ElementType::GenericInst:
    return element && element->kind == ElementType::Class;
  default:
    return false;
  }
}

ClrTypePtr ClrType::makePrimitive(ElementType kind) {
  auto t = std::make_shared<ClrType>();
  t->kind = kind;
  return t;
}

ClrTypePtr ClrType::makeClass(uint32_t token, bool isVal) {
  auto t = std::make_shared<ClrType>();
  t->kind = isVal ? ElementType::ValueType : ElementType::Class;
  t->typeToken = token;
  return t;
}

ClrTypePtr ClrType::makeSZArray(ClrTypePtr elem) {
  auto t = std::make_shared<ClrType>();
  t->kind = ElementType::SZArray;
  t->element = std::move(elem);
  return t;
}

ClrTypePtr ClrType::makeByRef(ClrTypePtr elem) {
  auto t = std::make_shared<ClrType>();
  t->kind = ElementType::ByRef;
  t->isByRef = true;
  t->element = std::move(elem);
  return t;
}

ClrTypePtr ClrType::makePtr(ClrTypePtr elem) {
  auto t = std::make_shared<ClrType>();
  t->kind = ElementType::Ptr;
  t->element = std::move(elem);
  return t;
}

static std::string stripGenericArity(std::string name) {
  size_t tick = name.find('`');
  if (tick != std::string::npos)
    name.resize(tick);
  return name;
}

static std::string shortCSharpTypeName(const std::string &full) {
  if (full == "System.Void") return "void";
  if (full == "System.Boolean") return "bool";
  if (full == "System.Char") return "char";
  if (full == "System.SByte") return "sbyte";
  if (full == "System.Byte") return "byte";
  if (full == "System.Int16") return "short";
  if (full == "System.UInt16") return "ushort";
  if (full == "System.Int32") return "int";
  if (full == "System.UInt32") return "uint";
  if (full == "System.Int64") return "long";
  if (full == "System.UInt64") return "ulong";
  if (full == "System.Single") return "float";
  if (full == "System.Double") return "double";
  if (full == "System.String") return "string";
  if (full == "System.Object") return "object";
  if (full == "System.IntPtr") return "nint";
  if (full == "System.UIntPtr") return "nuint";
  if (full == "System.Decimal") return "decimal";
  // Trim System. prefix for common BCL types
  if (llvm::StringRef(full).starts_with("System.") &&
      full.find('.', 7) == std::string::npos)
    return full.substr(7);
  return full;
}

std::string ClrType::formatIL(const Assembly *asmRef) const {
  std::string s;
  switch (kind) {
  case ElementType::Void: s = "void"; break;
  case ElementType::Boolean: s = "bool"; break;
  case ElementType::Char: s = "char"; break;
  case ElementType::I1: s = "int8"; break;
  case ElementType::U1: s = "uint8"; break;
  case ElementType::I2: s = "int16"; break;
  case ElementType::U2: s = "uint16"; break;
  case ElementType::I4: s = "int32"; break;
  case ElementType::U4: s = "uint32"; break;
  case ElementType::I8: s = "int64"; break;
  case ElementType::U8: s = "uint64"; break;
  case ElementType::R4: s = "float32"; break;
  case ElementType::R8: s = "float64"; break;
  case ElementType::String: s = "string"; break;
  case ElementType::Object: s = "object"; break;
  case ElementType::I: s = "native int"; break;
  case ElementType::U: s = "native uint"; break;
  case ElementType::TypedByRef: s = "typedref"; break;
  case ElementType::Ptr:
    s = (element ? element->formatIL(asmRef) : "void") + "*";
    break;
  case ElementType::ByRef:
    s = (element ? element->formatIL(asmRef) : "void") + "&";
    break;
  case ElementType::SZArray:
    s = (element ? element->formatIL(asmRef) : "object") + "[]";
    break;
  case ElementType::Array: {
    s = (element ? element->formatIL(asmRef) : "object") + "[";
    for (uint32_t i = 0; i < arrayShape.rank; ++i) {
      if (i) s += ",";
    }
    s += "]";
    break;
  }
  case ElementType::Class:
    s = "class " + (asmRef ? asmRef->formatTokenIL(typeToken)
                           : ("0x" + llvm::utohexstr(typeToken)));
    break;
  case ElementType::ValueType:
    s = "valuetype " + (asmRef ? asmRef->formatTokenIL(typeToken)
                               : ("0x" + llvm::utohexstr(typeToken)));
    break;
  case ElementType::Var:
    s = "!" + std::to_string(genericIndex);
    break;
  case ElementType::MVar:
    s = "!!" + std::to_string(genericIndex);
    break;
  case ElementType::GenericInst: {
    s = element ? element->formatIL(asmRef) : "object";
    s += "<";
    for (size_t i = 0; i < genericArgs.size(); ++i) {
      if (i) s += ", ";
      s += genericArgs[i] ? genericArgs[i]->formatIL(asmRef) : "?";
    }
    s += ">";
    break;
  }
  case ElementType::FnPtr:
    s = "method " + (fnPtrSig ? fnPtrSig->formatIL(asmRef) : "void *()");
    break;
  default:
    s = "/*unknown*/";
    break;
  }
  if (isPinned)
    s += " pinned";
  return s;
}

std::string ClrType::formatCSharp(const Assembly *asmRef,
                                  llvm::ArrayRef<std::string> typeGenParams,
                                  llvm::ArrayRef<std::string> methodGenParams) const {
  switch (kind) {
  case ElementType::Void: return "void";
  case ElementType::Boolean: return "bool";
  case ElementType::Char: return "char";
  case ElementType::I1: return "sbyte";
  case ElementType::U1: return "byte";
  case ElementType::I2: return "short";
  case ElementType::U2: return "ushort";
  case ElementType::I4: return "int";
  case ElementType::U4: return "uint";
  case ElementType::I8: return "long";
  case ElementType::U8: return "ulong";
  case ElementType::R4: return "float";
  case ElementType::R8: return "double";
  case ElementType::String: return "string";
  case ElementType::Object: return "object";
  case ElementType::I: return "nint";
  case ElementType::U: return "nuint";
  case ElementType::TypedByRef: return "TypedReference";
  case ElementType::Ptr:
    return (element ? element->formatCSharp(asmRef, typeGenParams, methodGenParams) : "void") + "*";
  case ElementType::ByRef:
    return "ref " + (element ? element->formatCSharp(asmRef, typeGenParams, methodGenParams) : "object");
  case ElementType::SZArray:
    return (element ? element->formatCSharp(asmRef, typeGenParams, methodGenParams) : "object") + "[]";
  case ElementType::Array: {
    std::string s = (element ? element->formatCSharp(asmRef, typeGenParams, methodGenParams) : "object") + "[";
    for (uint32_t i = 1; i < arrayShape.rank; ++i)
      s += ",";
    s += "]";
    return s;
  }
  case ElementType::Class:
  case ElementType::ValueType: {
    std::string raw = asmRef ? asmRef->formatTokenCSharp(typeToken)
                             : ("T_" + llvm::utohexstr(typeToken));
    return shortCSharpTypeName(raw);
  }
  case ElementType::Var:
    if (genericIndex < typeGenParams.size() && !typeGenParams[genericIndex].empty())
      return typeGenParams[genericIndex];
    return "T" + std::to_string(genericIndex);
  case ElementType::MVar:
    if (genericIndex < methodGenParams.size() && !methodGenParams[genericIndex].empty())
      return methodGenParams[genericIndex];
    return "M" + std::to_string(genericIndex);
  case ElementType::GenericInst: {
    std::string base = element ? element->formatCSharp(asmRef, typeGenParams, methodGenParams) : "object";
    base = stripGenericArity(base);
    if (base == "Nullable" && genericArgs.size() == 1 && genericArgs[0])
      return genericArgs[0]->formatCSharp(asmRef, typeGenParams, methodGenParams) + "?";
    std::string s = base + "<";
    for (size_t i = 0; i < genericArgs.size(); ++i) {
      if (i) s += ", ";
      s += genericArgs[i] ? genericArgs[i]->formatCSharp(asmRef, typeGenParams, methodGenParams) : "?";
    }
    s += ">";
    return s;
  }
  case ElementType::FnPtr:
    return "delegate*<" + (fnPtrSig ? fnPtrSig->formatCSharp(asmRef) : "void") + ">";
  default:
    return "object";
  }
}

std::string MethodSig::formatIL(const Assembly *asmRef) const {
  std::string s;
  if (hasThis) s += "instance ";
  s += returnType ? returnType->formatIL(asmRef) : "void";
  s += "(";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i) s += ", ";
    s += params[i] ? params[i]->formatIL(asmRef) : "?";
  }
  if (!varargParams.empty()) {
    if (!params.empty()) s += ", ";
    s += "...";
    for (const auto &p : varargParams) {
      s += ", ";
      s += p ? p->formatIL(asmRef) : "?";
    }
  }
  s += ")";
  return s;
}

std::string MethodSig::formatCSharp(const Assembly *asmRef) const {
  std::string s = returnType ? returnType->formatCSharp(asmRef) : "void";
  s += "(";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i) s += ", ";
    s += params[i] ? params[i]->formatCSharp(asmRef) : "object";
  }
  s += ")";
  return s;
}

//===--- Signature decoders -----------------------------------------------===//

static void skipCustomMods(BlobReader &r, bool &pinned, bool &byRef) {
  while (!r.eof()) {
    size_t saved = r.offset();
    uint8_t b = 0;
    if (!r.readU8(b))
      return;
    if (b == static_cast<uint8_t>(ElementType::CModReqd) ||
        b == static_cast<uint8_t>(ElementType::CModOpt)) {
      uint32_t tok = 0;
      if (!r.readTypeDefOrRefOrSpecToken(tok))
        return;
      continue;
    }
    if (b == static_cast<uint8_t>(ElementType::Pinned)) {
      pinned = true;
      continue;
    }
    if (b == static_cast<uint8_t>(ElementType::ByRef)) {
      byRef = true;
      continue;
    }
    // Rewind by creating a fresh position isn't needed if we peek; instead
    // handle it cleanly below.
    (void)saved;
    break;
  }
}

bool decodeType(BlobReader &r, ClrTypePtr &out, unsigned depth) {
  if (depth > 32)
    return false;

  bool pinned = false;
  bool byRef = false;
  uint8_t b = 0;
  while (true) {
    if (!r.readU8(b))
      return false;
    auto et = static_cast<ElementType>(b);
    if (et == ElementType::CModReqd || et == ElementType::CModOpt) {
      uint32_t tok = 0;
      if (!r.readTypeDefOrRefOrSpecToken(tok))
        return false;
      continue;
    }
    if (et == ElementType::Pinned) {
      pinned = true;
      continue;
    }
    if (et == ElementType::ByRef) {
      byRef = true;
      continue;
    }
    break;
  }

  auto t = std::make_shared<ClrType>();
  t->kind = static_cast<ElementType>(b);

  switch (t->kind) {
  case ElementType::Void:
  case ElementType::Boolean:
  case ElementType::Char:
  case ElementType::I1:
  case ElementType::U1:
  case ElementType::I2:
  case ElementType::U2:
  case ElementType::I4:
  case ElementType::U4:
  case ElementType::I8:
  case ElementType::U8:
  case ElementType::R4:
  case ElementType::R8:
  case ElementType::String:
  case ElementType::Object:
  case ElementType::I:
  case ElementType::U:
  case ElementType::TypedByRef:
    break;

  case ElementType::Class:
  case ElementType::ValueType:
    if (!r.readTypeDefOrRefOrSpecToken(t->typeToken))
      return false;
    break;

  case ElementType::Ptr:
  case ElementType::SZArray:
    if (!decodeType(r, t->element, depth + 1))
      return false;
    break;

  case ElementType::Var:
  case ElementType::MVar:
    if (!r.readCompressedUInt(t->genericIndex))
      return false;
    break;

  case ElementType::GenericInst: {
    if (!decodeType(r, t->element, depth + 1))
      return false;
    uint32_t argCount = 0;
    if (!r.readCompressedUInt(argCount) || argCount > 256)
      return false;
    t->genericArgs.reserve(argCount);
    for (uint32_t i = 0; i < argCount; ++i) {
      ClrTypePtr arg;
      if (!decodeType(r, arg, depth + 1))
        return false;
      t->genericArgs.push_back(std::move(arg));
    }
    break;
  }

  case ElementType::Array: {
    if (!decodeType(r, t->element, depth + 1))
      return false;
    if (!r.readCompressedUInt(t->arrayShape.rank))
      return false;
    uint32_t numSizes = 0;
    if (!r.readCompressedUInt(numSizes) || numSizes > 64)
      return false;
    t->arrayShape.sizes.resize(numSizes);
    for (uint32_t i = 0; i < numSizes; ++i) {
      if (!r.readCompressedUInt(t->arrayShape.sizes[i]))
        return false;
    }
    uint32_t numLo = 0;
    if (!r.readCompressedUInt(numLo) || numLo > 64)
      return false;
    t->arrayShape.loBounds.resize(numLo);
    for (uint32_t i = 0; i < numLo; ++i) {
      if (!r.readCompressedInt(t->arrayShape.loBounds[i]))
        return false;
    }
    break;
  }

  case ElementType::FnPtr: {
    auto sig = std::make_shared<MethodSig>();
    // Decode inline method sig from current reader position
    uint8_t cc = 0;
    if (!r.readU8(cc))
      return false;
    sig->callingConv = cc;
    sig->hasThis = (cc & 0x20u) != 0;
    sig->explicitThis = (cc & 0x40u) != 0;
    sig->isGeneric = (cc & 0x10u) != 0;
    if (sig->isGeneric && !r.readCompressedUInt(sig->genericParamCount))
      return false;
    uint32_t pCount = 0;
    if (!r.readCompressedUInt(pCount) || pCount > 512)
      return false;
    if (!decodeType(r, sig->returnType, depth + 1))
      return false;
    sig->params.reserve(pCount);
    for (uint32_t i = 0; i < pCount; ++i) {
      ClrTypePtr pt;
      if (!decodeType(r, pt, depth + 1))
        return false;
      sig->params.push_back(std::move(pt));
    }
    t->fnPtrSig = std::move(sig);
    break;
  }

  default:
    return false;
  }

  if (byRef) {
    auto br = ClrType::makeByRef(std::move(t));
    br->isPinned = pinned;
    out = std::move(br);
  } else {
    t->isPinned = pinned;
    out = std::move(t);
  }
  return true;
}

bool decodeMethodSig(llvm::ArrayRef<uint8_t> blob, MethodSig &out) {
  BlobReader r(blob);
  uint8_t cc = 0;
  if (!r.readU8(cc))
    return false;
  // Field sig has 0x06, Local sig 0x07, Property 0x08/0x28
  if ((cc & 0x0Fu) == 0x06 || (cc & 0x0Fu) == 0x07 || (cc & 0x0Fu) == 0x08)
    return false;
  out.callingConv = cc;
  out.hasThis = (cc & 0x20u) != 0;
  out.explicitThis = (cc & 0x40u) != 0;
  out.isGeneric = (cc & 0x10u) != 0;
  out.genericParamCount = 0;
  if (out.isGeneric) {
    if (!r.readCompressedUInt(out.genericParamCount))
      return false;
  }
  uint32_t paramCount = 0;
  if (!r.readCompressedUInt(paramCount) || paramCount > 2048)
    return false;
  if (!decodeType(r, out.returnType))
    return false;
  out.params.clear();
  out.varargParams.clear();
  bool inVararg = false;
  for (uint32_t i = 0; i < paramCount; ++i) {
    // Check for SENTINEL (0x41)
    if (!r.eof()) {
      BlobReader peek = r;
      uint8_t b = 0;
      if (peek.readU8(b) && b == static_cast<uint8_t>(ElementType::Sentinel)) {
        r.readU8(b);
        inVararg = true;
      }
    }
    ClrTypePtr pt;
    if (!decodeType(r, pt))
      return false;
    if (inVararg)
      out.varargParams.push_back(std::move(pt));
    else
      out.params.push_back(std::move(pt));
  }
  return true;
}

bool decodeFieldSig(llvm::ArrayRef<uint8_t> blob, FieldSig &out) {
  BlobReader r(blob);
  uint8_t tag = 0;
  if (!r.readU8(tag) || tag != 0x06)
    return false;
  return decodeType(r, out.type);
}

bool decodeLocalVarSig(llvm::ArrayRef<uint8_t> blob, LocalVarSig &out) {
  BlobReader r(blob);
  uint8_t tag = 0;
  if (!r.readU8(tag) || tag != 0x07)
    return false;
  uint32_t count = 0;
  if (!r.readCompressedUInt(count) || count > 65535)
    return false;
  out.locals.clear();
  out.locals.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    ClrTypePtr lt;
    if (!decodeType(r, lt))
      return false;
    out.locals.push_back(std::move(lt));
  }
  return true;
}

bool decodePropertySig(llvm::ArrayRef<uint8_t> blob, PropertySig &out) {
  BlobReader r(blob);
  uint8_t tag = 0;
  if (!r.readU8(tag) || (tag & 0x0Fu) != 0x08)
    return false;
  out.hasThis = (tag & 0x20u) != 0;
  uint32_t paramCount = 0;
  if (!r.readCompressedUInt(paramCount) || paramCount > 256)
    return false;
  if (!decodeType(r, out.type))
    return false;
  out.params.clear();
  out.params.reserve(paramCount);
  for (uint32_t i = 0; i < paramCount; ++i) {
    ClrTypePtr pt;
    if (!decodeType(r, pt))
      return false;
    out.params.push_back(std::move(pt));
  }
  return true;
}

bool decodeTypeSpec(llvm::ArrayRef<uint8_t> blob, ClrTypePtr &out) {
  BlobReader r(blob);
  return decodeType(r, out);
}

bool decodeMethodSpec(llvm::ArrayRef<uint8_t> blob, MethodSpecSig &out) {
  BlobReader r(blob);
  uint8_t tag = 0;
  if (!r.readU8(tag) || tag != 0x0A)
    return false;
  uint32_t count = 0;
  if (!r.readCompressedUInt(count) || count > 256)
    return false;
  out.genericArgs.clear();
  out.genericArgs.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    ClrTypePtr arg;
    if (!decodeType(r, arg))
      return false;
    out.genericArgs.push_back(std::move(arg));
  }
  return true;
}

} // namespace kraftwerk::clr
