//===- ClrOps.td - .NET CLR typed SSA dialect ----------------*- tablegen -*-===//
//
// `clr` models managed .NET operations (objects, value types, managed pointers,
// fields, arrays, calls, boxing, casts, checked arithmetic, and explicit
// exceptions including catch/finally/fault/filter), while unchecked scalar
// arithmetic and control flow use MLIR's `arith`, `cf`, and `func` dialects.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_DIALECT_CLR_CLROPS_TD
#define KRAFTWERK_DIALECT_CLR_CLROPS_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Clr_Dialect : Dialect {
  let name = "clr";
  let summary = ".NET CLR typed SSA lifting dialect";
  let cppNamespace = "::kraftwerk::clrir";
  let useDefaultTypePrinterParser = 1;
  let extraClassDeclaration = [{
    void registerTypes();
  }];
}

class Clr_Op<string mnemonic, list<Trait> traits = []>
    : Op<Clr_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

def Clr_RefType : TypeDef<Clr_Dialect, "Ref"> {
  let mnemonic = "ref";
  let summary = "managed object reference";
  let parameters = (ins StringRefParameter<"CLR type name">:$typeName);
  let assemblyFormat = "`<` $typeName `>`";
}

def Clr_ValueType : TypeDef<Clr_Dialect, "Value"> {
  let mnemonic = "value";
  let summary = "CLR value type (struct)";
  let parameters = (ins StringRefParameter<"CLR type name">:$typeName);
  let assemblyFormat = "`<` $typeName `>`";
}

def Clr_ByRefType : TypeDef<Clr_Dialect, "ByRef"> {
  let mnemonic = "byref";
  let summary = "managed pointer (ref/out/in)";
  let parameters = (ins StringRefParameter<"pointee CLR type">:$pointee);
  let assemblyFormat = "`<` $pointee `>`";
}

def Clr_PtrType : TypeDef<Clr_Dialect, "Ptr"> {
  let mnemonic = "ptr";
  let summary = "unmanaged pointer";
  let parameters = (ins StringRefParameter<"pointee CLR type">:$pointee);
  let assemblyFormat = "`<` $pointee `>`";
}

def Clr_Ref : Type<CPred<"::llvm::isa<::kraftwerk::clrir::RefType>($_self)">,
                   "CLR object reference", "::kraftwerk::clrir::RefType">;
def Clr_ByRef : Type<CPred<"::llvm::isa<::kraftwerk::clrir::ByRefType>($_self)">,
                     "CLR managed pointer", "::kraftwerk::clrir::ByRefType">;

//===----------------------------------------------------------------------===//
// Constants & tokens
//===----------------------------------------------------------------------===//

def Clr_NullOp : Clr_Op<"null", [Pure]> {
  let summary = "null object reference";
  let results = (outs Clr_Ref:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Clr_LdstrOp : Clr_Op<"ldstr", [Pure]> {
  let summary = "load literal string from #US heap";
  let arguments = (ins StrAttr:$value, OptionalAttr<UI32Attr>:$token);
  let results = (outs Clr_Ref:$result);
  let assemblyFormat = "$value attr-dict `:` type($result)";
}

def Clr_LdtokenOp : Clr_Op<"ldtoken", [Pure]> {
  let summary = "load runtime handle for a metadata token";
  let arguments = (ins UI32Attr:$token, StrAttr:$symbol);
  let results = (outs AnyType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Clr_LdftnOp : Clr_Op<"ldftn", [Pure]> {
  let summary = "load method pointer (ldftn / ldvirtftn)";
  let arguments = (ins Optional<AnyType>:$obj, StrAttr:$method,
                       UI32Attr:$token, BoolAttr:$isVirtual);
  let results = (outs I64:$result);
  let assemblyFormat = "($obj^ `:` type($obj))? attr-dict";
}

def Clr_SizeofOp : Clr_Op<"sizeof", [Pure]> {
  let summary = "size of a value type";
  let arguments = (ins StrAttr:$typeName);
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict";
}

//===----------------------------------------------------------------------===//
// Locals (address-taken or promoted slots)
//===----------------------------------------------------------------------===//

def Clr_LocalAllocOp : Clr_Op<"local_alloc"> {
  let summary = "allocate a method local slot";
  let arguments = (ins UI32Attr:$index, StrAttr:$name, StrAttr:$clrType);
  let results = (outs Clr_ByRef:$slot);
  let assemblyFormat = "attr-dict `:` type($slot)";
}

def Clr_LocalLoadOp : Clr_Op<"local_load"> {
  let summary = "load from a local slot";
  let arguments = (ins Clr_ByRef:$slot);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$slot attr-dict `:` type($slot) `->` type($result)";
}

def Clr_LocalStoreOp : Clr_Op<"local_store"> {
  let summary = "store to a local slot";
  let arguments = (ins Clr_ByRef:$slot, AnyType:$value);
  let assemblyFormat = "$slot `,` $value attr-dict `:` type($slot) `,` type($value)";
}

//===----------------------------------------------------------------------===//
// Fields
//===----------------------------------------------------------------------===//

def Clr_LdfldOp : Clr_Op<"ldfld"> {
  let summary = "load instance field";
  let arguments = (ins AnyType:$obj, StrAttr:$field, UI32Attr:$token);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$obj attr-dict `:` type($obj) `->` type($result)";
}

def Clr_StfldOp : Clr_Op<"stfld"> {
  let summary = "store instance field";
  let arguments = (ins AnyType:$obj, AnyType:$value, StrAttr:$field, UI32Attr:$token);
  let assemblyFormat = "$obj `,` $value attr-dict `:` type($obj) `,` type($value)";
}

def Clr_LdfldaOp : Clr_Op<"ldflda", [Pure]> {
  let summary = "load address of instance field";
  let arguments = (ins AnyType:$obj, StrAttr:$field, UI32Attr:$token);
  let results = (outs Clr_ByRef:$result);
  let assemblyFormat = "$obj attr-dict `:` type($obj) `->` type($result)";
}

def Clr_LdsfldOp : Clr_Op<"ldsfld"> {
  let summary = "load static field";
  let arguments = (ins StrAttr:$field, UI32Attr:$token);
  let results = (outs AnyType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Clr_StsfldOp : Clr_Op<"stsfld"> {
  let summary = "store static field";
  let arguments = (ins AnyType:$value, StrAttr:$field, UI32Attr:$token);
  let assemblyFormat = "$value attr-dict `:` type($value)";
}

def Clr_LdsfldaOp : Clr_Op<"ldsflda", [Pure]> {
  let summary = "load address of static field";
  let arguments = (ins StrAttr:$field, UI32Attr:$token);
  let results = (outs Clr_ByRef:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

//===----------------------------------------------------------------------===//
// Arrays
//===----------------------------------------------------------------------===//

def Clr_NewarrOp : Clr_Op<"newarr"> {
  let summary = "allocate single-dimensional zero-based array";
  let arguments = (ins AnyType:$length, StrAttr:$elemType);
  let results = (outs Clr_Ref:$result);
  let assemblyFormat = "$length attr-dict `:` type($length) `->` type($result)";
}

def Clr_LdlenOp : Clr_Op<"ldlen"> {
  let summary = "load array length";
  let arguments = (ins AnyType:$array);
  let results = (outs I32:$length);
  let assemblyFormat = "$array attr-dict `:` type($array)";
}

def Clr_LdelemOp : Clr_Op<"ldelem"> {
  let summary = "load array element";
  let arguments = (ins AnyType:$array, AnyType:$index, StrAttr:$elemType);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$array `[` $index `]` attr-dict `:` type($array) `,` type($index) `->` type($result)";
}

def Clr_StelemOp : Clr_Op<"stelem"> {
  let summary = "store array element";
  let arguments = (ins AnyType:$array, AnyType:$index, AnyType:$value, StrAttr:$elemType);
  let assemblyFormat = "$array `[` $index `]` `,` $value attr-dict `:` type($array) `,` type($index) `,` type($value)";
}

def Clr_LdelemaOp : Clr_Op<"ldelema"> {
  let summary = "load address of array element";
  let arguments = (ins AnyType:$array, AnyType:$index, StrAttr:$elemType);
  let results = (outs Clr_ByRef:$result);
  let assemblyFormat = "$array `[` $index `]` attr-dict `:` type($array) `,` type($index) `->` type($result)";
}

//===----------------------------------------------------------------------===//
// Calls & object creation
//===----------------------------------------------------------------------===//

def Clr_CallOp : Clr_Op<"call"> {
  let summary = "managed method call (call, callvirt, newobj, calli)";
  let arguments = (ins Variadic<AnyType>:$args, StrAttr:$callee,
                       StrAttr:$kind, UI32Attr:$token,
                       OptionalAttr<StrAttr>:$constrained);
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "`(` $args `)` attr-dict `:` functional-type($args, $results)";
}

//===----------------------------------------------------------------------===//
// Boxing, casting, indirect memory, value types
//===----------------------------------------------------------------------===//

def Clr_BoxOp : Clr_Op<"box"> {
  let summary = "box a value type";
  let arguments = (ins AnyType:$value, StrAttr:$typeName);
  let results = (outs Clr_Ref:$result);
  let assemblyFormat = "$value attr-dict `:` type($value) `->` type($result)";
}

def Clr_UnboxOp : Clr_Op<"unbox"> {
  let summary = "unbox or unbox.any";
  let arguments = (ins AnyType:$obj, StrAttr:$typeName, BoolAttr:$any);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$obj attr-dict `:` type($obj) `->` type($result)";
}

def Clr_CastOp : Clr_Op<"cast"> {
  let summary = "castclass or isinst";
  let arguments = (ins AnyType:$obj, StrAttr:$typeName, BoolAttr:$isInst);
  let results = (outs Clr_Ref:$result);
  let assemblyFormat = "$obj attr-dict `:` type($obj) `->` type($result)";
}

def Clr_LdindOp : Clr_Op<"ldind"> {
  let summary = "indirect load through managed/unmanaged pointer";
  let arguments = (ins AnyType:$ptr, StrAttr:$kind);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$ptr attr-dict `:` type($ptr) `->` type($result)";
}

def Clr_StindOp : Clr_Op<"stind"> {
  let summary = "indirect store through managed/unmanaged pointer";
  let arguments = (ins AnyType:$ptr, AnyType:$value, StrAttr:$kind);
  let assemblyFormat = "$ptr `,` $value attr-dict `:` type($ptr) `,` type($value)";
}

def Clr_InitobjOp : Clr_Op<"initobj"> {
  let summary = "zero-initialize value type at managed pointer";
  let arguments = (ins AnyType:$ptr, StrAttr:$typeName);
  let assemblyFormat = "$ptr attr-dict `:` type($ptr)";
}

def Clr_LocallocOp : Clr_Op<"localloc"> {
  let summary = "stackalloc unmanaged memory";
  let arguments = (ins AnyType:$size);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$size attr-dict `:` type($size) `->` type($result)";
}

//===----------------------------------------------------------------------===//
// Checked arithmetic & conversions
//===----------------------------------------------------------------------===//

def Clr_OvfArithOp : Clr_Op<"ovf_arith"> {
  let summary = "overflow-checked integer arithmetic (add.ovf, sub.ovf, mul.ovf)";
  let arguments = (ins AnyType:$lhs, AnyType:$rhs, StrAttr:$op, BoolAttr:$isUnsigned);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
}

def Clr_ConvOp : Clr_Op<"conv", [Pure]> {
  let summary = "CLR numeric/pointer conversion";
  let arguments = (ins AnyType:$value, StrAttr:$target,
                       BoolAttr:$isUnsigned, BoolAttr:$checked);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$value attr-dict `:` type($value) `->` type($result)";
}

//===----------------------------------------------------------------------===//
// Exceptions & protected regions
//===----------------------------------------------------------------------===//

def Clr_CatchEntryOp : Clr_Op<"catch_entry"> {
  let summary = "exception object pushed on entry to a catch or filter handler";
  let arguments = (ins StrAttr:$exceptionType);
  let results = (outs Clr_Ref:$exception);
  let assemblyFormat = "attr-dict `:` type($exception)";
}

def Clr_ThrowOp : Clr_Op<"throw", [Terminator]> {
  let summary = "throw exception object";
  let arguments = (ins AnyType:$exception);
  let assemblyFormat = "$exception attr-dict `:` type($exception)";
}

def Clr_RethrowOp : Clr_Op<"rethrow", [Terminator]> {
  let summary = "rethrow current exception inside catch handler";
  let assemblyFormat = "attr-dict";
}

def Clr_LeaveOp : Clr_Op<"leave", [Terminator]> {
  let summary = "leave a protected try/catch region";
  let successors = (successor AnySuccessor:$dest);
  let assemblyFormat = "$dest attr-dict";
}

def Clr_EndfinallyOp : Clr_Op<"endfinally", [Terminator]> {
  let summary = "return from finally/fault handler";
  let assemblyFormat = "attr-dict";
}

def Clr_EndfilterOp : Clr_Op<"endfilter", [Terminator]> {
  let summary = "return filter decision (0 = continue search, 1 = execute handler)";
  let arguments = (ins AnyType:$decision);
  let assemblyFormat = "$decision attr-dict `:` type($decision)";
}

#endif
