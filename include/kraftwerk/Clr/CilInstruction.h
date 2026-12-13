//===- CilInstruction.h - ECMA-335 CIL bytecode decoder ----------*- C++ -*-===//
//
// Complete ECMA-335 Partition III opcode table and bounds-checked decoder
// for all single-byte (0x00..0xE0) and two-byte (0xFE 0x00..0x1E) CIL
// instructions, including prefixes (constrained., readonly., tail., unaligned.,
// volatile., no.).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_CLR_CILINSTRUCTION_H
#define KRAFTWERK_CLR_CILINSTRUCTION_H

#include "llvm/ADT/ArrayRef.h"

#include <cstdint>
#include <string>
#include <vector>

namespace kraftwerk::clr {

/// Operand encoding kind for CIL instructions.
enum class CilOperandKind : uint8_t {
  None,        // no operand
  ShortBr,     // int8 relative branch target (resolved to IL offset)
  Br,          // int32 relative branch target (resolved to IL offset)
  ShortI,      // int8 immediate
  I32,         // int32 immediate
  I64,         // int64 immediate
  R4,          // float32 immediate
  R8,          // float64 immediate
  ShortVar,    // uint8 local/arg index
  Var,         // uint16 local/arg index
  Switch,      // uint32 count + int32[count] relative branch targets
  Token,       // uint32 metadata token (type/method/field/member)
  StringToken, // uint32 #US token (0x70xxxxxx)
  SigToken,    // uint32 StandAloneSig token (0x11xxxxxx)
};

/// Control-flow classification of a CIL instruction.
enum class CilFlowKind : uint8_t {
  Next,        // falls through to next instruction
  Branch,      // unconditional branch (br, leave)
  CondBranch,  // conditional branch (beq, brtrue, switch, ...)
  Call,        // call, callvirt, calli, newobj
  Return,      // ret, endfinally, endfilter
  Throw,       // throw, rethrow
  Meta,        // prefix instruction (volatile., tail., constrained., ...)
};

/// Opcode identifier. Single-byte opcodes use 0x0000..0x00FF; two-byte
/// 0xFE-prefixed opcodes use 0xFE00..0xFEFF.
enum class CilOpcode : uint16_t {
  Nop = 0x00,
  Break = 0x01,
  Ldarg_0 = 0x02,
  Ldarg_1 = 0x03,
  Ldarg_2 = 0x04,
  Ldarg_3 = 0x05,
  Ldloc_0 = 0x06,
  Ldloc_1 = 0x07,
  Ldloc_2 = 0x08,
  Ldloc_3 = 0x09,
  Stloc_0 = 0x0A,
  Stloc_1 = 0x0B,
  Stloc_2 = 0x0C,
  Stloc_3 = 0x0D,
  Ldarg_S = 0x0E,
  Ldarga_S = 0x0F,
  Starg_S = 0x10,
  Ldloc_S = 0x11,
  Ldloca_S = 0x12,
  Stloc_S = 0x13,
  Ldnull = 0x14,
  Ldc_I4_M1 = 0x15,
  Ldc_I4_0 = 0x16,
  Ldc_I4_1 = 0x17,
  Ldc_I4_2 = 0x18,
  Ldc_I4_3 = 0x19,
  Ldc_I4_4 = 0x1A,
  Ldc_I4_5 = 0x1B,
  Ldc_I4_6 = 0x1C,
  Ldc_I4_7 = 0x1D,
  Ldc_I4_8 = 0x1E,
  Ldc_I4_S = 0x1F,
  Ldc_I4 = 0x20,
  Ldc_I8 = 0x21,
  Ldc_R4 = 0x22,
  Ldc_R8 = 0x23,
  Dup = 0x25,
  Pop = 0x26,
  Jmp = 0x27,
  Call = 0x28,
  Calli = 0x29,
  Ret = 0x2A,
  Br_S = 0x2B,
  Brfalse_S = 0x2C,
  Brtrue_S = 0x2D,
  Beq_S = 0x2E,
  Bge_S = 0x2F,
  Bgt_S = 0x30,
  Ble_S = 0x31,
  Blt_S = 0x32,
  Bne_Un_S = 0x33,
  Bge_Un_S = 0x34,
  Bgt_Un_S = 0x35,
  Ble_Un_S = 0x36,
  Blt_Un_S = 0x37,
  Br = 0x38,
  Brfalse = 0x39,
  Brtrue = 0x3A,
  Beq = 0x3B,
  Bge = 0x3C,
  Bgt = 0x3D,
  Ble = 0x3E,
  Blt = 0x3F,
  Bne_Un = 0x40,
  Bge_Un = 0x41,
  Bgt_Un = 0x42,
  Ble_Un = 0x43,
  Blt_Un = 0x44,
  Switch = 0x45,
  Ldind_I1 = 0x46,
  Ldind_U1 = 0x47,
  Ldind_I2 = 0x48,
  Ldind_U2 = 0x49,
  Ldind_I4 = 0x4A,
  Ldind_U4 = 0x4B,
  Ldind_I8 = 0x4C,
  Ldind_I = 0x4D,
  Ldind_R4 = 0x4E,
  Ldind_R8 = 0x4F,
  Ldind_Ref = 0x50,
  Stind_Ref = 0x51,
  Stind_I1 = 0x52,
  Stind_I2 = 0x53,
  Stind_I4 = 0x54,
  Stind_I8 = 0x55,
  Stind_R4 = 0x56,
  Stind_R8 = 0x57,
  Add = 0x58,
  Sub = 0x59,
  Mul = 0x5A,
  Div = 0x5B,
  Div_Un = 0x5C,
  Rem = 0x5D,
  Rem_Un = 0x5E,
  And = 0x5F,
  Or = 0x60,
  Xor = 0x61,
  Shl = 0x62,
  Shr = 0x63,
  Shr_Un = 0x64,
  Neg = 0x65,
  Not = 0x66,
  Conv_I1 = 0x67,
  Conv_I2 = 0x68,
  Conv_I4 = 0x69,
  Conv_I8 = 0x6A,
  Conv_R4 = 0x6B,
  Conv_R8 = 0x6C,
  Conv_U4 = 0x6D,
  Conv_U8 = 0x6E,
  Callvirt = 0x6F,
  Cpobj = 0x70,
  Ldobj = 0x71,
  Ldstr = 0x72,
  Newobj = 0x73,
  Castclass = 0x74,
  Isinst = 0x75,
  Conv_R_Un = 0x76,
  Unbox = 0x79,
  Throw = 0x7A,
  Ldfld = 0x7B,
  Ldflda = 0x7C,
  Stfld = 0x7D,
  Ldsfld = 0x7E,
  Ldsflda = 0x7F,
  Stsfld = 0x80,
  Stobj = 0x81,
  Conv_Ovf_I1_Un = 0x82,
  Conv_Ovf_I2_Un = 0x83,
  Conv_Ovf_I4_Un = 0x84,
  Conv_Ovf_I8_Un = 0x85,
  Conv_Ovf_U1_Un = 0x86,
  Conv_Ovf_U2_Un = 0x87,
  Conv_Ovf_U4_Un = 0x88,
  Conv_Ovf_U8_Un = 0x89,
  Conv_Ovf_I_Un = 0x8A,
  Conv_Ovf_U_Un = 0x8B,
  Box = 0x8C,
  Newarr = 0x8D,
  Ldlen = 0x8E,
  Ldelema = 0x8F,
  Ldelem_I1 = 0x90,
  Ldelem_U1 = 0x91,
  Ldelem_I2 = 0x92,
  Ldelem_U2 = 0x93,
  Ldelem_I4 = 0x94,
  Ldelem_U4 = 0x95,
  Ldelem_I8 = 0x96,
  Ldelem_I = 0x97,
  Ldelem_R4 = 0x98,
  Ldelem_R8 = 0x99,
  Ldelem_Ref = 0x9A,
  Stelem_I = 0x9B,
  Stelem_I1 = 0x9C,
  Stelem_I2 = 0x9D,
  Stelem_I4 = 0x9E,
  Stelem_I8 = 0x9F,
  Stelem_R4 = 0xA0,
  Stelem_R8 = 0xA1,
  Stelem_Ref = 0xA2,
  Ldelem = 0xA3,
  Stelem = 0xA4,
  Unbox_Any = 0xA5,
  Conv_Ovf_I1 = 0xB3,
  Conv_Ovf_U1 = 0xB4,
  Conv_Ovf_I2 = 0xB5,
  Conv_Ovf_U2 = 0xB6,
  Conv_Ovf_I4 = 0xB7,
  Conv_Ovf_U4 = 0xB8,
  Conv_Ovf_I8 = 0xB9,
  Conv_Ovf_U8 = 0xBA,
  Refanyval = 0xC2,
  Ckfinite = 0xC3,
  Mkrefany = 0xC6,
  Ldtoken = 0xD0,
  Conv_U2 = 0xD1,
  Conv_U1 = 0xD2,
  Conv_I = 0xD3,
  Conv_Ovf_I = 0xD4,
  Conv_Ovf_U = 0xD5,
  Add_Ovf = 0xD6,
  Add_Ovf_Un = 0xD7,
  Mul_Ovf = 0xD8,
  Mul_Ovf_Un = 0xD9,
  Sub_Ovf = 0xDA,
  Sub_Ovf_Un = 0xDB,
  Endfinally = 0xDC,
  Leave = 0xDD,
  Leave_S = 0xDE,
  Stind_I = 0xDF,
  Conv_U = 0xE0,

  // Two-byte opcodes (0xFE prefix)
  Arglist = 0xFE00,
  Ceq = 0xFE01,
  Cgt = 0xFE02,
  Cgt_Un = 0xFE03,
  Clt = 0xFE04,
  Clt_Un = 0xFE05,
  Ldftn = 0xFE06,
  Ldvirtftn = 0xFE07,
  Ldarg = 0xFE09,
  Ldarga = 0xFE0A,
  Starg = 0xFE0B,
  Ldloc = 0xFE0C,
  Ldloca = 0xFE0D,
  Stloc = 0xFE0E,
  Localloc = 0xFE0F,
  Endfilter = 0xFE11,
  Unaligned = 0xFE12,
  Volatile = 0xFE13,
  Tail = 0xFE14,
  Initobj = 0xFE15,
  Constrained = 0xFE16,
  Cpblk = 0xFE17,
  Initblk = 0xFE18,
  No = 0xFE19,
  Rethrow = 0xFE1A,
  Sizeof = 0xFE1C,
  Refanytype = 0xFE1D,
  Readonly = 0xFE1E,

  Unknown = 0xFFFF,
};

struct CilOpcodeInfo {
  CilOpcode opcode = CilOpcode::Unknown;
  const char *mnemonic = "unknown";
  CilOperandKind operandKind = CilOperandKind::None;
  CilFlowKind flow = CilFlowKind::Next;
  int8_t stackPop = 0;  // -1 = variable (calls, ret, etc.)
  int8_t stackPush = 0; // -1 = variable (calls)
};

/// Look up static metadata for a CIL opcode.
const CilOpcodeInfo &getOpcodeInfo(CilOpcode op);

/// A single decoded CIL instruction.
struct CilInstruction {
  uint32_t offset = 0; ///< Byte offset within the method body
  uint32_t length = 0; ///< Total encoded byte length
  CilOpcode opcode = CilOpcode::Unknown;
  CilOperandKind operandKind = CilOperandKind::None;
  CilFlowKind flow = CilFlowKind::Next;

  int64_t immInt = 0;        ///< I8, I32, I64, Var, or resolved branch target
  double immFloat = 0.0;     ///< R4 or R8
  uint32_t token = 0;        ///< Token / StringToken / SigToken
  std::vector<uint32_t> switchTargets; ///< Resolved IL offsets for switch
};

/// Decode a CIL method body into a flat vector of instructions.
/// Unknown or truncated instructions are emitted with CilOpcode::Unknown
/// (so malformed/obfuscated bodies never crash).
std::vector<CilInstruction> decodeCil(llvm::ArrayRef<uint8_t> code);

} // namespace kraftwerk::clr

#endif
