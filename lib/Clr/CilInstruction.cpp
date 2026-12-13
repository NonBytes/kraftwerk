//===- CilInstruction.cpp - ECMA-335 CIL bytecode decoder --------*- C++ -*-===//

#include "kraftwerk/Clr/CilInstruction.h"

#include "llvm/Support/Endian.h"

#include <cstring>
#include <unordered_map>

namespace kraftwerk::clr {

namespace {

using OK = CilOperandKind;
using FK = CilFlowKind;
using OP = CilOpcode;

const std::unordered_map<uint16_t, CilOpcodeInfo> &opcodeTable() {
  static const std::unordered_map<uint16_t, CilOpcodeInfo> tbl = {
      {0x00, {OP::Nop, "nop", OK::None, FK::Next, 0, 0}},
      {0x01, {OP::Break, "break", OK::None, FK::Next, 0, 0}},
      {0x02, {OP::Ldarg_0, "ldarg.0", OK::None, FK::Next, 0, 1}},
      {0x03, {OP::Ldarg_1, "ldarg.1", OK::None, FK::Next, 0, 1}},
      {0x04, {OP::Ldarg_2, "ldarg.2", OK::None, FK::Next, 0, 1}},
      {0x05, {OP::Ldarg_3, "ldarg.3", OK::None, FK::Next, 0, 1}},
      {0x06, {OP::Ldloc_0, "ldloc.0", OK::None, FK::Next, 0, 1}},
      {0x07, {OP::Ldloc_1, "ldloc.1", OK::None, FK::Next, 0, 1}},
      {0x08, {OP::Ldloc_2, "ldloc.2", OK::None, FK::Next, 0, 1}},
      {0x09, {OP::Ldloc_3, "ldloc.3", OK::None, FK::Next, 0, 1}},
      {0x0A, {OP::Stloc_0, "stloc.0", OK::None, FK::Next, 1, 0}},
      {0x0B, {OP::Stloc_1, "stloc.1", OK::None, FK::Next, 1, 0}},
      {0x0C, {OP::Stloc_2, "stloc.2", OK::None, FK::Next, 1, 0}},
      {0x0D, {OP::Stloc_3, "stloc.3", OK::None, FK::Next, 1, 0}},
      {0x0E, {OP::Ldarg_S, "ldarg.s", OK::ShortVar, FK::Next, 0, 1}},
      {0x0F, {OP::Ldarga_S, "ldarga.s", OK::ShortVar, FK::Next, 0, 1}},
      {0x10, {OP::Starg_S, "starg.s", OK::ShortVar, FK::Next, 1, 0}},
      {0x11, {OP::Ldloc_S, "ldloc.s", OK::ShortVar, FK::Next, 0, 1}},
      {0x12, {OP::Ldloca_S, "ldloca.s", OK::ShortVar, FK::Next, 0, 1}},
      {0x13, {OP::Stloc_S, "stloc.s", OK::ShortVar, FK::Next, 1, 0}},
      {0x14, {OP::Ldnull, "ldnull", OK::None, FK::Next, 0, 1}},
      {0x15, {OP::Ldc_I4_M1, "ldc.i4.m1", OK::None, FK::Next, 0, 1}},
      {0x16, {OP::Ldc_I4_0, "ldc.i4.0", OK::None, FK::Next, 0, 1}},
      {0x17, {OP::Ldc_I4_1, "ldc.i4.1", OK::None, FK::Next, 0, 1}},
      {0x18, {OP::Ldc_I4_2, "ldc.i4.2", OK::None, FK::Next, 0, 1}},
      {0x19, {OP::Ldc_I4_3, "ldc.i4.3", OK::None, FK::Next, 0, 1}},
      {0x1A, {OP::Ldc_I4_4, "ldc.i4.4", OK::None, FK::Next, 0, 1}},
      {0x1B, {OP::Ldc_I4_5, "ldc.i4.5", OK::None, FK::Next, 0, 1}},
      {0x1C, {OP::Ldc_I4_6, "ldc.i4.6", OK::None, FK::Next, 0, 1}},
      {0x1D, {OP::Ldc_I4_7, "ldc.i4.7", OK::None, FK::Next, 0, 1}},
      {0x1E, {OP::Ldc_I4_8, "ldc.i4.8", OK::None, FK::Next, 0, 1}},
      {0x1F, {OP::Ldc_I4_S, "ldc.i4.s", OK::ShortI, FK::Next, 0, 1}},
      {0x20, {OP::Ldc_I4, "ldc.i4", OK::I32, FK::Next, 0, 1}},
      {0x21, {OP::Ldc_I8, "ldc.i8", OK::I64, FK::Next, 0, 1}},
      {0x22, {OP::Ldc_R4, "ldc.r4", OK::R4, FK::Next, 0, 1}},
      {0x23, {OP::Ldc_R8, "ldc.r8", OK::R8, FK::Next, 0, 1}},
      {0x25, {OP::Dup, "dup", OK::None, FK::Next, 1, 2}},
      {0x26, {OP::Pop, "pop", OK::None, FK::Next, 1, 0}},
      {0x27, {OP::Jmp, "jmp", OK::Token, FK::Return, 0, 0}},
      {0x28, {OP::Call, "call", OK::Token, FK::Call, -1, -1}},
      {0x29, {OP::Calli, "calli", OK::SigToken, FK::Call, -1, -1}},
      {0x2A, {OP::Ret, "ret", OK::None, FK::Return, -1, 0}},
      {0x2B, {OP::Br_S, "br.s", OK::ShortBr, FK::Branch, 0, 0}},
      {0x2C, {OP::Brfalse_S, "brfalse.s", OK::ShortBr, FK::CondBranch, 1, 0}},
      {0x2D, {OP::Brtrue_S, "brtrue.s", OK::ShortBr, FK::CondBranch, 1, 0}},
      {0x2E, {OP::Beq_S, "beq.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x2F, {OP::Bge_S, "bge.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x30, {OP::Bgt_S, "bgt.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x31, {OP::Ble_S, "ble.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x32, {OP::Blt_S, "blt.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x33, {OP::Bne_Un_S, "bne.un.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x34, {OP::Bge_Un_S, "bge.un.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x35, {OP::Bgt_Un_S, "bgt.un.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x36, {OP::Ble_Un_S, "ble.un.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x37, {OP::Blt_Un_S, "blt.un.s", OK::ShortBr, FK::CondBranch, 2, 0}},
      {0x38, {OP::Br, "br", OK::Br, FK::Branch, 0, 0}},
      {0x39, {OP::Brfalse, "brfalse", OK::Br, FK::CondBranch, 1, 0}},
      {0x3A, {OP::Brtrue, "brtrue", OK::Br, FK::CondBranch, 1, 0}},
      {0x3B, {OP::Beq, "beq", OK::Br, FK::CondBranch, 2, 0}},
      {0x3C, {OP::Bge, "bge", OK::Br, FK::CondBranch, 2, 0}},
      {0x3D, {OP::Bgt, "bgt", OK::Br, FK::CondBranch, 2, 0}},
      {0x3E, {OP::Ble, "ble", OK::Br, FK::CondBranch, 2, 0}},
      {0x3F, {OP::Blt, "blt", OK::Br, FK::CondBranch, 2, 0}},
      {0x40, {OP::Bne_Un, "bne.un", OK::Br, FK::CondBranch, 2, 0}},
      {0x41, {OP::Bge_Un, "bge.un", OK::Br, FK::CondBranch, 2, 0}},
      {0x42, {OP::Bgt_Un, "bgt.un", OK::Br, FK::CondBranch, 2, 0}},
      {0x43, {OP::Ble_Un, "ble.un", OK::Br, FK::CondBranch, 2, 0}},
      {0x44, {OP::Blt_Un, "blt.un", OK::Br, FK::CondBranch, 2, 0}},
      {0x45, {OP::Switch, "switch", OK::Switch, FK::CondBranch, 1, 0}},
      {0x46, {OP::Ldind_I1, "ldind.i1", OK::None, FK::Next, 1, 1}},
      {0x47, {OP::Ldind_U1, "ldind.u1", OK::None, FK::Next, 1, 1}},
      {0x48, {OP::Ldind_I2, "ldind.i2", OK::None, FK::Next, 1, 1}},
      {0x49, {OP::Ldind_U2, "ldind.u2", OK::None, FK::Next, 1, 1}},
      {0x4A, {OP::Ldind_I4, "ldind.i4", OK::None, FK::Next, 1, 1}},
      {0x4B, {OP::Ldind_U4, "ldind.u4", OK::None, FK::Next, 1, 1}},
      {0x4C, {OP::Ldind_I8, "ldind.i8", OK::None, FK::Next, 1, 1}},
      {0x4D, {OP::Ldind_I, "ldind.i", OK::None, FK::Next, 1, 1}},
      {0x4E, {OP::Ldind_R4, "ldind.r4", OK::None, FK::Next, 1, 1}},
      {0x4F, {OP::Ldind_R8, "ldind.r8", OK::None, FK::Next, 1, 1}},
      {0x50, {OP::Ldind_Ref, "ldind.ref", OK::None, FK::Next, 1, 1}},
      {0x51, {OP::Stind_Ref, "stind.ref", OK::None, FK::Next, 2, 0}},
      {0x52, {OP::Stind_I1, "stind.i1", OK::None, FK::Next, 2, 0}},
      {0x53, {OP::Stind_I2, "stind.i2", OK::None, FK::Next, 2, 0}},
      {0x54, {OP::Stind_I4, "stind.i4", OK::None, FK::Next, 2, 0}},
      {0x55, {OP::Stind_I8, "stind.i8", OK::None, FK::Next, 2, 0}},
      {0x56, {OP::Stind_R4, "stind.r4", OK::None, FK::Next, 2, 0}},
      {0x57, {OP::Stind_R8, "stind.r8", OK::None, FK::Next, 2, 0}},
      {0x58, {OP::Add, "add", OK::None, FK::Next, 2, 1}},
      {0x59, {OP::Sub, "sub", OK::None, FK::Next, 2, 1}},
      {0x5A, {OP::Mul, "mul", OK::None, FK::Next, 2, 1}},
      {0x5B, {OP::Div, "div", OK::None, FK::Next, 2, 1}},
      {0x5C, {OP::Div_Un, "div.un", OK::None, FK::Next, 2, 1}},
      {0x5D, {OP::Rem, "rem", OK::None, FK::Next, 2, 1}},
      {0x5E, {OP::Rem_Un, "rem.un", OK::None, FK::Next, 2, 1}},
      {0x5F, {OP::And, "and", OK::None, FK::Next, 2, 1}},
      {0x60, {OP::Or, "or", OK::None, FK::Next, 2, 1}},
      {0x61, {OP::Xor, "xor", OK::None, FK::Next, 2, 1}},
      {0x62, {OP::Shl, "shl", OK::None, FK::Next, 2, 1}},
      {0x63, {OP::Shr, "shr", OK::None, FK::Next, 2, 1}},
      {0x64, {OP::Shr_Un, "shr.un", OK::None, FK::Next, 2, 1}},
      {0x65, {OP::Neg, "neg", OK::None, FK::Next, 1, 1}},
      {0x66, {OP::Not, "not", OK::None, FK::Next, 1, 1}},
      {0x67, {OP::Conv_I1, "conv.i1", OK::None, FK::Next, 1, 1}},
      {0x68, {OP::Conv_I2, "conv.i2", OK::None, FK::Next, 1, 1}},
      {0x69, {OP::Conv_I4, "conv.i4", OK::None, FK::Next, 1, 1}},
      {0x6A, {OP::Conv_I8, "conv.i8", OK::None, FK::Next, 1, 1}},
      {0x6B, {OP::Conv_R4, "conv.r4", OK::None, FK::Next, 1, 1}},
      {0x6C, {OP::Conv_R8, "conv.r8", OK::None, FK::Next, 1, 1}},
      {0x6D, {OP::Conv_U4, "conv.u4", OK::None, FK::Next, 1, 1}},
      {0x6E, {OP::Conv_U8, "conv.u8", OK::None, FK::Next, 1, 1}},
      {0x6F, {OP::Callvirt, "callvirt", OK::Token, FK::Call, -1, -1}},
      {0x70, {OP::Cpobj, "cpobj", OK::Token, FK::Next, 2, 0}},
      {0x71, {OP::Ldobj, "ldobj", OK::Token, FK::Next, 1, 1}},
      {0x72, {OP::Ldstr, "ldstr", OK::StringToken, FK::Next, 0, 1}},
      {0x73, {OP::Newobj, "newobj", OK::Token, FK::Call, -1, 1}},
      {0x74, {OP::Castclass, "castclass", OK::Token, FK::Next, 1, 1}},
      {0x75, {OP::Isinst, "isinst", OK::Token, FK::Next, 1, 1}},
      {0x76, {OP::Conv_R_Un, "conv.r.un", OK::None, FK::Next, 1, 1}},
      {0x79, {OP::Unbox, "unbox", OK::Token, FK::Next, 1, 1}},
      {0x7A, {OP::Throw, "throw", OK::None, FK::Throw, 1, 0}},
      {0x7B, {OP::Ldfld, "ldfld", OK::Token, FK::Next, 1, 1}},
      {0x7C, {OP::Ldflda, "ldflda", OK::Token, FK::Next, 1, 1}},
      {0x7D, {OP::Stfld, "stfld", OK::Token, FK::Next, 2, 0}},
      {0x7E, {OP::Ldsfld, "ldsfld", OK::Token, FK::Next, 0, 1}},
      {0x7F, {OP::Ldsflda, "ldsflda", OK::Token, FK::Next, 0, 1}},
      {0x80, {OP::Stsfld, "stsfld", OK::Token, FK::Next, 1, 0}},
      {0x81, {OP::Stobj, "stobj", OK::Token, FK::Next, 2, 0}},
      {0x82, {OP::Conv_Ovf_I1_Un, "conv.ovf.i1.un", OK::None, FK::Next, 1, 1}},
      {0x83, {OP::Conv_Ovf_I2_Un, "conv.ovf.i2.un", OK::None, FK::Next, 1, 1}},
      {0x84, {OP::Conv_Ovf_I4_Un, "conv.ovf.i4.un", OK::None, FK::Next, 1, 1}},
      {0x85, {OP::Conv_Ovf_I8_Un, "conv.ovf.i8.un", OK::None, FK::Next, 1, 1}},
      {0x86, {OP::Conv_Ovf_U1_Un, "conv.ovf.u1.un", OK::None, FK::Next, 1, 1}},
      {0x87, {OP::Conv_Ovf_U2_Un, "conv.ovf.u2.un", OK::None, FK::Next, 1, 1}},
      {0x88, {OP::Conv_Ovf_U4_Un, "conv.ovf.u4.un", OK::None, FK::Next, 1, 1}},
      {0x89, {OP::Conv_Ovf_U8_Un, "conv.ovf.u8.un", OK::None, FK::Next, 1, 1}},
      {0x8A, {OP::Conv_Ovf_I_Un, "conv.ovf.i.un", OK::None, FK::Next, 1, 1}},
      {0x8B, {OP::Conv_Ovf_U_Un, "conv.ovf.u.un", OK::None, FK::Next, 1, 1}},
      {0x8C, {OP::Box, "box", OK::Token, FK::Next, 1, 1}},
      {0x8D, {OP::Newarr, "newarr", OK::Token, FK::Next, 1, 1}},
      {0x8E, {OP::Ldlen, "ldlen", OK::None, FK::Next, 1, 1}},
      {0x8F, {OP::Ldelema, "ldelema", OK::Token, FK::Next, 2, 1}},
      {0x90, {OP::Ldelem_I1, "ldelem.i1", OK::None, FK::Next, 2, 1}},
      {0x91, {OP::Ldelem_U1, "ldelem.u1", OK::None, FK::Next, 2, 1}},
      {0x92, {OP::Ldelem_I2, "ldelem.i2", OK::None, FK::Next, 2, 1}},
      {0x93, {OP::Ldelem_U2, "ldelem.u2", OK::None, FK::Next, 2, 1}},
      {0x94, {OP::Ldelem_I4, "ldelem.i4", OK::None, FK::Next, 2, 1}},
      {0x95, {OP::Ldelem_U4, "ldelem.u4", OK::None, FK::Next, 2, 1}},
      {0x96, {OP::Ldelem_I8, "ldelem.i8", OK::None, FK::Next, 2, 1}},
      {0x97, {OP::Ldelem_I, "ldelem.i", OK::None, FK::Next, 2, 1}},
      {0x98, {OP::Ldelem_R4, "ldelem.r4", OK::None, FK::Next, 2, 1}},
      {0x99, {OP::Ldelem_R8, "ldelem.r8", OK::None, FK::Next, 2, 1}},
      {0x9A, {OP::Ldelem_Ref, "ldelem.ref", OK::None, FK::Next, 2, 1}},
      {0x9B, {OP::Stelem_I, "stelem.i", OK::None, FK::Next, 3, 0}},
      {0x9C, {OP::Stelem_I1, "stelem.i1", OK::None, FK::Next, 3, 0}},
      {0x9D, {OP::Stelem_I2, "stelem.i2", OK::None, FK::Next, 3, 0}},
      {0x9E, {OP::Stelem_I4, "stelem.i4", OK::None, FK::Next, 3, 0}},
      {0x9F, {OP::Stelem_I8, "stelem.i8", OK::None, FK::Next, 3, 0}},
      {0xA0, {OP::Stelem_R4, "stelem.r4", OK::None, FK::Next, 3, 0}},
      {0xA1, {OP::Stelem_R8, "stelem.r8", OK::None, FK::Next, 3, 0}},
      {0xA2, {OP::Stelem_Ref, "stelem.ref", OK::None, FK::Next, 3, 0}},
      {0xA3, {OP::Ldelem, "ldelem", OK::Token, FK::Next, 2, 1}},
      {0xA4, {OP::Stelem, "stelem", OK::Token, FK::Next, 3, 0}},
      {0xA5, {OP::Unbox_Any, "unbox.any", OK::Token, FK::Next, 1, 1}},
      {0xB3, {OP::Conv_Ovf_I1, "conv.ovf.i1", OK::None, FK::Next, 1, 1}},
      {0xB4, {OP::Conv_Ovf_U1, "conv.ovf.u1", OK::None, FK::Next, 1, 1}},
      {0xB5, {OP::Conv_Ovf_I2, "conv.ovf.i2", OK::None, FK::Next, 1, 1}},
      {0xB6, {OP::Conv_Ovf_U2, "conv.ovf.u2", OK::None, FK::Next, 1, 1}},
      {0xB7, {OP::Conv_Ovf_I4, "conv.ovf.i4", OK::None, FK::Next, 1, 1}},
      {0xB8, {OP::Conv_Ovf_U4, "conv.ovf.u4", OK::None, FK::Next, 1, 1}},
      {0xB9, {OP::Conv_Ovf_I8, "conv.ovf.i8", OK::None, FK::Next, 1, 1}},
      {0xBA, {OP::Conv_Ovf_U8, "conv.ovf.u8", OK::None, FK::Next, 1, 1}},
      {0xC2, {OP::Refanyval, "refanyval", OK::Token, FK::Next, 1, 1}},
      {0xC3, {OP::Ckfinite, "ckfinite", OK::None, FK::Next, 1, 1}},
      {0xC6, {OP::Mkrefany, "mkrefany", OK::Token, FK::Next, 1, 1}},
      {0xD0, {OP::Ldtoken, "ldtoken", OK::Token, FK::Next, 0, 1}},
      {0xD1, {OP::Conv_U2, "conv.u2", OK::None, FK::Next, 1, 1}},
      {0xD2, {OP::Conv_U1, "conv.u1", OK::None, FK::Next, 1, 1}},
      {0xD3, {OP::Conv_I, "conv.i", OK::None, FK::Next, 1, 1}},
      {0xD4, {OP::Conv_Ovf_I, "conv.ovf.i", OK::None, FK::Next, 1, 1}},
      {0xD5, {OP::Conv_Ovf_U, "conv.ovf.u", OK::None, FK::Next, 1, 1}},
      {0xD6, {OP::Add_Ovf, "add.ovf", OK::None, FK::Next, 2, 1}},
      {0xD7, {OP::Add_Ovf_Un, "add.ovf.un", OK::None, FK::Next, 2, 1}},
      {0xD8, {OP::Mul_Ovf, "mul.ovf", OK::None, FK::Next, 2, 1}},
      {0xD9, {OP::Mul_Ovf_Un, "mul.ovf.un", OK::None, FK::Next, 2, 1}},
      {0xDA, {OP::Sub_Ovf, "sub.ovf", OK::None, FK::Next, 2, 1}},
      {0xDB, {OP::Sub_Ovf_Un, "sub.ovf.un", OK::None, FK::Next, 2, 1}},
      {0xDC, {OP::Endfinally, "endfinally", OK::None, FK::Return, 0, 0}},
      {0xDD, {OP::Leave, "leave", OK::Br, FK::Branch, 0, 0}},
      {0xDE, {OP::Leave_S, "leave.s", OK::ShortBr, FK::Branch, 0, 0}},
      {0xDF, {OP::Stind_I, "stind.i", OK::None, FK::Next, 2, 0}},
      {0xE0, {OP::Conv_U, "conv.u", OK::None, FK::Next, 1, 1}},

      // Two-byte 0xFE opcodes
      {0xFE00, {OP::Arglist, "arglist", OK::None, FK::Next, 0, 1}},
      {0xFE01, {OP::Ceq, "ceq", OK::None, FK::Next, 2, 1}},
      {0xFE02, {OP::Cgt, "cgt", OK::None, FK::Next, 2, 1}},
      {0xFE03, {OP::Cgt_Un, "cgt.un", OK::None, FK::Next, 2, 1}},
      {0xFE04, {OP::Clt, "clt", OK::None, FK::Next, 2, 1}},
      {0xFE05, {OP::Clt_Un, "clt.un", OK::None, FK::Next, 2, 1}},
      {0xFE06, {OP::Ldftn, "ldftn", OK::Token, FK::Next, 0, 1}},
      {0xFE07, {OP::Ldvirtftn, "ldvirtftn", OK::Token, FK::Next, 1, 1}},
      {0xFE09, {OP::Ldarg, "ldarg", OK::Var, FK::Next, 0, 1}},
      {0xFE0A, {OP::Ldarga, "ldarga", OK::Var, FK::Next, 0, 1}},
      {0xFE0B, {OP::Starg, "starg", OK::Var, FK::Next, 1, 0}},
      {0xFE0C, {OP::Ldloc, "ldloc", OK::Var, FK::Next, 0, 1}},
      {0xFE0D, {OP::Ldloca, "ldloca", OK::Var, FK::Next, 0, 1}},
      {0xFE0E, {OP::Stloc, "stloc", OK::Var, FK::Next, 1, 0}},
      {0xFE0F, {OP::Localloc, "localloc", OK::None, FK::Next, 1, 1}},
      {0xFE11, {OP::Endfilter, "endfilter", OK::None, FK::Return, 1, 0}},
      {0xFE12, {OP::Unaligned, "unaligned.", OK::ShortI, FK::Meta, 0, 0}},
      {0xFE13, {OP::Volatile, "volatile.", OK::None, FK::Meta, 0, 0}},
      {0xFE14, {OP::Tail, "tail.", OK::None, FK::Meta, 0, 0}},
      {0xFE15, {OP::Initobj, "initobj", OK::Token, FK::Next, 1, 0}},
      {0xFE16, {OP::Constrained, "constrained.", OK::Token, FK::Meta, 0, 0}},
      {0xFE17, {OP::Cpblk, "cpblk", OK::None, FK::Next, 3, 0}},
      {0xFE18, {OP::Initblk, "initblk", OK::None, FK::Next, 3, 0}},
      {0xFE19, {OP::No, "no.", OK::ShortI, FK::Meta, 0, 0}},
      {0xFE1A, {OP::Rethrow, "rethrow", OK::None, FK::Throw, 0, 0}},
      {0xFE1C, {OP::Sizeof, "sizeof", OK::Token, FK::Next, 0, 1}},
      {0xFE1D, {OP::Refanytype, "refanytype", OK::None, FK::Next, 1, 1}},
      {0xFE1E, {OP::Readonly, "readonly.", OK::None, FK::Meta, 0, 0}},
  };
  return tbl;
}

} // namespace

const CilOpcodeInfo &getOpcodeInfo(CilOpcode op) {
  static const CilOpcodeInfo kUnknown{CilOpcode::Unknown, "unknown",
                                      CilOperandKind::None, CilFlowKind::Next,
                                      0, 0};
  const auto &tbl = opcodeTable();
  auto it = tbl.find(static_cast<uint16_t>(op));
  return it == tbl.end() ? kUnknown : it->second;
}

std::vector<CilInstruction> decodeCil(llvm::ArrayRef<uint8_t> code) {
  std::vector<CilInstruction> out;
  size_t pos = 0;
  const auto &tbl = opcodeTable();

  while (pos < code.size()) {
    CilInstruction insn;
    insn.offset = static_cast<uint32_t>(pos);
    uint16_t rawOp = code[pos++];
    if (rawOp == 0xFE) {
      if (pos >= code.size()) {
        insn.opcode = CilOpcode::Unknown;
        insn.length = 1;
        out.push_back(std::move(insn));
        break;
      }
      rawOp = static_cast<uint16_t>(0xFE00u | code[pos++]);
    }

    auto it = tbl.find(rawOp);
    if (it == tbl.end()) {
      insn.opcode = CilOpcode::Unknown;
      insn.length = static_cast<uint32_t>(pos - insn.offset);
      out.push_back(std::move(insn));
      continue;
    }

    const CilOpcodeInfo &info = it->second;
    insn.opcode = info.opcode;
    insn.operandKind = info.operandKind;
    insn.flow = info.flow;

    bool truncated = false;
    switch (info.operandKind) {
    case OK::None:
      break;
    case OK::ShortI:
      if (pos + 1 > code.size()) { truncated = true; break; }
      insn.immInt = static_cast<int8_t>(code[pos++]);
      break;
    case OK::ShortVar:
      if (pos + 1 > code.size()) { truncated = true; break; }
      insn.immInt = code[pos++];
      break;
    case OK::Var:
      if (pos + 2 > code.size()) { truncated = true; break; }
      insn.immInt = llvm::support::endian::read16le(code.data() + pos);
      pos += 2;
      break;
    case OK::I32:
      if (pos + 4 > code.size()) { truncated = true; break; }
      insn.immInt = static_cast<int32_t>(
          llvm::support::endian::read32le(code.data() + pos));
      pos += 4;
      break;
    case OK::I64:
      if (pos + 8 > code.size()) { truncated = true; break; }
      insn.immInt = static_cast<int64_t>(
          llvm::support::endian::read64le(code.data() + pos));
      pos += 8;
      break;
    case OK::R4: {
      if (pos + 4 > code.size()) { truncated = true; break; }
      uint32_t bits = llvm::support::endian::read32le(code.data() + pos);
      float f = 0;
      std::memcpy(&f, &bits, 4);
      insn.immFloat = f;
      pos += 4;
      break;
    }
    case OK::R8: {
      if (pos + 8 > code.size()) { truncated = true; break; }
      uint64_t bits = llvm::support::endian::read64le(code.data() + pos);
      double d = 0;
      std::memcpy(&d, &bits, 8);
      insn.immFloat = d;
      pos += 8;
      break;
    }
    case OK::ShortBr: {
      if (pos + 1 > code.size()) { truncated = true; break; }
      int8_t rel = static_cast<int8_t>(code[pos++]);
      insn.immInt = static_cast<int64_t>(pos) + rel;
      break;
    }
    case OK::Br: {
      if (pos + 4 > code.size()) { truncated = true; break; }
      int32_t rel = static_cast<int32_t>(
          llvm::support::endian::read32le(code.data() + pos));
      pos += 4;
      insn.immInt = static_cast<int64_t>(pos) + rel;
      break;
    }
    case OK::Token:
    case OK::StringToken:
    case OK::SigToken:
      if (pos + 4 > code.size()) { truncated = true; break; }
      insn.token = llvm::support::endian::read32le(code.data() + pos);
      pos += 4;
      break;
    case OK::Switch: {
      if (pos + 4 > code.size()) { truncated = true; break; }
      uint32_t count = llvm::support::endian::read32le(code.data() + pos);
      pos += 4;
      if (count > 65536 || pos + static_cast<size_t>(count) * 4 > code.size()) {
        truncated = true;
        break;
      }
      size_t base = pos + static_cast<size_t>(count) * 4;
      insn.switchTargets.reserve(count);
      for (uint32_t i = 0; i < count; ++i) {
        int32_t rel = static_cast<int32_t>(
            llvm::support::endian::read32le(code.data() + pos + i * 4));
        insn.switchTargets.push_back(
            static_cast<uint32_t>(static_cast<int64_t>(base) + rel));
      }
      pos = base;
      break;
    }
    }

    if (truncated) {
      insn.opcode = CilOpcode::Unknown;
      insn.length = static_cast<uint32_t>(code.size() - insn.offset);
      out.push_back(std::move(insn));
      break;
    }
    insn.length = static_cast<uint32_t>(pos - insn.offset);
    out.push_back(std::move(insn));
  }

  return out;
}

} // namespace kraftwerk::clr
