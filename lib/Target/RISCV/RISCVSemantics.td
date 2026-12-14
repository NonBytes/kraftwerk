//===- RISCVSemantics.td - RISC-V scalar instruction semantics ------------===//
//
// Reference: The RISC-V Instruction Set Manual, Volume I (unprivileged).
// Keyed on LLVM MC opcode names; operand numbers are MC operand indices (see
// `llvm-mc --triple=riscv64 -show-inst`). Compressed opcodes share the
// operand layout of their base instruction (tied operands included) and are
// listed in its record. Every form here is differentially tested
// (kraftwerk-difftest --forms --arch=riscv64 / riscv32, Unicorn and
// qemu-riscv64 / qemu-riscv32).
//
// RV32 shares the records: registers hold 32-bit values zero-extended,
// writes keep the low 32 bits (SemBuilder.h). Where a result depends on the
// bits above XLEN, records read `(xop N)`, the operand at XLEN width.
//
//===----------------------------------------------------------------------===//

include "kraftwerk/Target/RISCV/SemanticsBase.td"

//===--- RV64I: upper immediates, arithmetic, shifts ---------------------===//

def : Sem<["LUI", "C_LUI"], [(set (op 0), (lui 1))]>;
def : Sem<["AUIPC"], [(set (op 0), (auipc 1))]>;

def : Sem<["ADDI", "C_ADDI", "C_ADDI16SP", "C_ADDI4SPN"],
          [(set (op 0), (add (op 1), (imm 2)))]>;
def : Sem<["C_LI"], [(set (op 0), (imm 1))]>;
def : Sem<["C_MV"], [(set (op 0), (op 1))]>;
def : Sem<["ADDIW", "C_ADDIW"], [(set (op 0), (sw (add (op 1), (imm 2))))]>;
def : Sem<["SLTI"], [(set (op 0), (b64 (slt (xop 1), (xop 2))))]>;
def : Sem<["SLTIU"], [(set (op 0), (b64 (ult (xop 1), (xop 2))))]>;
def : Sem<["XORI"], [(set (op 0), (xor (op 1), (imm 2)))]>;
def : Sem<["ORI"], [(set (op 0), (or (op 1), (imm 2)))]>;
def : Sem<["ANDI", "C_ANDI"], [(set (op 0), (and (op 1), (imm 2)))]>;
def : Sem<["SLLI", "C_SLLI"], [(set (op 0), (shl (op 1), (imm 2)))]>;
def : Sem<["SRLI", "C_SRLI"], [(set (op 0), (lshr (op 1), (imm 2)))]>;
def : Sem<["SRAI", "C_SRAI"], [(set (op 0), (ashr (xop 1), (xop 2)))]>;
def : Sem<["SLLIW"], [(set (op 0), (sw (shl (op 1), (imm 2))))]>;
def : Sem<["SRLIW"], [(set (op 0), (sw (lshr (trunc 32, (op 1)),
                                             (trunc 32, (imm 2)))))]>;
def : Sem<["SRAIW"], [(set (op 0), (sw (ashr (trunc 32, (op 1)),
                                             (trunc 32, (imm 2)))))]>;

def : Sem<["ADD", "C_ADD"], [(set (op 0), (add (op 1), (op 2)))]>;
def : Sem<["SUB", "C_SUB"], [(set (op 0), (sub (op 1), (op 2)))]>;
def : Sem<["XOR", "C_XOR"], [(set (op 0), (xor (op 1), (op 2)))]>;
def : Sem<["OR", "C_OR"], [(set (op 0), (or (op 1), (op 2)))]>;
def : Sem<["AND", "C_AND"], [(set (op 0), (and (op 1), (op 2)))]>;
def : Sem<["SLT"], [(set (op 0), (b64 (slt (xop 1), (xop 2))))]>;
def : Sem<["SLTU"], [(set (op 0), (b64 (ult (xop 1), (xop 2))))]>;
def : Sem<["SLL"], [(bind $a, (xop 1)), (set (op 0), (shl $a, (shamt $a, (op 2))))]>;
def : Sem<["SRL"], [(bind $a, (xop 1)), (set (op 0), (lshr $a, (shamt $a, (op 2))))]>;
def : Sem<["SRA"], [(bind $a, (xop 1)), (set (op 0), (ashr $a, (shamt $a, (op 2))))]>;
def : Sem<["ADDW", "C_ADDW"], [(set (op 0), (sw (add (op 1), (op 2))))]>;
def : Sem<["SUBW", "C_SUBW"], [(set (op 0), (sw (sub (op 1), (op 2))))]>;
def : Sem<["SLLW"], [(bind $a, (trunc 32, (op 1))),
                     (set (op 0), (sx (shl $a, (shamt $a, (op 2)))))]>;
def : Sem<["SRLW"], [(bind $a, (trunc 32, (op 1))),
                     (set (op 0), (sx (lshr $a, (shamt $a, (op 2)))))]>;
def : Sem<["SRAW"], [(bind $a, (trunc 32, (op 1))),
                     (set (op 0), (sx (ashr $a, (shamt $a, (op 2)))))]>;

// Hints and fences: no architectural effect in a single-threaded model.
def : Sem<["C_NOP", "C_NOP_HINT", "FENCE", "FENCE_I", "FENCE_TSO"], []>;

//===--- Loads and stores ------------------------------------------------===//

// Loads: rd, rs1, imm. Stores: rs2, rs1, imm.
multiclass Load<list<string> opcodes, int w, bit signed> {
  def : Sem<opcodes, [(bind $v, (load w, (add (op 1), (imm 2)))),
                      (set (op 0), !if(signed, (sx $v), (zx $v)))]>;
}
defm : Load<["LB"], 8, 1>;
defm : Load<["LH", "C_LH"], 16, 1>;
defm : Load<["LW", "C_LW", "C_LWSP"], 32, 1>;
defm : Load<["LBU", "C_LBU"], 8, 0>;
defm : Load<["LHU", "C_LHU"], 16, 0>;
defm : Load<["LWU"], 32, 0>;
def : Sem<["LD", "C_LD", "C_LDSP"], [(set (op 0), (load 64, (add (op 1), (imm 2))))]>;

multiclass Store<list<string> opcodes, int w> {
  def : Sem<opcodes, [(store (add (op 1), (imm 2)), (trunc w, (op 0)))]>;
}
defm : Store<["SB", "C_SB"], 8>;
defm : Store<["SH", "C_SH"], 16>;
defm : Store<["SW", "C_SW", "C_SWSP"], 32>;
def : Sem<["SD", "C_SD", "C_SDSP"], [(store (add (op 1), (imm 2)), (op 0))]>;

// FP loads NaN-box through setOp; FP stores write the raw bits.
def : Sem<["FLH"], [(set (op 0), (load 16, (add (op 1), (imm 2))))]>;
def : Sem<["FLW", "C_FLW", "C_FLWSP"], [(set (op 0), (load 32, (add (op 1), (imm 2))))]>;
def : Sem<["FLD", "C_FLD", "C_FLDSP"],
          [(set (op 0), (load 64, (add (op 1), (imm 2))))]>;
def : Sem<["FSH", "FSW", "FSD", "C_FSD", "C_FSDSP", "C_FSW", "C_FSWSP"],
          [(store (add (op 1), (imm 2)), (raw 0))]>;

//===--- Control transfer ------------------------------------------------===//

def : Sem<["BEQ"], [(branch (eq (op 0), (op 1)), (pcrel 2))]>;
def : Sem<["BNE"], [(branch (ne (op 0), (op 1)), (pcrel 2))]>;
def : Sem<["BLT"], [(branch (slt (xop 0), (xop 1)), (pcrel 2))]>;
def : Sem<["BGE"], [(branch (not (slt (xop 0), (xop 1))), (pcrel 2))]>;
def : Sem<["BLTU"], [(branch (ult (op 0), (op 1)), (pcrel 2))]>;
def : Sem<["BGEU"], [(branch (not (ult (op 0), (op 1))), (pcrel 2))]>;
def : Sem<["C_BEQZ"], [(branch (eq (op 0), 0), (pcrel 1))]>;
def : Sem<["C_BNEZ"], [(branch (ne (op 0), 0), (pcrel 1))]>;
def : Sem<["JAL"], [(jal 0, 1)]>;
def : Sem<["C_JAL"], [(cjal 0)]>; // RV32
def : Sem<["JALR"], [(jalr 0, 1, 2)]>;
def : Sem<["C_J"], [(jump (pcrel 0))]>;
def : Sem<["C_JR"], [(cjr 0)]>;
def : Sem<["C_JALR"], [(cjalr 0)]>;
def : Sem<["ECALL"], [(ecall)]>;
def : Sem<["EBREAK", "C_EBREAK", "UNIMP", "C_UNIMP"], [(trap)]>;

//===--- Zicsr -----------------------------------------------------------===//

// rd, csr, rs1 / uimm5. csrrs/csrrc with x0 or 0 do not write.
def : Sem<["CSRRW"], [(csr 0, (op 2), 1)]>;
def : Sem<["CSRRWI"], [(csr 0, (imm 2), 1)]>;
def : Sem<["CSRRS", "CSRRSI"], [(csr 1, (op 2), 0)]> { let Pred = "sb.isZero(2)"; }
def : Sem<["CSRRS", "CSRRSI"], [(csr 1, (op 2), 1)]>;
def : Sem<["CSRRC", "CSRRCI"], [(csr 2, (op 2), 0)]> { let Pred = "sb.isZero(2)"; }
def : Sem<["CSRRC", "CSRRCI"], [(csr 2, (op 2), 1)]>;

//===--- M ---------------------------------------------------------------===//

def : Sem<["MUL", "C_MUL"], [(set (op 0), (mul (op 1), (op 2)))]>;
def : Sem<["MULH"], [(set (op 0), (smulhi (xop 1), (xop 2)))]>;
def : Sem<["MULHU"], [(set (op 0), (umulhi (xop 1), (xop 2)))]>;
def : Sem<["MULHSU"], [(set (op 0), (mulhsu (xop 1), (xop 2)))]>;
def : Sem<["MULW"], [(set (op 0), (sw (mul (op 1), (op 2))))]>;
def : Sem<["DIV"], [(set (op 0), (divr (xop 1), (xop 2)))]>;
def : Sem<["DIVU"], [(set (op 0), (divur (xop 1), (xop 2)))]>;
def : Sem<["REM"], [(set (op 0), (remr (xop 1), (xop 2)))]>;
def : Sem<["REMU"], [(set (op 0), (remur (xop 1), (xop 2)))]>;
def : Sem<["DIVW"], [(set (op 0), (sx (divr (trunc 32, (op 1)), (trunc 32, (op 2)))))]>;
def : Sem<["DIVUW"], [(set (op 0), (sx (divur (trunc 32, (op 1)), (trunc 32, (op 2)))))]>;
def : Sem<["REMW"], [(set (op 0), (sx (remr (trunc 32, (op 1)), (trunc 32, (op 2)))))]>;
def : Sem<["REMUW"], [(set (op 0), (sx (remur (trunc 32, (op 1)), (trunc 32, (op 2)))))]>;

//===--- A (and Zabha, Zacas): single-threaded ---------------------------===//

defvar Ordering = ["", "_AQ", "_RL", "_AQRL"];
foreach o = Ordering in {
  // lr: rd, rs1. sc: rd, rs2, rs1; always succeeds (no other hart).
  def : Sem<["LR_W"#o], [(set (op 0), (sx (load 32, (op 1))))]>;
  def : Sem<["LR_D"#o], [(set (op 0), (load 64, (op 1)))]>;
  def : Sem<["SC_W"#o], [(store (op 2), (trunc 32, (op 1))),
                         (set (op 0), (cst 0, 64))]>;
  def : Sem<["SC_D"#o], [(store (op 2), (op 1)), (set (op 0), (cst 0, 64))]>;
  // amo: rd, rs2, rs1. rd = sext(old), memory = old OP rs2.
  foreach w = ["B", "H", "W", "D"] in {
    defvar sfx = "_"#w#o;
    defvar n = !cond(!eq(w, "B"): 8, !eq(w, "H"): 16, !eq(w, "W"): 32,
                     true: 64);
    def : Sem<["AMOSWAP"#sfx], [(bind $old, (load n, (op 2))),
                                (store (op 2), (trunc n, (op 1))),
                                (set (op 0), (sx $old))]>;
    foreach k = [["ADD", "add"], ["AND", "and"], ["OR", "or"],
                 ["XOR", "xor"], ["MIN", "smin"], ["MAX", "smax"],
                 ["MINU", "umin"], ["MAXU", "umax"]] in
      def : Sem<["AMO"#k[0]#sfx],
                [(bind $old, (load n, (op 2))),
                 (store (op 2), (!cast<SemOp>(k[1]) $old, (trunc n, (op 1)))),
                 (set (op 0), (sx $old))]>;
  }
  // amocas: rd, rd (expected), rs2 (new), rs1.
  foreach w = ["B", "H", "W", "D"] in {
    defvar n = !cond(!eq(w, "B"): 8, !eq(w, "H"): 16, !eq(w, "W"): 32,
                     true: 64);
    def : Sem<["AMOCAS_"#w#!if(!eq(w, "D"), "_RV64", "")#o],
              [(bind $old, (load n, (op 3))),
               (store (op 3), (select (eq $old, (trunc n, (op 1))),
                                      (trunc n, (op 2)), $old)),
               (set (op 0), (sx $old))]>;
  }
}

//===--- Zba / Zbb / Zbs / Zbc / Zicond / Zcb ----------------------------===//

def : Sem<["SH1ADD"], [(set (op 0), (add (shl (op 1), 1), (op 2)))]>;
def : Sem<["SH2ADD"], [(set (op 0), (add (shl (op 1), 2), (op 2)))]>;
def : Sem<["SH3ADD"], [(set (op 0), (add (shl (op 1), 3), (op 2)))]>;
def : Sem<["ADD_UW"], [(set (op 0), (add (zx (trunc 32, (op 1))), (op 2)))]>;
def : Sem<["SH1ADD_UW"], [(set (op 0), (add (shl (zx (trunc 32, (op 1))), 1), (op 2)))]>;
def : Sem<["SH2ADD_UW"], [(set (op 0), (add (shl (zx (trunc 32, (op 1))), 2), (op 2)))]>;
def : Sem<["SH3ADD_UW"], [(set (op 0), (add (shl (zx (trunc 32, (op 1))), 3), (op 2)))]>;
def : Sem<["SLLI_UW"], [(set (op 0), (shl (zx (trunc 32, (op 1))), (imm 2)))]>;
def : Sem<["C_ZEXT_W"], [(set (op 0), (zx (trunc 32, (op 1))))]>;

def : Sem<["ANDN"], [(set (op 0), (and (op 1), (not (op 2))))]>;
def : Sem<["ORN"], [(set (op 0), (or (op 1), (not (op 2))))]>;
def : Sem<["XNOR"], [(set (op 0), (not (xor (op 1), (op 2))))]>;
def : Sem<["C_NOT"], [(set (op 0), (not (op 1)))]>;
def : Sem<["CLZ"], [(set (op 0), (zx (ctlz (xop 1))))]>;
def : Sem<["CTZ"], [(set (op 0), (zx (cttz (xop 1))))]>;
def : Sem<["CPOP"], [(set (op 0), (ctpop (op 1)))]>;
def : Sem<["CLZW"], [(set (op 0), (zx (ctlz (trunc 32, (op 1)))))]>;
def : Sem<["CTZW"], [(set (op 0), (zx (cttz (trunc 32, (op 1)))))]>;
def : Sem<["CPOPW"], [(set (op 0), (zx (ctpop (trunc 32, (op 1)))))]>;
def : Sem<["MAX"], [(set (op 0), (smax (xop 1), (xop 2)))]>;
def : Sem<["MIN"], [(set (op 0), (smin (xop 1), (xop 2)))]>;
def : Sem<["MAXU"], [(set (op 0), (umax (op 1), (op 2)))]>;
def : Sem<["MINU"], [(set (op 0), (umin (op 1), (op 2)))]>;
def : Sem<["SEXT_B", "C_SEXT_B"], [(set (op 0), (sx (trunc 8, (op 1))))]>;
def : Sem<["SEXT_H", "C_SEXT_H"], [(set (op 0), (sx (trunc 16, (op 1))))]>;
def : Sem<["ZEXT_H_RV64", "ZEXT_H_RV32", "C_ZEXT_H"], [(set (op 0), (zx (trunc 16, (op 1))))]>;
def : Sem<["C_ZEXT_B"], [(set (op 0), (zx (trunc 8, (op 1))))]>;
def : Sem<["ROL"], [(set (op 0), (rol (xop 1), (xop 2)))]>;
def : Sem<["ROR"], [(set (op 0), (ror (xop 1), (xop 2)))]>;
def : Sem<["RORI"], [(set (op 0), (ror (xop 1), (xop 2)))]>;
def : Sem<["ROLW"], [(set (op 0), (sx (rol (trunc 32, (op 1)), (trunc 32, (op 2)))))]>;
def : Sem<["RORW"], [(set (op 0), (sx (ror (trunc 32, (op 1)), (trunc 32, (op 2)))))]>;
def : Sem<["RORIW"], [(set (op 0), (sx (ror (trunc 32, (op 1)), (trunc 32, (imm 2)))))]>;
def : Sem<["ORC_B"], [(set (op 0), (orcb (op 1)))]>;
def : Sem<["REV8_RV64", "REV8_RV32"], [(set (op 0), (bswap (xop 1)))]>;

def : Sem<["BCLR", "BCLRI"], [(bind $a, (xop 1)), (set (op 0), (and $a, (not (bitmask $a, (op 2)))))]>;
def : Sem<["BSET", "BSETI"], [(bind $a, (xop 1)), (set (op 0), (or $a, (bitmask $a, (op 2))))]>;
def : Sem<["BINV", "BINVI"], [(bind $a, (xop 1)), (set (op 0), (xor $a, (bitmask $a, (op 2))))]>;
def : Sem<["BEXT", "BEXTI"], [(set (op 0), (b64 (testbit (xop 1), (op 2))))]>;

def : Sem<["CLMUL"], [(set (op 0), (clmul (xop 1), (xop 2), 0))]>;
def : Sem<["CLMULH"], [(set (op 0), (clmul (xop 1), (xop 2), 1))]>;
def : Sem<["CLMULR"], [(set (op 0), (clmul (xop 1), (xop 2), 2))]>;

def : Sem<["CZERO_EQZ"], [(set (op 0), (select (eq (op 2), 0), (cst 0, 64), (op 1)))]>;
def : Sem<["CZERO_NEZ"], [(set (op 0), (select (ne (op 2), 0), (cst 0, 64), (op 1)))]>;

//===--- F / D / Zfh / Zfa -----------------------------------------------===//

// Formats: MC suffix, width.
foreach P = ["S", "D", "H"] in {
  defvar W = !cond(!eq(P, "S"): 32, !eq(P, "D"): 64, true: 16);
  def : Sem<["FADD_"#P], [(set (op 0), (fbin "add", (op 1), (op 2), 3))]>;
  def : Sem<["FSUB_"#P], [(set (op 0), (fbin "sub", (op 1), (op 2), 3))]>;
  def : Sem<["FMUL_"#P], [(set (op 0), (fbin "mul", (op 1), (op 2), 3))]>;
  def : Sem<["FDIV_"#P], [(set (op 0), (fbin "div", (op 1), (op 2), 3))]>;
  def : Sem<["FSQRT_"#P], [(set (op 0), (fsqrtr (op 1), 2))]>;
  def : Sem<["FMADD_"#P], [(set (op 0), (fmar (op 1), (op 2), (op 3), 0, 0, 4))]>;
  def : Sem<["FMSUB_"#P], [(set (op 0), (fmar (op 1), (op 2), (op 3), 0, 1, 4))]>;
  def : Sem<["FNMSUB_"#P], [(set (op 0), (fmar (op 1), (op 2), (op 3), 1, 0, 4))]>;
  def : Sem<["FNMADD_"#P], [(set (op 0), (fmar (op 1), (op 2), (op 3), 1, 1, 4))]>;
  def : Sem<["FSGNJ_"#P], [(set (op 0), (fsgnj 0, (op 1), (op 2)))]>;
  def : Sem<["FSGNJN_"#P], [(set (op 0), (fsgnj 1, (op 1), (op 2)))]>;
  def : Sem<["FSGNJX_"#P], [(set (op 0), (fsgnj 2, (op 1), (op 2)))]>;
  def : Sem<["FMIN_"#P], [(set (op 0), (fminr (op 1), (op 2)))]>;
  def : Sem<["FMAX_"#P], [(set (op 0), (fmaxr (op 1), (op 2)))]>;
  def : Sem<["FMINM_"#P], [(set (op 0), (fminmr (op 1), (op 2)))]>;
  def : Sem<["FMAXM_"#P], [(set (op 0), (fmaxmr (op 1), (op 2)))]>;
  def : Sem<["FEQ_"#P], [(set (op 0), (fcmpr "oeq", (op 1), (op 2)))]>;
  def : Sem<["FLT_"#P, "FLTQ_"#P], [(set (op 0), (fcmpr "olt", (op 1), (op 2)))]>;
  def : Sem<["FLE_"#P, "FLEQ_"#P], [(set (op 0), (fcmpr "ole", (op 1), (op 2)))]>;
  def : Sem<["FCLASS_"#P], [(set (op 0), (fclass (op 1)))]>;
  def : Sem<["FCVT_W_"#P], [(set (op 0), (sw (fcvti 32, 1, (op 1), 2)))]>;
  def : Sem<["FCVT_WU_"#P], [(set (op 0), (sw (fcvti 32, 0, (op 1), 2)))]>;
  def : Sem<["FCVT_L_"#P], [(set (op 0), (fcvti 64, 1, (op 1), 2))]>;
  def : Sem<["FCVT_LU_"#P], [(set (op 0), (fcvti 64, 0, (op 1), 2))]>;
  def : Sem<["FCVT_"#P#"_W"], [(set (op 0), (fcvtf W, 1, (trunc 32, (op 1)), 2))]>;
  def : Sem<["FCVT_"#P#"_WU"], [(set (op 0), (fcvtf W, 0, (trunc 32, (op 1)), 2))]>;
  def : Sem<["FCVT_"#P#"_L"], [(set (op 0), (fcvtf W, 1, (op 1), 2))]>;
  def : Sem<["FCVT_"#P#"_LU"], [(set (op 0), (fcvtf W, 0, (op 1), 2))]>;
  def : Sem<["FLI_"#P], [(set (op 0), (fli 1, W))]>;
  def : Sem<["FROUND_"#P, "FROUNDNX_"#P], [(set (op 0), (froundr (op 1), 2))]>;
}
// Conversions between formats: rd, rs1, rm.
foreach c = ["S_D", "D_S", "H_S", "S_H", "H_D", "D_H"] in
  def : Sem<["FCVT_"#c], [(set (op 0), (fcvtff !cond(!eq(!substr(c, 0, 1), "S"): 32,
                                                     !eq(!substr(c, 0, 1), "D"): 64,
                                                     true: 16),
                                        (op 1), 2))]>;
def : Sem<["FCVTMOD_W_D"], [(set (op 0), (fcvtmod (op 1)))]>;

// Moves: no NaN-box check on the way out; the way in boxes.
def : Sem<["FMV_X_W"], [(set (op 0), (sx (raw 1)))]>;
def : Sem<["FMV_X_H"], [(set (op 0), (sx (raw 1)))]>;
def : Sem<["FMV_X_D"], [(set (op 0), (raw 1))]>;
def : Sem<["FMV_W_X"], [(set (op 0), (trunc 32, (op 1)))]>;
def : Sem<["FMV_H_X"], [(set (op 0), (trunc 16, (op 1)))]>;
def : Sem<["FMV_D_X"], [(set (op 0), (op 1))]>;

//===--- V (RVV 1.0) -------------------------------------------------------===//

// Lifted in C++ (Vector.cpp) for the vtype the front end's dataflow finds
// at the instruction; see the comment there.
def : Sem<[
  "VSETVLI", "VSETIVLI", "VLM_V", "VSM_V", "VLE8_V", "VLE8FF_V", "VSE8_V",
  "VLSE8_V", "VSSE8_V", "VLUXEI8_V", "VLOXEI8_V", "VSUXEI8_V", "VSOXEI8_V",
  "VL1RE8_V", "VL2RE8_V", "VL4RE8_V", "VL8RE8_V", "VLE16_V", "VLE16FF_V",
  "VSE16_V", "VLSE16_V", "VSSE16_V", "VLUXEI16_V", "VLOXEI16_V", "VSUXEI16_V",
  "VSOXEI16_V", "VL1RE16_V", "VL2RE16_V", "VL4RE16_V", "VL8RE16_V", "VLE32_V",
  "VLE32FF_V", "VSE32_V", "VLSE32_V", "VSSE32_V", "VLUXEI32_V", "VLOXEI32_V",
  "VSUXEI32_V", "VSOXEI32_V", "VL1RE32_V", "VL2RE32_V", "VL4RE32_V",
  "VL8RE32_V", "VLE64_V", "VLE64FF_V", "VSE64_V", "VLSE64_V", "VSSE64_V",
  "VLUXEI64_V", "VLOXEI64_V", "VSUXEI64_V", "VSOXEI64_V", "VL1RE64_V",
  "VL2RE64_V", "VL4RE64_V", "VL8RE64_V", "VS1R_V", "VS2R_V", "VS4R_V",
  "VS8R_V", "VMV1R_V", "VMV2R_V", "VMV4R_V", "VMV8R_V", "VADD_VV", "VADD_VX",
  "VADD_VI", "VAND_VV", "VAND_VX", "VAND_VI", "VOR_VV", "VOR_VX", "VOR_VI",
  "VXOR_VV", "VXOR_VX", "VXOR_VI", "VSLL_VV", "VSLL_VX", "VSLL_VI", "VSRL_VV",
  "VSRL_VX", "VSRL_VI", "VSRA_VV", "VSRA_VX", "VSRA_VI", "VSUB_VV", "VSUB_VX",
  "VRSUB_VX", "VRSUB_VI", "VMINU_VV", "VMINU_VX", "VMIN_VV", "VMIN_VX",
  "VMAXU_VV", "VMAXU_VX", "VMAX_VV", "VMAX_VX", "VMUL_VV", "VMUL_VX",
  "VMULH_VV", "VMULH_VX", "VMULHU_VV", "VMULHU_VX", "VMULHSU_VV",
  "VMULHSU_VX", "VDIVU_VV", "VDIVU_VX", "VDIV_VV", "VDIV_VX", "VREMU_VV",
  "VREMU_VX", "VREM_VV", "VREM_VX", "VWADDU_VV", "VWADDU_VX", "VWADDU_WV",
  "VWADDU_WX", "VWADD_VV", "VWADD_VX", "VWADD_WV", "VWADD_WX", "VWSUBU_VV",
  "VWSUBU_VX", "VWSUBU_WV", "VWSUBU_WX", "VWSUB_VV", "VWSUB_VX", "VWSUB_WV",
  "VWSUB_WX", "VWMULU_VV", "VWMULU_VX", "VWMUL_VV", "VWMUL_VX", "VWMULSU_VV",
  "VWMULSU_VX", "VWMACCU_VV", "VWMACCU_VX", "VWMACC_VV", "VWMACC_VX",
  "VWMACCSU_VV", "VWMACCSU_VX", "VWMACCUS_VX", "VNSRL_WV", "VNSRL_WX",
  "VNSRL_WI", "VNSRA_WV", "VNSRA_WX", "VNSRA_WI", "VMSEQ_VV", "VMSEQ_VX",
  "VMSEQ_VI", "VMSNE_VV", "VMSNE_VX", "VMSNE_VI", "VMSLEU_VV", "VMSLEU_VX",
  "VMSLEU_VI", "VMSLE_VV", "VMSLE_VX", "VMSLE_VI", "VMSLTU_VV", "VMSLTU_VX",
  "VMSLT_VV", "VMSLT_VX", "VMSGTU_VX", "VMSGTU_VI", "VMSGT_VX", "VMSGT_VI",
  "VMACC_VV", "VMACC_VX", "VNMSAC_VV", "VNMSAC_VX", "VMADD_VV", "VMADD_VX",
  "VNMSUB_VV", "VNMSUB_VX", "VMERGE_VVM", "VMERGE_VXM", "VMERGE_VIM",
  "VMV_V_V", "VMV_V_X", "VMV_V_I", "VMV_X_S", "VMV_S_X", "VID_V", "VCPOP_M",
  "VFIRST_M", "VSLIDEUP_VX", "VSLIDEUP_VI", "VSLIDEDOWN_VX", "VSLIDEDOWN_VI",
  "VSLIDE1UP_VX", "VSLIDE1DOWN_VX", "VRGATHER_VV", "VRGATHER_VX",
  "VRGATHER_VI", "VREDSUM_VS", "VREDAND_VS", "VREDOR_VS", "VREDXOR_VS",
  "VREDMINU_VS", "VREDMIN_VS", "VREDMAXU_VS", "VREDMAX_VS", "VWREDSUMU_VS",
  "VWREDSUM_VS", "VZEXT_VF2", "VSEXT_VF2", "VZEXT_VF4", "VSEXT_VF4",
  "VZEXT_VF8", "VSEXT_VF8", "VMAND_MM", "VMNAND_MM", "VMANDN_MM", "VMXOR_MM",
  "VMOR_MM", "VMNOR_MM", "VMORN_MM", "VMXNOR_MM", "VFMV_F_S", "VFMV_S_F",
  "VFMV_V_F", "VFMERGE_VFM", "VMFEQ_VV", "VMFEQ_VF", "VMFNE_VV", "VMFNE_VF",
  "VMFLT_VV", "VMFLT_VF", "VMFLE_VV", "VMFLE_VF", "VMFGT_VF", "VMFGE_VF"
], [(vec)]>;

// Vector floating point (dynamic rounding mode; arithmetic assumes RNE as
// the scalar instructions with rm = dyn do).
def : Sem<[
  "VFADD_VV", "VFADD_VF", "VFSUB_VV", "VFSUB_VF", "VFRSUB_VF", "VFMUL_VV",
  "VFMUL_VF", "VFDIV_VV", "VFDIV_VF", "VFRDIV_VF", "VFMIN_VV", "VFMIN_VF",
  "VFMAX_VV", "VFMAX_VF", "VFSGNJ_VV", "VFSGNJ_VF", "VFSGNJN_VV",
  "VFSGNJN_VF", "VFSGNJX_VV", "VFSGNJX_VF", "VFSQRT_V", "VFCLASS_V",
  "VFMACC_VV", "VFMACC_VF", "VFNMACC_VV", "VFNMACC_VF", "VFMSAC_VV",
  "VFMSAC_VF", "VFNMSAC_VV", "VFNMSAC_VF", "VFMADD_VV", "VFMADD_VF",
  "VFNMADD_VV", "VFNMADD_VF", "VFMSUB_VV", "VFMSUB_VF", "VFNMSUB_VV",
  "VFNMSUB_VF", "VFWADD_VV", "VFWADD_VF", "VFWADD_WV", "VFWADD_WF",
  "VFWSUB_VV", "VFWSUB_VF", "VFWSUB_WV", "VFWSUB_WF", "VFWMUL_VV",
  "VFWMUL_VF", "VFWMACC_VV", "VFWMACC_VF", "VFWNMACC_VV", "VFWNMACC_VF",
  "VFWMSAC_VV", "VFWMSAC_VF", "VFWNMSAC_VV", "VFWNMSAC_VF", "VFCVT_XU_F_V",
  "VFCVT_X_F_V", "VFCVT_RTZ_XU_F_V", "VFCVT_RTZ_X_F_V", "VFCVT_F_XU_V",
  "VFCVT_F_X_V", "VFWCVT_XU_F_V", "VFWCVT_X_F_V", "VFWCVT_RTZ_XU_F_V",
  "VFWCVT_RTZ_X_F_V", "VFWCVT_F_XU_V", "VFWCVT_F_X_V", "VFWCVT_F_F_V",
  "VFNCVT_XU_F_W", "VFNCVT_X_F_W", "VFNCVT_RTZ_XU_F_W", "VFNCVT_RTZ_X_F_W",
  "VFNCVT_F_XU_W", "VFNCVT_F_X_W", "VFNCVT_F_F_W", "VFNCVT_ROD_F_F_W",
  "VFREDOSUM_VS", "VFREDUSUM_VS", "VFREDMIN_VS", "VFREDMAX_VS",
  "VFWREDOSUM_VS", "VFWREDUSUM_VS", "VFSLIDE1UP_VF", "VFSLIDE1DOWN_VF", "VFREC7_V", "VFRSQRT7_V"
], [(vec)]>;

// Add-with-carry, mask scans, compress, 16-bit-index gather.
def : Sem<[
  "VADC_VVM", "VADC_VXM", "VADC_VIM", "VSBC_VVM", "VSBC_VXM", "VMADC_VVM",
  "VMADC_VXM", "VMADC_VIM", "VMADC_VV", "VMADC_VX", "VMADC_VI", "VMSBC_VVM",
  "VMSBC_VXM", "VMSBC_VV", "VMSBC_VX", "VIOTA_M", "VMSBF_M", "VMSIF_M",
  "VMSOF_M", "VCOMPRESS_VM", "VRGATHEREI16_VV"
], [(vec)]>;

// Segment loads and stores (nf fields per element).
def : Sem<[
  "VLSEG2E8_V", "VLSEG2E8FF_V", "VSSEG2E8_V", "VLSSEG2E8_V", "VSSSEG2E8_V",
  "VLUXSEG2EI8_V", "VLOXSEG2EI8_V", "VSUXSEG2EI8_V", "VSOXSEG2EI8_V",
  "VLSEG2E16_V", "VLSEG2E16FF_V", "VSSEG2E16_V", "VLSSEG2E16_V",
  "VSSSEG2E16_V", "VLUXSEG2EI16_V", "VLOXSEG2EI16_V", "VSUXSEG2EI16_V",
  "VSOXSEG2EI16_V", "VLSEG2E32_V", "VLSEG2E32FF_V", "VSSEG2E32_V",
  "VLSSEG2E32_V", "VSSSEG2E32_V", "VLUXSEG2EI32_V", "VLOXSEG2EI32_V",
  "VSUXSEG2EI32_V", "VSOXSEG2EI32_V", "VLSEG2E64_V", "VLSEG2E64FF_V",
  "VSSEG2E64_V", "VLSSEG2E64_V", "VSSSEG2E64_V", "VLUXSEG2EI64_V",
  "VLOXSEG2EI64_V", "VSUXSEG2EI64_V", "VSOXSEG2EI64_V", "VLSEG3E8_V",
  "VLSEG3E8FF_V", "VSSEG3E8_V", "VLSSEG3E8_V", "VSSSEG3E8_V", "VLUXSEG3EI8_V",
  "VLOXSEG3EI8_V", "VSUXSEG3EI8_V", "VSOXSEG3EI8_V", "VLSEG3E16_V",
  "VLSEG3E16FF_V", "VSSEG3E16_V", "VLSSEG3E16_V", "VSSSEG3E16_V",
  "VLUXSEG3EI16_V", "VLOXSEG3EI16_V", "VSUXSEG3EI16_V", "VSOXSEG3EI16_V",
  "VLSEG3E32_V", "VLSEG3E32FF_V", "VSSEG3E32_V", "VLSSEG3E32_V",
  "VSSSEG3E32_V", "VLUXSEG3EI32_V", "VLOXSEG3EI32_V", "VSUXSEG3EI32_V",
  "VSOXSEG3EI32_V", "VLSEG3E64_V", "VLSEG3E64FF_V", "VSSEG3E64_V",
  "VLSSEG3E64_V", "VSSSEG3E64_V", "VLUXSEG3EI64_V", "VLOXSEG3EI64_V",
  "VSUXSEG3EI64_V", "VSOXSEG3EI64_V", "VLSEG4E8_V", "VLSEG4E8FF_V",
  "VSSEG4E8_V", "VLSSEG4E8_V", "VSSSEG4E8_V", "VLUXSEG4EI8_V",
  "VLOXSEG4EI8_V", "VSUXSEG4EI8_V", "VSOXSEG4EI8_V", "VLSEG4E16_V",
  "VLSEG4E16FF_V", "VSSEG4E16_V", "VLSSEG4E16_V", "VSSSEG4E16_V",
  "VLUXSEG4EI16_V", "VLOXSEG4EI16_V", "VSUXSEG4EI16_V", "VSOXSEG4EI16_V",
  "VLSEG4E32_V", "VLSEG4E32FF_V", "VSSEG4E32_V", "VLSSEG4E32_V",
  "VSSSEG4E32_V", "VLUXSEG4EI32_V", "VLOXSEG4EI32_V", "VSUXSEG4EI32_V",
  "VSOXSEG4EI32_V", "VLSEG4E64_V", "VLSEG4E64FF_V", "VSSEG4E64_V",
  "VLSSEG4E64_V", "VSSSEG4E64_V", "VLUXSEG4EI64_V", "VLOXSEG4EI64_V",
  "VSUXSEG4EI64_V", "VSOXSEG4EI64_V", "VLSEG5E8_V", "VLSEG5E8FF_V",
  "VSSEG5E8_V", "VLSSEG5E8_V", "VSSSEG5E8_V", "VLUXSEG5EI8_V",
  "VLOXSEG5EI8_V", "VSUXSEG5EI8_V", "VSOXSEG5EI8_V", "VLSEG5E16_V",
  "VLSEG5E16FF_V", "VSSEG5E16_V", "VLSSEG5E16_V", "VSSSEG5E16_V",
  "VLUXSEG5EI16_V", "VLOXSEG5EI16_V", "VSUXSEG5EI16_V", "VSOXSEG5EI16_V",
  "VLSEG5E32_V", "VLSEG5E32FF_V", "VSSEG5E32_V", "VLSSEG5E32_V",
  "VSSSEG5E32_V", "VLUXSEG5EI32_V", "VLOXSEG5EI32_V", "VSUXSEG5EI32_V",
  "VSOXSEG5EI32_V", "VLSEG5E64_V", "VLSEG5E64FF_V", "VSSEG5E64_V",
  "VLSSEG5E64_V", "VSSSEG5E64_V", "VLUXSEG5EI64_V", "VLOXSEG5EI64_V",
  "VSUXSEG5EI64_V", "VSOXSEG5EI64_V", "VLSEG6E8_V", "VLSEG6E8FF_V",
  "VSSEG6E8_V", "VLSSEG6E8_V", "VSSSEG6E8_V", "VLUXSEG6EI8_V",
  "VLOXSEG6EI8_V", "VSUXSEG6EI8_V", "VSOXSEG6EI8_V", "VLSEG6E16_V",
  "VLSEG6E16FF_V", "VSSEG6E16_V", "VLSSEG6E16_V", "VSSSEG6E16_V",
  "VLUXSEG6EI16_V", "VLOXSEG6EI16_V", "VSUXSEG6EI16_V", "VSOXSEG6EI16_V",
  "VLSEG6E32_V", "VLSEG6E32FF_V", "VSSEG6E32_V", "VLSSEG6E32_V",
  "VSSSEG6E32_V", "VLUXSEG6EI32_V", "VLOXSEG6EI32_V", "VSUXSEG6EI32_V",
  "VSOXSEG6EI32_V", "VLSEG6E64_V", "VLSEG6E64FF_V", "VSSEG6E64_V",
  "VLSSEG6E64_V", "VSSSEG6E64_V", "VLUXSEG6EI64_V", "VLOXSEG6EI64_V",
  "VSUXSEG6EI64_V", "VSOXSEG6EI64_V", "VLSEG7E8_V", "VLSEG7E8FF_V",
  "VSSEG7E8_V", "VLSSEG7E8_V", "VSSSEG7E8_V", "VLUXSEG7EI8_V",
  "VLOXSEG7EI8_V", "VSUXSEG7EI8_V", "VSOXSEG7EI8_V", "VLSEG7E16_V",
  "VLSEG7E16FF_V", "VSSEG7E16_V", "VLSSEG7E16_V", "VSSSEG7E16_V",
  "VLUXSEG7EI16_V", "VLOXSEG7EI16_V", "VSUXSEG7EI16_V", "VSOXSEG7EI16_V",
  "VLSEG7E32_V", "VLSEG7E32FF_V", "VSSEG7E32_V", "VLSSEG7E32_V",
  "VSSSEG7E32_V", "VLUXSEG7EI32_V", "VLOXSEG7EI32_V", "VSUXSEG7EI32_V",
  "VSOXSEG7EI32_V", "VLSEG7E64_V", "VLSEG7E64FF_V", "VSSEG7E64_V",
  "VLSSEG7E64_V", "VSSSEG7E64_V", "VLUXSEG7EI64_V", "VLOXSEG7EI64_V",
  "VSUXSEG7EI64_V", "VSOXSEG7EI64_V", "VLSEG8E8_V", "VLSEG8E8FF_V",
  "VSSEG8E8_V", "VLSSEG8E8_V", "VSSSEG8E8_V", "VLUXSEG8EI8_V",
  "VLOXSEG8EI8_V", "VSUXSEG8EI8_V", "VSOXSEG8EI8_V", "VLSEG8E16_V",
  "VLSEG8E16FF_V", "VSSEG8E16_V", "VLSSEG8E16_V", "VSSSEG8E16_V",
  "VLUXSEG8EI16_V", "VLOXSEG8EI16_V", "VSUXSEG8EI16_V", "VSOXSEG8EI16_V",
  "VLSEG8E32_V", "VLSEG8E32FF_V", "VSSEG8E32_V", "VLSSEG8E32_V",
  "VSSSEG8E32_V", "VLUXSEG8EI32_V", "VLOXSEG8EI32_V", "VSUXSEG8EI32_V",
  "VSOXSEG8EI32_V", "VLSEG8E64_V", "VLSEG8E64FF_V", "VSSEG8E64_V",
  "VLSSEG8E64_V", "VSSSEG8E64_V", "VLUXSEG8EI64_V", "VLOXSEG8EI64_V",
  "VSUXSEG8EI64_V", "VSOXSEG8EI64_V"
], [(vec)]>;
