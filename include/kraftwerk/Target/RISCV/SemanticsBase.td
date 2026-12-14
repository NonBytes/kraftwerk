//===- SemanticsBase.td - RISC-V instruction semantics spec language -----===//
//
// RISC-V operands, machine state and statements on top of the shared core
// (kraftwerk-tblgen -gen-rv-semantics drives kraftwerk::rv::SemBuilder).
// Operand numbers are MC operand indices; see SemBuilder.h for how
// immediates and f registers are read.
//
//===----------------------------------------------------------------------===//

include "kraftwerk/Target/Common/SemanticsCore.td"

// Operands. Reads see the state at instruction start.
def op      : SemOp<"op", 0, 0, "setOp">;  // (op N): register or imm (i64)
def raw     : SemOp<"raw">;       // (raw N): f register bits, no box check
def xop     : SemOp<"xop">;       // (xop N): op N at XLEN width (RV32: low 32)
def imm     : SemOp<"imm">;       // (imm N): immediate (i64)
def lui     : SemOp<"lui">;       // (lui N): sext(imm20 << 12)
def auipc   : SemOp<"auipc">;     // (auipc N): pc + sext(imm20 << 12)
def pcrel   : SemOp<"pcrel">;     // (pcrel N): pc + imm N
def gpr     : SemOp<"gpr", 0, 0, "setGpr">; // (gpr R): x1-x31
def sw      : SemOp<"sw">;        // (sw V): low 32 bits sign-extended to 64
def zx      : SemOp<"zx">;        // (zx V): zext to 64
def sx      : SemOp<"sx">;        // (sx V): sext to 64
def b64     : SemOp<"b64">;       // (b64 C): i1 as 0/1 at 64 bits
def shamt   : SemOp<"shamt">;     // (shamt LIKE, C): C mod LIKE's width
def id      : SemOp<"id">;        // (id V): V

// RISC-V arithmetic.
def divr    : ArithOp<"divR">;    // x / 0 = -1, INT_MIN / -1 = INT_MIN
def divur   : ArithOp<"divuR">;
def remr    : ArithOp<"remR">;    // x % 0 = x, INT_MIN % -1 = 0
def remur   : ArithOp<"remuR">;
def mulhsu  : ArithOp<"mulhsu">;
def orcb    : SemOp<"orcb">;
def clmul   : SemOp<"clmul">;     // (clmul A, B, KIND): 0 low, 1 high, 2 rev

// Control and system.
def jal     : StmtOp<"jal">;      // (jal RD, OFF)
def cjal    : StmtOp<"cjal">;     // (cjal OFF): RV32 c.jal
def jalr    : StmtOp<"jalr">;     // (jalr RD, RS, OFF)
def cjr     : StmtOp<"cjr">;      // (cjr RS)
def cjalr   : StmtOp<"cjalr">;    // (cjalr RS)
def ecall   : StmtOp<"ecall">;
def csr     : StmtOp<"csr">;
def vec     : StmtOp<"vec">;      // (vec): any RVV instruction (Vector.cpp)      // (csr KIND, SRC, WRITE): rd = op 0, csr imm 1

// Floating point (see SemBuilder.h: canonical NaNs, NaN boxing, modes).
def fbin    : SemOp<"fbin">;      // (fbin "add|sub|mul|div", A, B, RM)
def fsqrtr  : SemOp<"fsqrtR">;    // (fsqrtr A, RM)
def fmar    : SemOp<"fmaR">;      // (fmar A, B, C, NEGP, NEGC, RM)
def fminr   : SemOp<"fminR">;
def fmaxr   : SemOp<"fmaxR">;
def fminmr  : SemOp<"fminmR">;
def fmaxmr  : SemOp<"fmaxmR">;
def fsgnj   : SemOp<"fsgnj">;     // (fsgnj KIND, A, B)
def fcmpr   : SemOp<"fcmpR">;     // (fcmpr "PRED", A, B): 0/1 at 64 bits
def fclass  : SemOp<"fclass">;
def fcvti   : SemOp<"fcvtI">;     // (fcvti W, SIGNED, F, RM)
def fcvtf   : SemOp<"fcvtF">;     // (fcvtf FW, SIGNED, V, RM)
def fcvtff  : SemOp<"fcvtFF">;    // (fcvtff FW, F, RM)
def froundr : SemOp<"froundR">;   // (froundr F, RM)
def fli     : SemOp<"fli">;       // (fli N, W)
def fcvtmod : SemOp<"fcvtmod">;
def canon   : SemOp<"canon">;     // (canon F): NaN -> canonical NaN

def X1 : Reg<"X1">; def X2 : Reg<"X2">;

// One semantic for the MC opcodes in `Mnemonics`. Candidates for an opcode
// are tried in definition order; `Pred` is a C++ condition over `sb`.
class Sem<list<string> opcodes, list<dag> body> {
  list<string> Mnemonics = opcodes;
  list<dag> Body = body;
  string Pred = "";
}
