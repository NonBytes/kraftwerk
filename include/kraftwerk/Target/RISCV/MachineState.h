//===- MachineState.h - RISC-V (RV64) machine state layout -----*- C++ -*-===//
//
// The lifted function signature and every block's arguments are the full
// machine state in this order:
//   x1-x31 (i64), f0-f31 (i64), frm (i64, the dynamic rounding mode in the
//   low 3 bits), memory.
// x0 is not state (reads give 0, writes are dropped). pc is not state.
// Single-precision values in f registers are NaN-boxed: a 32-bit read of a
// register whose upper 32 bits are not all ones gives the canonical NaN.
// fflags is not modelled (reads as 0), as FPSR on AArch64.
// The C struct `kraftwerk_rv64_state` (lifted test wrappers) uses the same
// order (StateLayout).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_RISCV_MACHINESTATE_H
#define KRAFTWERK_TARGET_RISCV_MACHINESTATE_H

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstdint>

namespace kraftwerk::rv {

/// x1-x31 by register number (x0 has no state slot): `Reg::X5` is t0.
enum class Reg : unsigned {
  X1 = 1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12, X13, X14, X15,
  X16, X17, X18, X19, X20, X21, X22, X23, X24, X25, X26, X27, X28, X29,
  X30, X31
};

constexpr unsigned kNumXRegs = 31; // x1-x31
constexpr unsigned kNumFRegs = 32;
constexpr unsigned kNumVRegs = 32;
/// VLEN: the vector registers are fixed at 128 bits (RVA23's minimum).
constexpr unsigned kVlen = 128;
constexpr unsigned kFIdx0 = kNumXRegs;
constexpr unsigned kFrmIdx = kFIdx0 + kNumFRegs;
constexpr unsigned kVIdx0 = kFrmIdx + 1;
constexpr unsigned kVlIdx = kVIdx0 + kNumVRegs;
constexpr unsigned kVtypeIdx = kVlIdx + 1;
constexpr unsigned kMemIdx = kVtypeIdx + 1;
constexpr unsigned kNumStateValues = kMemIdx + 1;
/// State index of x`n` (n = 1..31).
constexpr unsigned xIdx(unsigned n) { return n - 1; }

// Must match the RISC-V layout in Target/Common (ArchState.cpp,
// Convention.cpp).
static_assert(kFIdx0 == 31 && kFrmIdx == 63 && kVIdx0 == 64 &&
                  kVlIdx == 96 && kVtypeIdx == 97 && kMemIdx == 98,
              "RISC-V state layout changed: update Target/Common");

/// Rounding modes as encoded (frm and the instruction's rm field).
enum class RoundingMode : unsigned { RNE, RTZ, RDN, RUP, RMM, Dyn = 7 };

/// SSA values of the machine state at one program point.
struct MachineState {
  std::array<mlir::Value, kNumXRegs> x; // x1-x31 at [n - 1]
  std::array<mlir::Value, kNumFRegs> f;
  mlir::Value frm;
  std::array<mlir::Value, kNumVRegs> v; // i128 each
  mlir::Value vl, vtype;
  mlir::Value mem;

  mlir::Value &xr(unsigned n) { return x[n - 1]; }
  llvm::SmallVector<mlir::Value> flatten() const;
  static MachineState fromRange(mlir::ValueRange values);
};

/// C layout used by test wrappers: field offsets in bytes.
struct StateLayout {
  /// x`n`, n = 1..31.
  static constexpr unsigned x(unsigned n) { return 8 * (n - 1); }
  static constexpr unsigned f(unsigned i) { return 248 + 8 * i; }
  static constexpr unsigned frm = 248 + 8 * kNumFRegs;
  static constexpr unsigned v(unsigned i) { return frm + 8 + 16 * i; }
  static constexpr unsigned vl = frm + 8 + 16 * kNumVRegs;
  static constexpr unsigned vtype = vl + 8;
  static constexpr unsigned size = vtype + 8;
};

} // namespace kraftwerk::rv

#endif
