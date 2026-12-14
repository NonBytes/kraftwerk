//===- Lifter.h - RISC-V function lifter -----------------------*- C++ -*-===//
//
// Built only with an LLVM that has the RISCV target (KRAFTWERK_HAVE_RISCV).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_RISCV_LIFTER_H
#define KRAFTWERK_TARGET_RISCV_LIFTER_H

#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/Common/Lifter.h"

#include <memory>
#include <string>
#include <vector>

namespace kraftwerk::rv {

using common::LiftOptions;

/// The RISC-V (RV64) front end for common::liftFunction.
std::unique_ptr<common::FrontEnd> createFrontEnd(const BinaryImage &image);

/// Lifts the RISC-V function at `entry` into `module` as `func.func @name`.
/// The signature is (MachineState) -> (MachineState); see MachineState.h.
mlir::FailureOr<mlir::func::FuncOp>
liftFunction(mlir::ModuleOp module, const BinaryImage &image, uint64_t entry,
             llvm::StringRef name, const LiftOptions &options = {});

/// MC opcode names in the semantics that the linked LLVM does not know
/// (spelling mistakes in RISCVSemantics.td).
std::vector<std::string> unknownSemanticOpcodes();
/// Every MC opcode name (kraftwerk-lift --list-mc-opcodes --arch=riscv64).
std::vector<std::string> mcOpcodeNames();
/// The opcodes with a semantic (null-terminated).
const char *const *supportedOpcodes();

} // namespace kraftwerk::rv

#endif
