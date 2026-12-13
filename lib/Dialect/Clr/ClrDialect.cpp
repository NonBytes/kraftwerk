//===- ClrDialect.cpp - .NET CLR MLIR dialect -----------------------------===//

#include "kraftwerk/Dialect/Clr/ClrDialect.h"
#include "kraftwerk/Dialect/Clr/ClrOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace kraftwerk::clrir;

#include "kraftwerk/Dialect/Clr/ClrOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "kraftwerk/Dialect/Clr/ClrOpsTypes.cpp.inc"

void ClrDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "kraftwerk/Dialect/Clr/ClrOpsTypes.cpp.inc"
      >();
}

void ClrDialect::initialize() {
  registerTypes();
  addOperations<
#define GET_OP_LIST
#include "kraftwerk/Dialect/Clr/ClrOps.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/Clr/ClrOps.cpp.inc"
