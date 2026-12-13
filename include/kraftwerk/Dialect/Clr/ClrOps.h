#ifndef KRAFTWERK_DIALECT_CLR_CLROPS_H
#define KRAFTWERK_DIALECT_CLR_CLROPS_H

#include "kraftwerk/Dialect/Clr/ClrDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_TYPEDEF_CLASSES
#include "kraftwerk/Dialect/Clr/ClrOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/Clr/ClrOps.h.inc"

#endif
