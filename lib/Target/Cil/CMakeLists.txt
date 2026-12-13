add_mlir_library(KraftwerkCil
  CilLift.cpp
  ClrDeobf.cpp
  ClrInterpreter.cpp

  LINK_LIBS PUBLIC
  KraftwerkClr
  KraftwerkClrDialect
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRTransforms
  )
