add_mlir_library(KraftwerkClrToC
  PseudoCSharp.cpp

  LINK_LIBS PUBLIC
  KraftwerkClr
  KraftwerkClrDialect
  KraftwerkCil
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRIR
  )
