add_mlir_dialect_library(KraftwerkClrDialect
  ClrDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${KRAFTWERK_SOURCE_DIR}/include/kraftwerk/Dialect/Clr

  DEPENDS
  MLIRClrOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRControlFlowDialect
  )
