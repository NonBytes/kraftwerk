set(LLVM_TARGET_DEFINITIONS RISCVSemantics.td)
tablegen(KRAFTWERK RISCVSemantics.inc -gen-rv-semantics
  -I ${KRAFTWERK_SOURCE_DIR}/include)
add_public_tablegen_target(KraftwerkRISCVSemanticsIncGen)

set(LLVM_LINK_COMPONENTS
  RISCVDesc
  RISCVDisassembler
  RISCVInfo
  MC
  MCDisassembler
  Support
  TargetParser
  )

add_mlir_library(KraftwerkRISCV
  RISCVSemantics.cpp
  Decoder.cpp
  Lifter.cpp
  MachineState.cpp
  SemBuilder.cpp
  Vector.cpp

  DEPENDS
  KraftwerkRISCVSemanticsIncGen

  LINK_LIBS PUBLIC
  KraftwerkMach
  KraftwerkSupport
  KraftwerkTargetCommon
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMathDialect
  )
target_include_directories(obj.KraftwerkRISCV PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
