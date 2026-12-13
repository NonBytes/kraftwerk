add_llvm_executable(kraftwerk-clr
  kraftwerk-clr.cpp
  )
target_link_libraries(kraftwerk-clr PRIVATE
  KraftwerkClr
  KraftwerkClrDialect
  KraftwerkCil
  KraftwerkClrToC
  MLIRIR
  MLIRSupport
  )
