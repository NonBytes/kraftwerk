find_package(ZLIB REQUIRED)
set(LLVM_LINK_COMPONENTS Support)
add_llvm_library(KraftwerkClr
  Assembly.cpp
  CilInstruction.cpp
  IlPrinter.cpp
  Signature.cpp

  LINK_LIBS
  ZLIB::ZLIB
  )
