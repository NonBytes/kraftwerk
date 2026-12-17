add_llvm_executable(kraftwerk-extract
  kraftwerk-extract.cpp
  )
llvm_update_compile_flags(kraftwerk-extract)

find_package(Threads REQUIRED)
target_link_libraries(kraftwerk-extract PRIVATE
  KraftwerkService
  KraftwerkSupport
  LLVMDemangle
  LLVMSupport
  Threads::Threads
  )
