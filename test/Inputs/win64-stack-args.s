.intel_syntax noprefix
.text
.globl sum_win64_stack_args
sum_win64_stack_args:
  mov rax, [rsp + 0x28]
  add rax, [rsp + 0x30]
  add rax, rcx
  ret
