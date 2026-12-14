    .text
    .globl stack_addr_xor
stack_addr_xor:
    sub $0x48, %rsp
    movabs $0x123456789abcdef0, %rax
    xor %rsp, %rax
    mov %rax, 0x38(%rsp)
    mov %rcx, %rax
    xor 0x38(%rsp), %rax
    add $0x48, %rsp
    ret
