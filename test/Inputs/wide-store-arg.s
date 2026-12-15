# A 16-byte constant stored through the first argument (an SSE copy of a
# constant): the C view's `this` check must not read it as a vftable
# pointer (it is wider than 64 bits).
  .intel_syntax noprefix
  .text
  .globl fill
fill:
  movaps xmm0, xmmword ptr [rip + konst]
  movups xmmword ptr [rcx], xmm0
  ret
  .globl mainCRTStartup
mainCRTStartup:
  ret
  .section .rdata,"dr"
  .p2align 4
konst:
  .quad 0x1111111111111111, 0xF222222222222222
