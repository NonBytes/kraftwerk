# glibc's RV32 _start, reduced (glibc-start.s with 4-byte stack slots):
# load_gp sets gp to __global_pointer$, then main goes to
# __libc_start_main in a0. With relaxation `call` becomes c.jal (RV32
# only); `counter` is small data near gp, so with --relax-gp lld turns its
# lui pairs into gp-relative accesses.
        .text
        .globl _start
_start:
        call    load_gp
        mv      a5, a0
        lla     a0, main_impl
        lw      a1, 0(sp)
        addi    a2, sp, 4
        li      a3, 0
        li      a4, 0
        mv      a6, sp
        call    libc_start
        ebreak
load_gp:
        .option push
        .option norelax
        lla     gp, __global_pointer$
        .option pop
        ret
libc_start:
        j       libc_start
main_impl:
        lui     a1, %hi(counter)
        lw      a0, %lo(counter)(a1)
        addi    a0, a0, 7
        lui     a1, %hi(counter)
        sw      a0, %lo(counter)(a1)
        ret

        .section .sdata,"aw"
        .p2align 2
counter:
        .word   35
