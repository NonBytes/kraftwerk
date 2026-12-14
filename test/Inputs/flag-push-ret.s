# Code-mutation idioms for test/Lift/flag-push-ret.test (written for this
# test): a jump through `call $+5; add [rsp], k; ret`, and moves wrapped in
# 16-bit flag pushes around a constant computation whose branch leaves the
# stack unbalanced on the side that is never taken.
        .intel_syntax noprefix
        .text

# getpc(x, y) = x + y, entered through `call $+5`.
        .globl getpc
getpc:
        call .Lnext
.Lnext:
        .att_syntax
        addq $(.Lbody - .Lnext), (%rsp)
        .intel_syntax noprefix
        ret
        ud2
.Lbody:
        lea rax, [rdi + rsi]
        ret

# flagwrap(x, y) = (u32)(x - y). eax is 0 after the chain, so the jne is
# never taken; taken, it would skip `popfw; pop rax` and return through a
# flags word.
        .globl flagwrap
flagwrap:
        push rax
        pushfw
        mov eax, 0x12345678
        pushfw
        not eax
        add eax, 0x11111111
        rol eax, 7
        popfw
        pushfw
        xor eax, 0x8d4c3d6a ^ 0x1e9a4b2f
        xor eax, 0x8d4c3d6a ^ 0x1e9a4b2f
        sub eax, (((~0x12345678 + 0x11111111) & 0xffffffff) << 7 | ((~0x12345678 + 0x11111111) & 0xffffffff) >> 25) & 0xffffffff
        popfw
        cmp eax, 0
        jne .Lmerge
        popfw
        pop rax
        jmp .Lmerge
.Lmerge:
        sub edi, esi
        mov eax, edi
        ret
