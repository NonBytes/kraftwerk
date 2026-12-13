    .text
    .globl "??1MyCtx@@QEAA@XZ"
"??1MyCtx@@QEAA@XZ":
    ret

    .globl "??_V@YAXPEAX@Z"
"??_V@YAXPEAX@Z":
    ret

    .globl cleanup_helper
cleanup_helper:
    push %rbx
    sub $0x20, %rsp
    mov (%rcx), %rbx
    test %rbx, %rbx
    jz .Ldone
    mov %rbx, %rcx
    call "??1MyCtx@@QEAA@XZ"
    mov %rbx, %rcx
    call "??_V@YAXPEAX@Z"
.Ldone:
    add $0x20, %rsp
    pop %rbx
    ret
