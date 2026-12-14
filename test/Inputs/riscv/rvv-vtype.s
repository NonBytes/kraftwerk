# The vtype dataflow: vector instructions lift for the vtype every path
# into them sets with an immediate.
        .option norvc
        .text
        .globl  novtype
novtype:                        # no vsetvli: vtype unknown
        vadd.vv v8, v8, v9
        ret

        .globl  same
same:                           # both paths e32, m1 (different vl)
        beqz    a0, 1f
        vsetivli zero, 4, e32, m1, ta, ma
        j       2f
1:      vsetivli zero, 3, e32, m1, ta, ma
2:      vadd.vv v8, v8, v9
        vmv.x.s a0, v8
        ret

        .globl  mixed
mixed:                          # e32 on one path, e64 on the other
        beqz    a0, 1f
        vsetivli zero, 4, e32, m1, ta, ma
        j       2f
1:      vsetivli zero, 2, e64, m1, ta, ma
2:      vadd.vv v8, v8, v9
        ret

        .globl  aftercall
aftercall:                      # a call may change vtype
        addi    sp, sp, -16
        sd      ra, 8(sp)
        vsetivli zero, 4, e32, m1, ta, ma
        call    same
        vadd.vv v8, v8, v9
        ld      ra, 8(sp)
        addi    sp, sp, 16
        ret

        .globl  vlenb_bytes
vlenb_bytes:                    # VLEN / 8
        csrr    a0, vlenb
        ret
