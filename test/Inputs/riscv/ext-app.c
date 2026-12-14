// Calls ext_fn through the PLT (riscv32-elf.test; linked against
// ext-lib.c's shared object without a libc).
int ext_fn(int);
int use_ext(int a) { return ext_fn(a) + ext_fn(a + 1); }
