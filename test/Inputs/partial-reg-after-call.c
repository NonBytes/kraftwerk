#include <stdint.h>

extern int strncmp(const char *a, const char *b, uint64_t n);
extern void sink_bool(uint64_t x);
extern void ext_sink(const void *a, const void *b, int x);

// Partial-register write (`mov dil, 1`) into a caller-saved register clobbered
// by a prior call (`strncmp`): must not poison the defined low byte and
// collapse the merge with `xor edi, edi` to 0.
__attribute__((naked))
void check_and_pass(const char *a, const char *b, const uint8_t *flag) {
  asm volatile(
    "push %rbx\n"
    "push %r12\n"
    "sub $0x28, %rsp\n"
    "mov %rdx, %r12\n"
    "mov $12, %edx\n"
    "call strncmp@PLT\n"
    "test %eax, %eax\n"
    "sete %bl\n"
    "test %bl, %bl\n"
    "jnz 1f\n"
    "cmp %bl, (%r12)\n"
    "jnz 1f\n"
    "mov $1, %dil\n"
    "jmp 2f\n"
    "1:\n"
    "xor %edi, %edi\n"
    "2:\n"
    "call sink_bool@PLT\n"
    "add $0x28, %rsp\n"
    "pop %r12\n"
    "pop %rbx\n"
    "ret\n"
  );
}

static char rw_str[] = "GameMode";

void call_strings(int x) {
  ext_sink("hello world", u"wide message", x);
  ext_sink(rw_str, "another", x + 1);
}

const char *pick_string(int cond) {
  return cond ? "enabled" : "disabled";
}
