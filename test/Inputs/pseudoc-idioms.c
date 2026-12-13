#include <stdint.h>

extern void use_bufs(void *a, void *b);
extern void __security_check_cookie(uint64_t cookie);
extern uint64_t __security_cookie;
extern void loop_body(uint64_t i);

// 1. Named constant table: TableElement should use `aes_te0` instead of g_<addr>.
const uint32_t aes_te0[256] = {
  0x6363a5c6, 0x7c7c84f8, 0x777799ee, 0x7b7b8df6,
  0xf2f20dff, 0x6b6bbdd6, 0x6f6fb1de, 0xc5c55491,
};

uint32_t lookup_named_table(uint32_t w) {
  return aes_te0[(w >> 16) & 0xff];
}

// 2 & 3. Separate stack buffers + inline strcpy from constant string.
void stack_bufs_and_strcpy(void) {
  char buf1[32];
  char buf2[16];
  __builtin_memset(buf1, 0, sizeof(buf1));
  __builtin_memcpy(buf2, "Elimination", 12);
  use_bufs(buf1, buf2);
}

// 4. MSVC /GS-style stack cookie prologue/epilogue: should be hidden.
__attribute__((noinline))
uint64_t with_canary(uint64_t x) {
  uint64_t frame_val;
  uint64_t *slot = &frame_val;
  uint64_t frame = (uint64_t)&frame_val - 0x40;
  *slot = __security_cookie ^ frame;
  char buf[32];
  __builtin_memset(buf, 0, sizeof(buf));
  use_bufs(buf, (void *)x);
  __security_check_cookie(*slot ^ frame);
  return x + 1;
}

// 5. Guarded rotated loop with relational latch condition `i + 2 < n`.
volatile uint64_t g_acc;
void rotated_for(uint64_t n) {
  for (uint64_t i = 1; i < n; i += 2)
    g_acc ^= i;
}

// 6. String (begin, end) pair: second argument points to the NUL terminator.
void string_end_ptr(void) {
  static const char path[] = "/native_data/User.cfg";
  use_bufs((void *)path, (void *)(path + 21));
}
