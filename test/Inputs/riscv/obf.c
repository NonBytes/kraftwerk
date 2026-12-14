// A protector-style RISC-V sample (our own, no third-party material; the
// AArch64 one in test/Inputs/aarch64/obf.c with RISC-V traps): MBA-obfuscated
// arithmetic, opaque predicates in front of junk, and a
// control-flow-flattened function. The empty asm statements stop the
// compiler from undoing the obfuscation.
#include <stdint.h>

#define HIDE(v) __asm__ volatile("" : "+r"(v))

// x + y as an MBA: (x ^ y) + 2 * (x & y).
uint64_t mba_add(uint64_t x, uint64_t y) {
  uint64_t a = x ^ y, b = x & y;
  HIDE(a);
  HIDE(b);
  return a + 2 * b;
}
// x - y as (x ^ ~y) + 2 * (x | y) + 1 - ... : x + ~y + 1 with ~y hidden.
uint64_t mba_sub(uint64_t x, uint64_t y) {
  uint64_t ny = ~y;
  HIDE(ny);
  uint64_t a = x ^ ny, b = x & ny;
  HIDE(a);
  return a + 2 * b + 1;
}
// x ^ y as (x | y) - (x & y), nested in a polynomial identity.
uint32_t mba_xor(uint32_t x, uint32_t y) {
  uint32_t o = x | y, n = x & y;
  HIDE(o);
  HIDE(n);
  return (o - n) + 3 * (x & ~x);
}

// Opaque predicate: x * (x + 1) is always even.
long opaque(long x, long y) {
  long t = x * (x + 1);
  HIDE(t);
  if ((t & 1) == 0)
    return x * 3 + y;
  // junk: never runs
  __asm__ volatile("unimp"); // illegal instruction
  return 0;
}
// Opaque predicate through the stack and an MBA: (x | 1) is never 0.
long opaque2(long x) {
  volatile long k = 7;
  long c = (x | 1) + (k - 7);
  HIDE(c);
  if (c != 0)
    return x ^ 0x5a5a;
  __asm__ volatile("unimp");
  return -1;
}

// Control-flow flattening: the function's blocks become cases of a
// dispatcher switch over a state variable.
long flattened(long x, long n) {
  long state = 3, acc = 0, i = 0;
  for (;;) {
    HIDE(state);
    switch (state) {
    case 3: acc = x; i = 0; state = 7; break;
    case 7: state = i < (n & 15) ? 1 : 9; break;
    case 1: acc = acc * 5 + i; state = 4; break;
    case 4: acc ^= acc >> 7; ++i; state = 7; break;
    case 9: return acc;
    default: return -1;
    }
  }
}

// String decryption (XOR with a rolling key) into a buffer.
void decrypt(char *out) {
  static const unsigned char enc[] = {0x2a, 0x1f, 0x0c, 0x13, 0x46, 0x5d, 0x0e,
                                      0x1a, 0x05, 0x52, 0x00};
  unsigned char k = 0x61;
  for (unsigned i = 0; i < sizeof enc; ++i) {
    out[i] = (char)(enc[i] ^ k);
    k = (unsigned char)(k * 3 + 1);
  }
}
