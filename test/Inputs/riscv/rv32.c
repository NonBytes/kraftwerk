// RV32 test functions: the operations whose result depends on XLEN (signed
// compares, right shifts, shift amounts, high products, signed division,
// bit counts, rotates, bit indices), 64-bit arithmetic in register pairs,
// FP under ILP32D, memory and calls. Built with -march=rv32gc (and
// rv32gc_zba_zbb_zbs for the bit-manipulation functions).
#include <stdint.h>

typedef int32_t i32;
typedef uint32_t u32;

i32 add3(i32 a, i32 b, i32 c) { return a + b + c; }
i32 slt_mix(i32 a, i32 b) { return (a < b) * 3 + ((u32)a < (u32)b) * 5 + (a < -7); }
i32 shifts(i32 a, u32 b, i32 c) {
  return (a >> (b & 31)) ^ (i32)((u32)a >> (c & 31)) ^ (a << (b & 31)) ^
         (a >> 7) ^ (i32)((u32)a >> 9);
}
i32 mulh_mix(i32 a, i32 b) {
  int64_t p = (int64_t)a * b;
  uint64_t q = (uint64_t)(u32)a * (u32)b;
  int64_t r = (int64_t)a * (u32)b;
  return (i32)(p >> 32) + (i32)(q >> 32) * 3 + (i32)(r >> 32) * 7;
}
i32 divmod(i32 a, i32 b) {
  if (b == 0)
    return -1;
  return a / b * 3 + a % b + (i32)((u32)a / (u32)b) + (i32)((u32)a % (u32)b);
}
i32 branchy(i32 a, i32 b) {
  i32 r = 0;
  if (a < b)
    r += 1;
  if (a >= -100)
    r += 2;
  if ((u32)a > (u32)b)
    r += 4;
  if (a == b)
    r += 8;
  return r;
}
i32 clamp(i32 v, i32 lo, i32 hi) { return v < lo ? lo : v > hi ? hi : v; }
int64_t add64(int64_t a, int64_t b) { return a + b * 3; }
int64_t shl64(int64_t a, u32 n) { return a << (n & 63); }
int64_t sra64(int64_t a, u32 n) { return a >> (n & 63); }
uint64_t mul64(uint64_t a, uint64_t b) { return a * b; }
i32 cmp64(int64_t a, int64_t b) { return (a < b) + 2 * ((uint64_t)a < (uint64_t)b); }
i32 sext_ops(i32 a) { return (int8_t)a + (int16_t)(a >> 3) + (uint8_t)(a >> 5) + (uint16_t)(a >> 2); }
i32 popcount_loop(u32 x) {
  i32 n = 0;
  while (x) {
    x &= x - 1;
    ++n;
  }
  return n;
}
i32 fib(i32 n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
i32 sum_array(const i32 *p, i32 n) {
  i32 s = 0;
  for (i32 i = 0; i < n; ++i)
    s += p[i] * (i + 1);
  return s;
}
void store_mix(u32 *p, u32 v) {
  p[0] = v;
  ((uint16_t *)p)[2] = (uint16_t)(v >> 3);
  ((uint8_t *)p)[6] = (uint8_t)(v >> 11);
  ((int8_t *)p)[7] = (int8_t)(((int8_t *)p)[0] + 1);
}
__attribute__((noinline)) i32 callee_mix(i32 a, i32 b) { return a * 7 - (b >> 2); }
i32 caller(i32 a, i32 b) { return callee_mix(a, b) + callee_mix(b, a); }
double fp_mix(double a, double b) { return a * b + __builtin_sqrt(a < 0 ? -a : a) - b / 3.0; }
float fp_single(float a, float b) { return a * 0.25f + b; }
i32 fp_to_int(double a, float b) { return (i32)a + (i32)(b * 3.0f) + (a < (double)b); }
double fp_from_int(i32 a, u32 b) { return (double)a * 0.5 + (double)b; }
i32 switch_dense(i32 x) {
  switch (x) {
  case 0: return 11;
  case 1: return 23;
  case 2: return 37;
  case 3: return 41;
  case 4: return 59;
  case 5: return 61;
  case 6: return 73;
  default: return -1;
  }
}

#if defined(__riscv_zbb)
i32 zbb_ops(u32 a, u32 b) {
  return __builtin_clz(a | 1) + __builtin_ctz(b | 0x80000000u) * 3 +
         __builtin_popcount(a) * 5 + (i32)((a << (b & 31)) | (a >> (-b & 31))) +
         (i32)__builtin_bswap32(b) + ((i32)a < (i32)b ? (i32)a : (i32)b) +
         ((u32)a > b ? a : b);
}
i32 zbs_ops(u32 a, u32 b) {
  return (i32)((a | (1u << (b & 31))) ^ (a & ~(1u << ((b >> 5) & 31))) ^
               ((a >> (b & 31)) & 1) ^ (a ^ (1u << 13)));
}
#endif
