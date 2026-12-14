// RISC-V functions for the difftest beyond basic.c: atomics (lr/sc loops
// and amo*), M, W forms, loads/stores of every width, calls, ecall, FP.
#include <stdint.h>

// A local array on the stack (sp-relative stores and loads).
uint64_t local_array(uint64_t seed, uint32_t n) {
  volatile uint64_t a[16];
  for (int i = 0; i < 16; ++i)
    a[i] = seed * (i + 1) ^ (seed >> i);
  uint64_t s = 0;
  for (uint32_t i = 0; i < (n & 15); ++i)
    s += a[i] * a[(i * 7) & 15];
  return s;
}

// Many live values.
uint64_t pressure(const uint64_t *p, uint32_t n) {
  uint64_t a = p[0], b = p[1], c = p[2], d = p[3], e = p[4], f = p[5];
  for (uint32_t i = 0; i < (n & 7); ++i) {
    a += b ^ c; b = (b << 3) | (c >> 61); c -= d * e;
    d ^= e + f; e = e * 5 + a; f = f - (a >> 7);
  }
  return a ^ b ^ c ^ d ^ e ^ f;
}

// Atomics: amoadd.d, lr.w/sc.w (cas), byte exchange (masked lr.w/sc.w
// without Zabha), amominu on a halfword (masked loop).
uint64_t fetch_add(uint64_t *p, uint64_t v) {
  return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}
int cas32(uint32_t *p, uint32_t expect, uint32_t desired) {
  return __atomic_compare_exchange_n(p, &expect, desired, 0, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE);
}
uint8_t xchg8(uint8_t *p, uint8_t v) {
  return __atomic_exchange_n(p, v, __ATOMIC_ACQ_REL);
}
int cas_hit(uint64_t *p, uint64_t desired) {
  uint64_t e = __atomic_load_n(p, __ATOMIC_RELAXED);
  int ok = __atomic_compare_exchange_n(p, &e, desired, 0, __ATOMIC_ACQ_REL,
                                       __ATOMIC_RELAXED);
  return ok * 2 + (int)(e & 1);
}
uint16_t umin16(uint16_t *p, uint16_t v) {
  return __atomic_fetch_min(p, v, __ATOMIC_RELAXED);
}
int32_t amo_mix(int32_t *p, int32_t v) {
  int32_t a = __atomic_fetch_xor(p, v, __ATOMIC_RELAXED);
  int32_t b = __atomic_fetch_max(p, v >> 3, __ATOMIC_RELAXED);
  int32_t c = __atomic_fetch_and(p, ~v, __ATOMIC_RELEASE);
  return a + b * 3 + c;
}

// Shifts and bit fields, W forms (addw/sllw/sraiw...).
uint32_t bitfields(uint32_t raw, uint32_t v) {
  uint32_t lo = raw & 0x1f, mid = (raw >> 5) & 0x3ff;
  raw &= ~(0x7fu << 20);
  raw |= (v & 0x7f) << 20;
  return raw + lo * mid;
}
int64_t sbits(int64_t x) { return (x << 7) >> 19; }
int32_t wforms(int32_t a, int32_t b, uint32_t s) {
  return (a << (s & 31)) + (b >> (s & 31)) - (int32_t)((uint32_t)a >> 3) +
         a * b;
}
uint64_t mul128_hi(uint64_t a, uint64_t b) {
  return (uint64_t)(((unsigned __int128)a * b) >> 64);
}
int64_t smul128_hi(int64_t a, int64_t b) {
  return (int64_t)(((__int128)a * b) >> 64);
}
int64_t mulhsu_like(int64_t a, uint64_t b) {
  return (int64_t)(((__int128)a * (unsigned __int128)b) >> 64);
}
// Division by zero and INT_MIN / -1 run as the hardware defines them.
int64_t div_raw(int64_t a, int64_t b) {
  int64_t q, r;
  __asm__("div %0, %2, %3\n rem %1, %2, %3" : "=&r"(q), "=&r"(r) : "r"(a), "r"(b));
  return q * 3 + r;
}
int32_t divw_raw(int32_t a, int32_t b) {
  int32_t q, r;
  __asm__("divw %0, %2, %3\n remuw %1, %2, %3" : "=&r"(q), "=&r"(r) : "r"(a), "r"(b));
  return q ^ r;
}
int64_t sdiv_any(int64_t a, int64_t b) { return b ? a / b : 0; }
uint32_t udiv_mod(uint32_t a, uint32_t b) { return b ? a / b * 31 + a % b : 7; }
int range_check(int64_t x, int64_t lo, int64_t hi, int64_t y) {
  return (x >= lo && x < hi) || (uint64_t)y < (uint64_t)lo;
}
int64_t slt_mix(int64_t a, int64_t b) {
  return (a < b) * 5 + ((uint64_t)a < (uint64_t)b) * 3 + (a < 17) + (a == b);
}

// Loads and stores of every width.
int64_t loads(const int8_t *b, const int16_t *h, const int32_t *w,
              const uint64_t *d) {
  return b[1] + h[2] + w[3] + (int64_t)d[1] + (uint8_t)b[5] + (uint16_t)h[7] +
         (uint32_t)w[4];
}
void stores(uint8_t *p, uint64_t v) {
  p[0] = (uint8_t)v;
  *(uint16_t *)(p + 2) = (uint16_t)(v >> 8);
  *(uint32_t *)(p + 4) = (uint32_t)(v >> 16);
  *(uint64_t *)(p + 8) = v * 3;
}
struct big {
  uint64_t a[6];
};
void copy_big(struct big *d, const struct big *s) { *d = *s; }

// The thread pointer register.
uint64_t thread_reg(uint64_t x) {
  uint64_t tp;
  __asm__("mv %0, tp" : "=r"(tp));
  return tp ^ x;
}

// More live values than caller-saved registers: s0-s11 are saved in the
// prologue (stack promotion removes the pairs).
#define A(n) uint64_t a##n = p[n];
#define U(n) a##n = a##n * 3 + (a##n >> 5) + x;
#define X(n) ^ a##n
uint64_t spills(const uint64_t *p, uint32_t n) {
  A(0) A(1) A(2) A(3) A(4) A(5) A(6) A(7) A(8) A(9) A(10) A(11) A(12) A(13)
  A(14) A(15) A(16) A(17) A(18) A(19) A(20) A(21) A(22) A(23) A(24) A(25)
  for (uint32_t t = 0; t < (n & 7); ++t) {
    uint64_t x = p[t + 26];
    U(0) U(1) U(2) U(3) U(4) U(5) U(6) U(7) U(8) U(9) U(10) U(11) U(12)
    U(13) U(14) U(15) U(16) U(17) U(18) U(19) U(20) U(21) U(22) U(23) U(24)
    U(25)
  }
  return 0 X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11)
      X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23)
      X(24) X(25);
}

// Calls (jal ra, tail calls); in the difftest callees run in Unicorn.
__attribute__((noinline)) uint64_t callee_mix(uint64_t a, uint64_t b) {
  return a * 7 + (b ^ (a >> 3));
}
uint64_t caller(uint64_t a, uint64_t b) {
  uint64_t x = callee_mix(a, b);
  uint64_t y = callee_mix(b, x);
  return x + y * 3;
}
uint64_t tail(uint64_t a) { return callee_mix(a + 1, a); }

// System calls (ecall): number in a7, arguments a0-a5, result a0; the
// difftest runs a fake kernel on both sides.
static inline long sys3(long nr, long a, long b, long c) {
  register long a7 __asm__("a7") = nr;
  register long a0 __asm__("a0") = a;
  register long a1 __asm__("a1") = b;
  register long a2 __asm__("a2") = c;
  __asm__ volatile("ecall" : "+r"(a0) : "r"(a7), "r"(a1), "r"(a2) : "memory");
  return a0;
}
long syscalls(long fd, long *buf, long n) {
  long before = buf[0];
  long r = sys3(63, fd, (long)buf, n); // read: writes buf[0]
  long w = sys3(64, fd + 1, (long)buf, buf[0] & 255);
  return r + w * 3 + before + buf[0];
}

// Floating point (LP64D: fa0-fa7).
double fp_mix(double a, double b) {
  return a * b + a / (b + 3.0) - __builtin_sqrt(__builtin_fabs(a));
}
float fp_single(float a, float b) {
  return a * 1.5f - b / (a + 0.25f) + __builtin_fmaf(a, b, 2.0f);
}
int64_t fp_to_int(double a, float b) {
  return (int64_t)a + (int32_t)b * 3 + (uint32_t)(a * 0.5) + (a < b) +
         (a == b) * 7;
}
double fp_from_int(int64_t a, uint32_t b, int32_t c) {
  return (double)a * 0.25 + (double)b - (float)c;
}
double fp_minmax(double a, double b, float c) {
  return __builtin_fmin(a, b) + __builtin_fmax(a, (double)c) +
         __builtin_copysign(a, b);
}
double fp_load(const double *p, const float *q, int i) {
  return p[i & 7] * q[(i >> 3) & 7] + (double)q[1];
}
