// Loops clang vectorizes for RVV 1.0 (rv64gcv, scalable vectors: the code
// reads vlenb and sets vtype with vsetvli). rvv-driver.c runs the lifted
// functions against these functions compiled for the host.
#include <stdint.h>

void vadd_i32(int32_t *a, const int32_t *b, const int32_t *c, long n) {
  for (long i = 0; i < n; i++)
    a[i] = b[i] + c[i];
}

int32_t sum_i32(const int32_t *a, long n) {
  int32_t s = 0;
  for (long i = 0; i < n; i++)
    s += a[i];
  return s;
}

long count_eq(const uint8_t *p, uint8_t ch, long n) {
  long c = 0;
  for (long i = 0; i < n; i++)
    c += p[i] == ch;
  return c;
}

int16_t max_i16(const int16_t *a, long n) {
  int16_t m = -32768;
  for (long i = 0; i < n; i++)
    m = a[i] > m ? a[i] : m;
  return m;
}

int32_t widen_sum(const int16_t *a, long n) {
  int32_t s = 0;
  for (long i = 0; i < n; i++)
    s += a[i];
  return s;
}

void saxpy_i32(int32_t *y, const int32_t *x, int32_t k, long n) {
  for (long i = 0; i < n; i++)
    y[i] += k * x[i];
}

void clamp_u8(uint8_t *d, const uint8_t *s, long n, uint8_t lo, uint8_t hi) {
  for (long i = 0; i < n; i++) {
    uint8_t v = s[i];
    d[i] = v < lo ? lo : v > hi ? hi : v;
  }
}

// Segment loads (vlseg2e16).
void split_i16(const int16_t *ab, int16_t *a, int16_t *b, long n) {
  for (long i = 0; i < n; i++) {
    a[i] = ab[2 * i];
    b[i] = ab[2 * i + 1];
  }
}

void reverse_i32(int32_t *d, const int32_t *s, long n) {
  for (long i = 0; i < n; i++)
    d[i] = s[n - 1 - i];
}

// Strided loads (vlse32).
void every3_i32(int32_t *d, const int32_t *s, long n) {
  for (long i = 0; i < n; i++)
    d[i] = s[3 * i];
}

// Narrowing shifts (vnsrl).
void narrow_u16(uint8_t *d, const uint16_t *s, long n) {
  for (long i = 0; i < n; i++)
    d[i] = (uint8_t)(s[i] >> 4);
}

void select_i64(int64_t *d, const int64_t *a, const int64_t *b, long n) {
  for (long i = 0; i < n; i++)
    d[i] = a[i] < b[i] ? a[i] * 3 : b[i] - a[i];
}
