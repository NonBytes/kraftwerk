// Runs the lifted RV64 functions of rvv.c (LLVM IR from kraftwerk-lift
// --emit=llvm --state-wrapper: `<name>.state(state *)`, the layout of
// kraftwerk::rv::StateLayout) on host memory and compares them with the
// same C compiled for the host. Prints "ok N" or the first difference.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define vadd_i32 ref_vadd_i32
#define sum_i32 ref_sum_i32
#define count_eq ref_count_eq
#define max_i16 ref_max_i16
#define widen_sum ref_widen_sum
#define saxpy_i32 ref_saxpy_i32
#define clamp_u8 ref_clamp_u8
#define split_i16 ref_split_i16
#define reverse_i32 ref_reverse_i32
#define every3_i32 ref_every3_i32
#define narrow_u16 ref_narrow_u16
#define select_i64 ref_select_i64
#define saxpy_f32 ref_saxpy_f32
#define dot_f64 ref_dot_f64
#define i2f_f32 ref_i2f_f32
#define f2i_i32 ref_f2i_i32
#define widen_f64 ref_widen_f64
#define narrow_f32 ref_narrow_f32
#define max_f32 ref_max_f32
#define abs_sqrt_f64 ref_abs_sqrt_f64
#include "rvv.c"

typedef struct {
  uint64_t x[31]; // x1-x31
  uint64_t f[32];
  uint64_t frm;
  uint8_t v[32][16];
  uint64_t vl, vtype;
} State;

#define LIFTED(name) extern void name##_state(State *) __asm__(#name ".state");
LIFTED(vadd_i32) LIFTED(sum_i32) LIFTED(count_eq) LIFTED(max_i16)
LIFTED(widen_sum) LIFTED(saxpy_i32) LIFTED(clamp_u8) LIFTED(split_i16)
LIFTED(reverse_i32) LIFTED(every3_i32) LIFTED(narrow_u16) LIFTED(select_i64)
LIFTED(saxpy_f32) LIFTED(dot_f64) LIFTED(i2f_f32) LIFTED(f2i_i32)
LIFTED(widen_f64) LIFTED(narrow_f32) LIFTED(max_f32) LIFTED(abs_sqrt_f64)

static uint64_t rng = 88172645463325252ull;
static uint64_t next(void) {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return rng;
}

static uint8_t stack[1 << 16];
static State st;
static void reset(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3,
                  uint64_t a4) {
  memset(&st, 0, sizeof st);
  for (unsigned i = 0; i < 32; ++i)
    for (unsigned b = 0; b < 16; ++b)
      st.v[i][b] = (uint8_t)next(); // garbage the code must not depend on
  st.vtype = 1ull << 63;            // vill until a vsetvli
  st.x[1] = (uint64_t)(stack + sizeof stack - 64); // sp
  st.x[9] = a0;
  st.x[10] = a1;
  st.x[11] = a2;
  st.x[12] = a3;
  st.x[13] = a4;
}

#define N 300
static uint8_t in1[8 * 3 * N], in2[8 * N], out1[8 * N], out2[8 * N],
    ref1[8 * N], ref2[8 * N];
static int failures, checks;

static void fill(void) {
  for (unsigned i = 0; i < sizeof in1; ++i)
    in1[i] = (uint8_t)next();
  for (unsigned i = 0; i < sizeof in2; ++i)
    in2[i] = (uint8_t)next();
  // Some equal bytes for count_eq, small values for clamp.
  for (unsigned i = 0; i < N; i += 3)
    in1[i] = 7;
  memset(out1, 0x55, sizeof out1);
  memset(out2, 0x55, sizeof out2);
  memset(ref1, 0x55, sizeof ref1);
  memset(ref2, 0x55, sizeof ref2);
}

// Finite FP inputs (no NaNs: the host propagates NaN payloads, RISC-V
// gives the canonical NaN): in1 as floats (within int32 range, most of
// them inexact), in2 as doubles.
static void fillFP(void) {
  for (unsigned i = 0; i < sizeof in1 / 4; ++i) {
    float f = (float)((int32_t)(next() % 4000001) - 2000000) / 7.0f;
    if (i % 5 == 0)
      f *= 1000.0f;
    memcpy(in1 + 4 * i, &f, 4);
  }
  for (unsigned i = 0; i < sizeof in2 / 8; ++i) {
    double d = (double)((int64_t)(next() % 2000001) - 1000000) / 31.0;
    memcpy(in2 + 8 * i, &d, 8);
  }
}
static float asF(uint64_t bits) {
  float f;
  uint32_t b = (uint32_t)bits;
  memcpy(&f, &b, 4);
  return f;
}
static double asD(uint64_t bits) {
  double d;
  memcpy(&d, &bits, 8);
  return d;
}

static void check(const char *what, long n, int ok) {
  ++checks;
  if (!ok && failures++ < 10)
    printf("FAIL %s n=%ld\n", what, n);
}
#define A0 ((uint64_t)st.x[9])
#define MEMEQ() (!memcmp(out1, ref1, sizeof out1) && !memcmp(out2, ref2, sizeof out2))

int main(void) {
  static const long sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31,
                               32, 33, 63, 64, 65, 100, 127, 128, 129, N};
  for (unsigned k = 0; k < sizeof sizes / sizeof *sizes; ++k) {
    long n = sizes[k];
    fill();
    memcpy(out1, in2, sizeof out1);
    memcpy(ref1, in2, sizeof ref1);
    reset((uint64_t)out1, (uint64_t)in1, (uint64_t)in2, n, 0);
    vadd_i32_state(&st);
    ref_vadd_i32((int32_t *)ref1, (int32_t *)in1, (int32_t *)in2, n);
    check("vadd_i32", n, MEMEQ());

    reset((uint64_t)in1, n, 0, 0, 0);
    sum_i32_state(&st);
    check("sum_i32", n, (int32_t)A0 == ref_sum_i32((int32_t *)in1, n));

    reset((uint64_t)in1, 7, n, 0, 0);
    count_eq_state(&st);
    check("count_eq", n, (long)A0 == ref_count_eq(in1, 7, n));

    reset((uint64_t)in1, n, 0, 0, 0);
    max_i16_state(&st);
    check("max_i16", n, (int16_t)A0 == ref_max_i16((int16_t *)in1, n));

    reset((uint64_t)in1, n, 0, 0, 0);
    widen_sum_state(&st);
    check("widen_sum", n, (int32_t)A0 == ref_widen_sum((int16_t *)in1, n));

    fill();
    memcpy(out1, in2, sizeof out1);
    memcpy(ref1, in2, sizeof ref1);
    reset((uint64_t)out1, (uint64_t)in1, (uint64_t)(int64_t)-123457, n, 0);
    saxpy_i32_state(&st);
    ref_saxpy_i32((int32_t *)ref1, (int32_t *)in1, -123457, n);
    check("saxpy_i32", n, MEMEQ());

    reset((uint64_t)out1, (uint64_t)in1, n, 40, 200);
    clamp_u8_state(&st);
    ref_clamp_u8(ref1, in1, n, 40, 200);
    check("clamp_u8", n, MEMEQ());

    reset((uint64_t)in1, (uint64_t)out1, (uint64_t)out2, n, 0);
    split_i16_state(&st);
    ref_split_i16((int16_t *)in1, (int16_t *)ref1, (int16_t *)ref2, n);
    check("split_i16", n, MEMEQ());

    reset((uint64_t)out1, (uint64_t)in1, n, 0, 0);
    reverse_i32_state(&st);
    ref_reverse_i32((int32_t *)ref1, (int32_t *)in1, n);
    check("reverse_i32", n, MEMEQ());

    reset((uint64_t)out1, (uint64_t)in1, n, 0, 0);
    every3_i32_state(&st);
    ref_every3_i32((int32_t *)ref1, (int32_t *)in1, n);
    check("every3_i32", n, MEMEQ());

    reset((uint64_t)out1, (uint64_t)in1, n, 0, 0);
    narrow_u16_state(&st);
    ref_narrow_u16(ref1, (uint16_t *)in1, n);
    check("narrow_u16", n, MEMEQ());

    reset((uint64_t)out1, (uint64_t)in1, (uint64_t)in2, n, 0);
    select_i64_state(&st);
    ref_select_i64((int64_t *)ref1, (int64_t *)in1, (int64_t *)in2, n);
    check("select_i64", n, MEMEQ());

    // Floating point.
    fill();
    fillFP();
    memcpy(out1, in1 + sizeof out1, sizeof out1); // floats
    memcpy(ref1, in1 + sizeof out1, sizeof ref1);
    {
      float a = -1.25f;
      uint32_t ab;
      memcpy(&ab, &a, 4);
      reset((uint64_t)out1, (uint64_t)in1, n, 0, 0);
      st.f[10] = 0xffffffff00000000ull | ab; // fa0, NaN-boxed
      saxpy_f32_state(&st);
      ref_saxpy_f32((float *)ref1, (float *)in1, a, n);
      check("saxpy_f32", n, MEMEQ());
    }

    reset((uint64_t)in2, (uint64_t)in2, n, 0, 0);
    dot_f64_state(&st);
    {
      double r = ref_dot_f64((double *)in2, (double *)in2, n);
      check("dot_f64", n, !memcmp(&st.f[10], &r, 8));
    }

    reset((uint64_t)out1, (uint64_t)in1, n, 0, 0);
    i2f_f32_state(&st);
    ref_i2f_f32((float *)ref1, (int32_t *)in1, n);
    check("i2f_f32", n, MEMEQ());

    reset((uint64_t)out1, (uint64_t)in1, n, 0, 0);
    f2i_i32_state(&st);
    ref_f2i_i32((int32_t *)ref1, (float *)in1, n);
    check("f2i_i32", n, MEMEQ());

    reset((uint64_t)out1, (uint64_t)in1, n, 0, 0);
    widen_f64_state(&st);
    ref_widen_f64((double *)ref1, (float *)in1, n);
    check("widen_f64", n, MEMEQ());

    reset((uint64_t)out1, (uint64_t)in2, n, 0, 0);
    narrow_f32_state(&st);
    ref_narrow_f32((float *)ref1, (double *)in2, n);
    check("narrow_f32", n, MEMEQ());

    reset((uint64_t)in1, n, 0, 0, 0);
    max_f32_state(&st);
    check("max_f32", n,
          (st.f[10] >> 32) == 0xffffffffu &&
              asF(st.f[10]) == ref_max_f32((float *)in1, n));

    reset((uint64_t)out1, (uint64_t)in2, n, 0, 0);
    abs_sqrt_f64_state(&st);
    ref_abs_sqrt_f64((double *)ref1, (double *)in2, n);
    check("abs_sqrt_f64", n, MEMEQ());
    (void)asD;
  }
  if (failures)
    printf("%d of %d checks failed\n", failures, checks);
  else
    printf("ok %d\n", checks);
  return failures != 0;
}
