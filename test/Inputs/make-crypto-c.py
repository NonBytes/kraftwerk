#!/usr/bin/env python3
"""Generates a C source containing standard AES, SHA-256, and CRC32 tables
(with internal linkage so symbols are stripped) for crypto-table detection tests."""
import math, sys

def gf_mul(a, b):
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xff
        if hi:
            a ^= 0x1b
        b >>= 1
    return p

def gf_inv(a):
    if a == 0:
        return 0
    r, base, exp = 1, a, 254
    while exp > 0:
        if exp & 1:
            r = gf_mul(r, base)
        base = gf_mul(base, base)
        exp >>= 1
    return r

def rotl8(x, n):
    return ((x << n) | (x >> (8 - n))) & 0xff

def rotr32(x, n):
    return x if n == 0 else ((x >> n) | (x << (32 - n))) & 0xffffffff

sbox = []
for i in range(256):
    inv = gf_inv(i)
    sbox.append(inv ^ rotl8(inv, 1) ^ rotl8(inv, 2) ^ rotl8(inv, 3) ^ rotl8(inv, 4) ^ 0x63)

te0 = [((gf_mul(s, 2) << 24) | (s << 16) | (s << 8) | gf_mul(s, 3)) for s in sbox]
te1 = [rotr32(w, 8) for w in te0]

primes = []
n = 2
while len(primes) < 80:
    if all(n % d != 0 for d in range(2, int(n ** 0.5) + 1)):
        primes.append(n)
    n += 1
sha256_k = [int(math.floor((p ** (1.0 / 3.0) - math.floor(p ** (1.0 / 3.0))) * 4294967296.0)) for p in primes[:64]]

def cbrt_frac64(p):
    target = p << 192
    lo, hi = 0, 1 << 70
    while lo + 1 != hi:
        mid = (lo + hi) >> 1
        if mid * mid * mid <= target:
            lo = mid
        else:
            hi = mid
    return lo & ((1 << 64) - 1)

sha512_k = [cbrt_frac64(p) for p in primes[:80]]
sha256_iv = [int(math.floor((math.sqrt(p) - math.floor(math.sqrt(p))) * 4294967296.0)) for p in primes[:8]]

crc32 = []
for i in range(256):
    c = i
    for _ in range(8):
        c = (0xedb88320 ^ (c >> 1)) if (c & 1) else (c >> 1)
    crc32.append(c)

def fmt_u8(name, arr):
    return f"static const uint8_t {name}[{len(arr)}] = {{\n  " + ", ".join(f"0x{x:02x}" for x in arr) + "\n};\n"

def fmt_u32(name, arr):
    return f"static const uint32_t {name}[{len(arr)}] = {{\n  " + ", ".join(f"0x{x:08x}u" for x in arr) + "\n};\n"

def fmt_u64(name, arr):
    return f"static const uint64_t {name}[{len(arr)}] = {{\n  " + ", ".join(f"0x{x:016x}ull" for x in arr) + "\n};\n"

out = """#include <stdint.h>
""" + fmt_u8("t_sbox", sbox) + fmt_u32("t_te0", te0) + fmt_u32("t_te1", te1) + fmt_u32("t_sha", sha256_k) + fmt_u64("t_sha512", sha512_k) + fmt_u32("t_sha_iv", sha256_iv) + fmt_u32("t_crc", crc32) + """
static const char t_chacha[16] = "expand 32-byte k";
uint8_t use_sbox(uint32_t x) { return t_sbox[x & 0xff]; }
uint32_t use_aes_round(uint32_t w0, uint32_t w1) { return t_te0[w0 & 0xff] ^ t_te1[(w1 >> 8) & 0xff]; }
uint8_t use_aes_last(uint32_t w0) { return ((const uint8_t *)t_te0)[((w0 << 2) & 0x3fc) + 1]; }
uint32_t use_sha256(uint32_t i) { return t_sha[i & 0x3f] ^ t_sha_iv[i & 7]; }
uint64_t use_sha512(uint32_t i) { return t_sha512[i & 0x3f]; }
uint32_t use_crc32(uint32_t i) { return t_crc[i & 0xff] ^ (uint8_t)t_chacha[i & 15]; }

static const char openssl_anchor[] = "crypto/bn/bn_lib.c";
static const char mbedtls_anchor[] = "mbedtls_mpi_exp_mod";
const char *get_anchors(int which) { return which ? openssl_anchor : mbedtls_anchor; }
"""

with open(sys.argv[1], "w") as f:
    f.write(out)
