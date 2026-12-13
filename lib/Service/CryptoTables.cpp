//===- CryptoTables.cpp - Recognize standard cryptographic lookup tables --===//
//
// Builds standard cryptographic S-boxes, T-tables, round constants, and CRC
// tables mathematically on first use and indexes them by their first 8 bytes
// for O(1) lookup at any address and fast binary scanning.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/CryptoTables.h"
#include "kraftwerk/Support/BinaryImage.h"
#include "llvm/ADT/APInt.h"

#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace kraftwerk::service {

namespace {

struct TableEntry {
  std::string name;
  std::vector<uint8_t> bytes;
};

static uint64_t readU64LE(const uint8_t *p) {
  uint64_t v = 0;
  std::memcpy(&v, p, 8);
  return v;
}

static void pushU32LE(std::vector<uint8_t> &out, uint32_t v) {
  out.push_back(uint8_t(v & 0xff));
  out.push_back(uint8_t((v >> 8) & 0xff));
  out.push_back(uint8_t((v >> 16) & 0xff));
  out.push_back(uint8_t((v >> 24) & 0xff));
}

static void pushU32BE(std::vector<uint8_t> &out, uint32_t v) {
  out.push_back(uint8_t((v >> 24) & 0xff));
  out.push_back(uint8_t((v >> 16) & 0xff));
  out.push_back(uint8_t((v >> 8) & 0xff));
  out.push_back(uint8_t(v & 0xff));
}

static void pushU64LE(std::vector<uint8_t> &out, uint64_t v) {
  for (int b = 0; b < 8; ++b)
    out.push_back(uint8_t((v >> (b * 8)) & 0xff));
}

static void pushU64BE(std::vector<uint8_t> &out, uint64_t v) {
  for (int b = 7; b >= 0; --b)
    out.push_back(uint8_t((v >> (b * 8)) & 0xff));
}

static uint8_t gfMul(uint8_t a, uint8_t b) {
  uint8_t p = 0;
  for (int i = 0; i < 8; ++i) {
    if (b & 1)
      p ^= a;
    bool hi = (a & 0x80) != 0;
    a <<= 1;
    if (hi)
      a ^= 0x1b;
    b >>= 1;
  }
  return p;
}

static uint8_t gfInv(uint8_t a) {
  if (a == 0)
    return 0;
  uint8_t r = 1, base = a;
  // a^254 in GF(2^8)
  for (int exp = 254; exp > 0; exp >>= 1) {
    if (exp & 1)
      r = gfMul(r, base);
    base = gfMul(base, base);
  }
  return r;
}

static uint8_t rotl8(uint8_t x, unsigned n) {
  return uint8_t((x << n) | (x >> (8 - n)));
}

static uint32_t rotr32(uint32_t x, unsigned n) {
  return n == 0 ? x : (x >> n) | (x << (32 - n));
}

struct TableDB {
  std::vector<TableEntry> entries;
  std::unordered_multimap<uint64_t, size_t> byPrefix;

  void add(std::string name, std::vector<uint8_t> bytes) {
    if (bytes.size() < 8)
      return;
    uint64_t key = readU64LE(bytes.data());
    size_t idx = entries.size();
    entries.push_back({std::move(name), std::move(bytes)});
    byPrefix.emplace(key, idx);
  }

  void addU32Table(const std::string &name, const std::vector<uint32_t> &words) {
    std::vector<uint8_t> le, be;
    le.reserve(words.size() * 4);
    be.reserve(words.size() * 4);
    for (uint32_t w : words) {
      pushU32LE(le, w);
      pushU32BE(be, w);
    }
    add(name, std::move(le));
    add(name, std::move(be));
  }

  void addU64Table(const std::string &name, const std::vector<uint64_t> &words) {
    std::vector<uint8_t> le, be;
    le.reserve(words.size() * 8);
    be.reserve(words.size() * 8);
    for (uint64_t w : words) {
      pushU64LE(le, w);
      pushU64BE(be, w);
    }
    add(name, std::move(le));
    add(name, std::move(be));
  }

  TableDB() {
    // 1. AES S-box and inverse S-box (256 bytes each).
    std::vector<uint8_t> sbox(256), invSbox(256);
    for (unsigned i = 0; i < 256; ++i) {
      uint8_t inv = gfInv(uint8_t(i));
      uint8_t s = uint8_t(inv ^ rotl8(inv, 1) ^ rotl8(inv, 2) ^ rotl8(inv, 3) ^ rotl8(inv, 4) ^ 0x63);
      sbox[i] = s;
      invSbox[s] = uint8_t(i);
    }
    add("aes_sbox", sbox);
    add("aes_inv_sbox", invSbox);

    // 2. AES encryption T-tables Te0..Te3 and decryption T-tables Td0..Td3
    //    (both standard big-endian word layout and byte-reversed little-endian).
    for (unsigned rot = 0; rot < 4; ++rot) {
      std::vector<uint32_t> te(256), td(256);
      for (unsigned i = 0; i < 256; ++i) {
        uint8_t s = sbox[i];
        uint32_t w = (uint32_t(gfMul(s, 2)) << 24) | (uint32_t(s) << 16) |
                     (uint32_t(s) << 8) | uint32_t(gfMul(s, 3));
        te[i] = rotr32(w, rot * 8);

        uint8_t is = invSbox[i];
        uint32_t dw = (uint32_t(gfMul(is, 0x0e)) << 24) | (uint32_t(gfMul(is, 0x09)) << 16) |
                      (uint32_t(gfMul(is, 0x0d)) << 8) | uint32_t(gfMul(is, 0x0b));
        td[i] = rotr32(dw, rot * 8);
      }
      addU32Table("aes_te" + std::to_string(rot), te);
      addU32Table("aes_td" + std::to_string(rot), td);
    }

    // 3. AES Rcon (10 x uint32_t, both LE and BE).
    {
      std::vector<uint32_t> rcon(10), rconHi(10);
      uint8_t rc = 1;
      for (unsigned i = 0; i < 10; ++i) {
        rcon[i] = rc;
        rconHi[i] = uint32_t(rc) << 24;
        rc = gfMul(rc, 2);
      }
      addU32Table("aes_rcon", rcon);
      addU32Table("aes_rcon", rconHi);
    }

    // 4. SHA-256 round constants (first 64 primes' cube-root fractional parts).
    {
      std::vector<uint32_t> k;
      k.reserve(64);
      for (unsigned n = 2; k.size() < 64; ++n) {
        bool prime = true;
        for (unsigned d = 2; d * d <= n; ++d)
          if (n % d == 0) {
            prime = false;
            break;
          }
        if (!prime)
          continue;
        double c = std::cbrt(double(n));
        double frac = c - std::floor(c);
        k.push_back(uint32_t(std::floor(frac * 4294967296.0)));
      }
      addU32Table("sha256_k", k);
    }

    // 4b. SHA-512 round constants (first 80 primes' cube-root fractional 64 bits,
    //     computed via exact 256-bit integer cube root of p << 192).
    {
      std::vector<uint64_t> k;
      k.reserve(80);
      for (unsigned n = 2; k.size() < 80; ++n) {
        bool prime = true;
        for (unsigned d = 2; d * d <= n; ++d)
          if (n % d == 0) {
            prime = false;
            break;
          }
        if (!prime)
          continue;
        llvm::APInt target(256, n);
        target <<= 192;
        llvm::APInt lo(256, 0), hi(256, 1);
        hi <<= 70;
        while (lo + 1 != hi) {
          llvm::APInt mid = (lo + hi).lshr(1);
          llvm::APInt cube = mid * mid * mid;
          if (cube.ule(target))
            lo = mid;
          else
            hi = mid;
        }
        k.push_back(lo.trunc(64).getZExtValue());
      }
      addU64Table("sha512_k", k);
    }

    // 4c. SHA-256 IV (first 8 primes' square-root fractional 32 bits) and
    //     SHA-512 IV (first 8 primes' square-root fractional 64 bits).
    {
      std::vector<uint32_t> iv256;
      std::vector<uint64_t> iv512;
      iv256.reserve(8);
      iv512.reserve(8);
      for (unsigned n = 2; iv256.size() < 8; ++n) {
        bool prime = true;
        for (unsigned d = 2; d * d <= n; ++d)
          if (n % d == 0) {
            prime = false;
            break;
          }
        if (!prime)
          continue;
        double s = std::sqrt(double(n));
        iv256.push_back(uint32_t(std::floor((s - std::floor(s)) * 4294967296.0)));
        llvm::APInt target(256, n);
        target <<= 128;
        llvm::APInt lo(256, 0), hi(256, 1);
        hi <<= 68;
        while (lo + 1 != hi) {
          llvm::APInt mid = (lo + hi).lshr(1);
          if ((mid * mid).ule(target))
            lo = mid;
          else
            hi = mid;
        }
        iv512.push_back(lo.trunc(64).getZExtValue());
      }
      addU32Table("sha256_iv", iv256);
      addU64Table("sha512_iv", iv512);
    }

    // 4d. MD5 / SHA-1 standard initial vectors.
    {
      addU32Table("md5_iv", {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u});
      addU32Table("sha1_iv", {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u, 0xc3d2e1f0u});
    }

    // 4e. Blowfish P-array (18 x uint32_t: hex fractional digits of pi,
    //     computed via the BBP spigot formula).
    {
      auto modPow = [](uint64_t base, uint64_t exp, uint64_t mod) -> uint64_t {
        uint64_t res = 1;
        base %= mod;
        while (exp > 0) {
          if (exp & 1)
            res = (res * base) % mod;
          base = (base * base) % mod;
          exp >>= 1;
        }
        return res;
      };
      auto bbpSum = [&](int d, int j) -> double {
        double s = 0.0;
        for (int k = 0; k <= d; ++k) {
          int r = 8 * k + j;
          s += double(modPow(16, uint64_t(d - k), uint64_t(r))) / double(r);
          s -= std::floor(s);
        }
        double p = 1.0 / 16.0;
        for (int k = d + 1; k < d + 16; ++k, p /= 16.0) {
          double t = p / double(8 * k + j);
          if (t < 1e-17)
            break;
          s += t;
        }
        return s - std::floor(s);
      };
      auto piHexDigit = [&](int d) -> uint8_t {
        double x = 4.0 * bbpSum(d, 1) - 2.0 * bbpSum(d, 4) - bbpSum(d, 5) - bbpSum(d, 6);
        x -= std::floor(x);
        return uint8_t(int(x * 16.0) & 0xf);
      };
      std::vector<uint32_t> pArr;
      pArr.reserve(18);
      for (int i = 0; i < 18; ++i) {
        uint32_t w = 0;
        for (int h = 0; h < 8; ++h)
          w = (w << 4) | piHexDigit(i * 8 + h);
        pArr.push_back(w);
      }
      addU32Table("blowfish_p", pArr);
    }

    // 4f. ChaCha20 / Salsa20 sigma and tau constants.
    {
      const char *sigma = "expand 32-byte k";
      const char *tau = "expand 16-byte k";
      add("chacha20_sigma", std::vector<uint8_t>(sigma, sigma + 16));
      add("chacha20_tau", std::vector<uint8_t>(tau, tau + 16));
    }

    // 5. MD5 sine table (64 x uint32_t).
    {
      std::vector<uint32_t> k;
      k.reserve(64);
      for (unsigned i = 1; i <= 64; ++i)
        k.push_back(uint32_t(std::floor(std::fabs(std::sin(double(i))) * 4294967296.0)));
      addU32Table("md5_k", k);
    }

    // 6. CRC32 (IEEE 0xEDB88320) and CRC32C (Castagnoli 0x82F63B78) tables.
    auto makeCrc = [](uint32_t poly) {
      std::vector<uint32_t> tbl(256);
      for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b)
          c = (c & 1) ? (poly ^ (c >> 1)) : (c >> 1);
        tbl[i] = c;
      }
      return tbl;
    };
    addU32Table("crc32_table", makeCrc(0xedb88320u));
    addU32Table("crc32c_table", makeCrc(0x82f63b78u));
  }
};

static const TableDB &db() {
  static const TableDB instance;
  return instance;
}

} // namespace

std::string detectCryptoTableAt(const BinaryImage &image, uint64_t addr) {
  if (addr < 0x100 || image.isExecutable(addr))
    return "";
  llvm::ArrayRef<uint8_t> bytes = image.bytesAt(addr);
  if (bytes.size() < 8)
    return "";
  uint64_t prefix = readU64LE(bytes.data());
  const TableDB &tdb = db();
  auto range = tdb.byPrefix.equal_range(prefix);
  for (auto it = range.first; it != range.second; ++it) {
    const TableEntry &e = tdb.entries[it->second];
    if (bytes.size() >= e.bytes.size() &&
        std::memcmp(bytes.data(), e.bytes.data(), e.bytes.size()) == 0)
      return e.name;
  }
  return "";
}

std::map<uint64_t, std::string> scanCryptoTables(const BinaryImage &image) {
  std::map<uint64_t, std::string> out;
  std::map<std::string, unsigned> counts;
  const TableDB &tdb = db();
  for (const auto &seg : image.segments()) {
    if (seg.executable || seg.name == ".reloc" || seg.name == ".pdata" || seg.bytes.size() < 16)
      continue;
    const uint8_t *p = seg.bytes.data();
    const size_t n = seg.bytes.size();
    for (size_t i = 0; i + 8 <= n;) {
      uint64_t prefix = readU64LE(p + i);
      auto range = tdb.byPrefix.equal_range(prefix);
      size_t matchedLen = 0;
      std::string matchedName;
      for (auto it = range.first; it != range.second; ++it) {
        const TableEntry &e = tdb.entries[it->second];
        if (i + e.bytes.size() <= n && e.bytes.size() > matchedLen &&
            std::memcmp(p + i, e.bytes.data(), e.bytes.size()) == 0) {
          matchedLen = e.bytes.size();
          matchedName = e.name;
        }
      }
      if (matchedLen) {
        unsigned c = ++counts[matchedName];
        out[seg.addr + i] = c == 1 ? matchedName : matchedName + "_" + std::to_string(c);
        i += matchedLen;
      } else {
        i += 4; // tables are at least 4-byte aligned (or check 1-byte? 4-byte is fast and standard)
      }
    }
  }
  return out;
}

std::vector<CryptoLibraryHit> detectCryptoLibraries(const BinaryImage &image) {
  const bool is64 = image.arch() == BinaryImage::Arch::X86_64 ||
                    image.arch() == BinaryImage::Arch::AArch64;
  const char *wordTy = is64 ? "uint64_t" : "uint32_t";
  const char *sizeTy = is64 ? "uint64_t" : "uint32_t";

  struct Rule {
    const char *library;
    std::vector<const char *> anchors;
    std::vector<std::string> structs;
    std::string cDecls;
  };

  auto mkOpenSSL = [&]() -> std::string {
    std::string w = wordTy;
    return "typedef struct bignum_st {\n"
           "  " + w + " *d;\n"
           "  int top;\n"
           "  int dmax;\n"
           "  int neg;\n"
           "  int flags;\n"
           "} BIGNUM;\n"
           "typedef struct aes_key_st {\n"
           "  uint32_t rd_key[60];\n"
           "  int rounds;\n"
           "} AES_KEY;\n"
           "typedef struct SHA256state_st {\n"
           "  uint32_t h[8];\n"
           "  uint32_t Nl;\n"
           "  uint32_t Nh;\n"
           "  uint32_t data[16];\n"
           "  uint32_t num;\n"
           "  uint32_t md_len;\n"
           "} SHA256_CTX;\n"
           "typedef struct MD5state_st {\n"
           "  uint32_t A;\n"
           "  uint32_t B;\n"
           "  uint32_t C;\n"
           "  uint32_t D;\n"
           "  uint32_t Nl;\n"
           "  uint32_t Nh;\n"
           "  uint32_t data[16];\n"
           "  uint32_t num;\n"
           "} MD5_CTX;\n";
  };

  auto mkMbedTLS = [&]() -> std::string {
    std::string w = wordTy, sz = sizeTy;
    return "typedef struct mbedtls_mpi {\n"
           "  int s;\n"
           "  " + sz + " n;\n"
           "  " + w + " *p;\n"
           "} mbedtls_mpi;\n"
           "typedef struct mbedtls_aes_context {\n"
           "  int nr;\n"
           "  uint32_t *rk;\n"
           "  uint32_t buf[68];\n"
           "} mbedtls_aes_context;\n"
           "typedef struct mbedtls_sha256_context {\n"
           "  uint32_t total[2];\n"
           "  uint32_t state[8];\n"
           "  uint8_t buffer[64];\n"
           "  int is224;\n"
           "} mbedtls_sha256_context;\n";
  };

  auto mkLibTom = [&]() -> std::string {
    std::string w = wordTy;
    return "typedef struct mp_int {\n"
           "  int used;\n"
           "  int alloc;\n"
           "  int sign;\n"
           "  " + w + " *dp;\n"
           "} mp_int;\n";
  };

  auto mkWolfSSL = [&]() -> std::string {
    std::string w = wordTy;
    return "typedef struct wolfssl_mp_int {\n"
           "  int used;\n"
           "  int alloc;\n"
           "  int sign;\n"
           "  " + w + " *dp;\n"
           "} wolfssl_mp_int;\n"
           "typedef struct wc_Sha256 {\n"
           "  uint32_t buffLen;\n"
           "  uint32_t loLen;\n"
           "  uint32_t hiLen;\n"
           "  uint32_t digest[8];\n"
           "  uint32_t buffer[16];\n"
           "} wc_Sha256;\n";
  };

  auto mkCryptoPP = [&]() -> std::string {
    std::string w = wordTy, sz = sizeTy;
    return "typedef struct CryptoPP_Integer {\n"
           "  " + sz + " size;\n"
           "  " + w + " *reg;\n"
           "  int sign;\n"
           "} CryptoPP_Integer;\n";
  };

  const std::vector<Rule> rules = {
      {"OpenSSL",
       {"crypto/bn/bn_", "crypto/aes/", "crypto/evp/", "crypto/rsa/", "BN_mod_exp",
        "BN_bin2bn", "BN_CTX_new", "EVP_EncryptInit", "EVP_DecryptFinal_ex",
        "AES_set_encrypt_key", "OPENSSL_init_crypto"},
       {"BIGNUM", "AES_KEY", "SHA256_CTX", "MD5_CTX"},
       mkOpenSSL()},
      {"mbedTLS",
       {"mbedtls_mpi_", "mbedtls_aes_", "mbedtls_sha256_", "mbedtls_rsa_", "MBEDTLS_ERR_"},
       {"mbedtls_mpi", "mbedtls_aes_context", "mbedtls_sha256_context"},
       mkMbedTLS()},
      {"LibTomMath",
       {"mp_exptmod", "mp_init_multi", "LibTomMath", "LibTomCrypt", "rijndael_setup"},
       {"mp_int"},
       mkLibTom()},
      {"wolfSSL",
       {"wc_AesSetKey", "wc_InitSha256", "wolfSSL_", "fp_exptmod"},
       {"wolfssl_mp_int", "wc_Sha256"},
       mkWolfSSL()},
      {"Crypto++",
       {"CryptoPP::Integer", "CryptoPP::Rijndael", "CryptoPP::AES"},
       {"CryptoPP_Integer"},
       mkCryptoPP()},
  };

  std::vector<CryptoLibraryHit> hits;
  for (const Rule &rule : rules) {
    std::vector<std::string> found;
    auto record = [&](llvm::StringRef ev) {
      if (found.size() >= 6)
        return;
      for (const std::string &e : found)
        if (e == ev)
          return;
      found.push_back(ev.str());
    };
    // 1. Check imports and symbols first (fast).
    for (auto &[slot, name] : image.importSlots()) {
      for (const char *anc : rule.anchors)
        if (llvm::StringRef(name).contains(anc)) {
          record("import:" + name);
          break;
        }
      if (found.size() >= 6)
        break;
    }
    for (uint64_t addr : image.functions()) {
      auto sym = image.symbolAt(addr);
      if (!sym || sym->empty())
        continue;
      for (const char *anc : rule.anchors)
        if (llvm::StringRef(*sym).contains(anc)) {
          record("sym:" + *sym);
          break;
        }
      if (found.size() >= 6)
        break;
    }
    // 2. Scan non-executable segments for anchor strings (handles stripped static builds).
    if (found.size() < 6) {
      for (const auto &seg : image.segments()) {
        if (seg.executable || seg.name == ".reloc" || seg.name == ".pdata" || seg.bytes.empty())
          continue;
        llvm::StringRef hay(reinterpret_cast<const char *>(seg.bytes.data()), seg.bytes.size());
        for (const char *anc : rule.anchors) {
          if (hay.contains(anc))
            record(std::string("str:") + anc);
          if (found.size() >= 6)
            break;
        }
        if (found.size() >= 6)
          break;
      }
    }
    if (!found.empty())
      hits.push_back({rule.library, std::move(found), rule.structs, rule.cDecls});
  }
  return hits;
}

} // namespace kraftwerk::service
