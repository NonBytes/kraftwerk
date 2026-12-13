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
    if (seg.executable || seg.name == ".reloc" || seg.name == ".pdata" || seg.bytes.size() < 40)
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

} // namespace kraftwerk::service
