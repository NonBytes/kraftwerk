//===- CryptoTables.h - Recognize standard cryptographic lookup tables ----===//
//
// Detects well-known cryptographic S-boxes, T-tables, round-constant arrays,
// and CRC tables by exact byte match so pseudo C and disassembly can display
// descriptive names (e.g. aes_te0, aes_sbox, sha256_k, crc32_table) instead
// of raw g_<addr> offsets.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_CRYPTOTABLES_H
#define KRAFTWERK_SERVICE_CRYPTOTABLES_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace kraftwerk {
class BinaryImage;
}

namespace kraftwerk::service {

/// If `addr` in `image` starts a recognized cryptographic lookup table
/// (exact full-table match), returns its identifier (e.g. "aes_te0",
/// "aes_sbox", "sha256_k", "md5_k", "crc32_table"); otherwise empty string.
std::string detectCryptoTableAt(const BinaryImage &image, uint64_t addr);

/// Scans non-executable segments of `image` for recognized cryptographic
/// tables and returns `address -> name` (disambiguated with `_2`, ... if
/// multiple copies of the same table exist).
std::map<uint64_t, std::string> scanCryptoTables(const BinaryImage &image);

/// A detected cryptographic library and its ready-to-load C struct definitions
/// (e.g. OpenSSL `BIGNUM` / `AES_KEY` / `SHA256_CTX`, mbedTLS `mbedtls_mpi`,
/// LibTomMath `mp_int`).
struct CryptoLibraryHit {
  std::string library;
  std::vector<std::string> evidence;
  std::vector<std::string> structs;
  std::string cDecls;
};

/// Detects cryptographic libraries present in `image` by checking imports,
/// exported/defined symbols, and embedded anchor strings.
std::vector<CryptoLibraryHit> detectCryptoLibraries(const BinaryImage &image);

} // namespace kraftwerk::service

#endif
