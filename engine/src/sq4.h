#pragma once

// 4-bit scalar codes (HnswParams::code_bits = 4): the packed layout shared by the encoder, the scorer
// and every kernel.
//
// Codes are padded to a multiple of 32 dimensions (padding codes are 0, and their weights are 0).
// Whole blocks of 64 dimensions take 32 bytes: byte b holds dimension b in its low nibble and dimension
// 32 + b in its high one, so a 32-byte load gives the block's first 32 codes with a mask and its last 32
// with a shift and a mask, each already in the order of the weights: no shuffles. A final block of 32
// dimensions takes 16 bytes the same way (dimension b low, 16 + b high).

#include <cstddef>
#include <cstdint>

namespace epzero::sq4 {

inline constexpr std::size_t padded(std::size_t dim) noexcept { return (dim + 31) / 32 * 32; }
inline constexpr std::size_t bytes(std::size_t dim) noexcept { return padded(dim) / 2; }

// Where dimension `i` (of `dim` codes) lives: its byte, and 0 for the low nibble or 4 for the high one.
struct Slot {
  std::size_t byte;
  unsigned shift;
};
inline constexpr Slot slot(std::size_t i, std::size_t dim) noexcept {
  const std::size_t whole = padded(dim) / 64 * 64;
  if (i < whole) {
    const std::size_t j = i % 64;
    return {i / 64 * 32 + (j & 31), j < 32 ? 0u : 4u};
  }
  const std::size_t j = i - whole;
  return {whole / 2 + (j & 15), j < 16 ? 0u : 4u};
}

inline std::uint8_t get(const std::uint8_t* codes, std::size_t i, std::size_t dim) noexcept {
  const Slot s = slot(i, dim);
  return static_cast<std::uint8_t>((codes[s.byte] >> s.shift) & 0x0F);
}

// Writes `dim` codes (each 0..15) into bytes(dim) bytes, padding with zeros.
// Contiguous 64-element block loops avoid per-element division/modulo and auto-vectorize.
inline void pack(const std::uint8_t* values, std::size_t dim, std::uint8_t* out) noexcept {
  const std::size_t full64 = dim / 64 * 64;
  for (std::size_t blk = 0; blk < full64; blk += 64) {
    const std::uint8_t* lo = values + blk;
    const std::uint8_t* hi = values + blk + 32;
    std::uint8_t* dst = out + (blk >> 1);
    for (std::size_t j = 0; j < 32; ++j) {
      dst[j] = static_cast<std::uint8_t>((lo[j] & 0x0Fu) | ((hi[j] & 0x0Fu) << 4));
    }
  }
  if (full64 == dim) return;
  const std::size_t rem_bytes = bytes(dim) - (full64 >> 1);
  for (std::size_t b = 0; b < rem_bytes; ++b) out[(full64 >> 1) + b] = 0;
  for (std::size_t i = full64; i < dim; ++i) {
    const Slot s = slot(i, dim);
    out[s.byte] = static_cast<std::uint8_t>(out[s.byte] | ((values[i] & 0x0Fu) << s.shift));
  }
}

// Fast block decode for per-dimension affine 4-bit codes: out[i] = mins[i] + code[i] * scales[i].
inline void decode_affine(const std::uint8_t* codes, std::size_t dim, const float* mins, const float* scales,
                          float* out) noexcept {
  const std::size_t full64 = dim / 64 * 64;
  for (std::size_t blk = 0; blk < full64; blk += 64) {
    const std::uint8_t* src = codes + (blk >> 1);
    const float* m_lo = mins + blk;
    const float* m_hi = mins + blk + 32;
    const float* s_lo = scales + blk;
    const float* s_hi = scales + blk + 32;
    float* dst_lo = out + blk;
    float* dst_hi = out + blk + 32;
    for (std::size_t j = 0; j < 32; ++j) {
      const std::uint8_t packed = src[j];
      dst_lo[j] = m_lo[j] + static_cast<float>(packed & 0x0Fu) * s_lo[j];
      dst_hi[j] = m_hi[j] + static_cast<float>(packed >> 4) * s_hi[j];
    }
  }
  for (std::size_t i = full64; i < dim; ++i) {
    out[i] = mins[i] + static_cast<float>(get(codes, i, dim)) * scales[i];
  }
}

}  // namespace epzero::sq4
