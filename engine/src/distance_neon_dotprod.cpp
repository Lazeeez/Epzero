// Compiled with -march=armv8.2-a+dotprod on AArch64. Only called after runtime CPU detection
// (platform::arm_cpu().dotprod), so portable ARMv8.0 binaries run on older CPUs and still engage
// ARMv8.2 SDOT (vdotq_s32) on AWS Graviton 2/3/4, Ampere Altra, and Apple Silicon.
#if defined(__aarch64__)

#include <arm_neon.h>

#include "kernels.h"

namespace epzero::kernels {

// 4-bit codes (src/sq4.h), 64 per iteration: low and high nibbles are values in [0, 15], which
// fit signed int8 directly, so vdotq_s32 computes 16 MACs per instruction with exact int32 results.
std::int32_t sq4_int_dot_neon_dotprod(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  std::size_t i = 0;
  for (; i + 64 <= dim; i += 64, codes += 32) {
    const uint8x16_t a = vld1q_u8(codes);
    const uint8x16_t b = vld1q_u8(codes + 16);
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(a, mask)), vld1q_s8(w + i));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vandq_u8(b, mask)), vld1q_s8(w + i + 16));
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vshrq_n_u8(a, 4)), vld1q_s8(w + i + 32));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), vld1q_s8(w + i + 48));
  }
  if (i < dim) {
    const uint8x16_t a = vld1q_u8(codes);
    acc0 = vdotq_s32(acc0, vreinterpretq_s8_u8(vandq_u8(a, mask)), vld1q_s8(w + i));
    acc1 = vdotq_s32(acc1, vreinterpretq_s8_u8(vshrq_n_u8(a, 4)), vld1q_s8(w + i + 16));
  }
  return vaddvq_s32(vaddq_s32(acc0, acc1));
}

void sq4_int_dot_x4_neon_dotprod(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                                 const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                                 std::int32_t out[4]) noexcept {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  int32x4_t acc2 = vdupq_n_s32(0);
  int32x4_t acc3 = vdupq_n_s32(0);
  std::size_t i = 0;
  std::size_t off = 0;
  for (; i + 64 <= dim; i += 64, off += 32) {
    const int8x16_t wl0 = vld1q_s8(w + i);
    const int8x16_t wl1 = vld1q_s8(w + i + 16);
    const int8x16_t wh0 = vld1q_s8(w + i + 32);
    const int8x16_t wh1 = vld1q_s8(w + i + 48);
    const auto step = [&](int32x4_t& acc, const std::uint8_t* p) {
      const uint8x16_t a = vld1q_u8(p);
      const uint8x16_t b = vld1q_u8(p + 16);
      acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(a, mask)), wl0);
      acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(b, mask)), wl1);
      acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(a, 4)), wh0);
      acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), wh1);
    };
    step(acc0, c0 + off);
    step(acc1, c1 + off);
    step(acc2, c2 + off);
    step(acc3, c3 + off);
  }
  if (i < dim) {
    const int8x16_t wl = vld1q_s8(w + i);
    const int8x16_t wh = vld1q_s8(w + i + 16);
    const auto tail = [&](int32x4_t& acc, const std::uint8_t* p) {
      const uint8x16_t a = vld1q_u8(p);
      acc = vdotq_s32(acc, vreinterpretq_s8_u8(vandq_u8(a, mask)), wl);
      acc = vdotq_s32(acc, vreinterpretq_s8_u8(vshrq_n_u8(a, 4)), wh);
    };
    tail(acc0, c0 + off);
    tail(acc1, c1 + off);
    tail(acc2, c2 + off);
    tail(acc3, c3 + off);
  }
  out[0] = vaddvq_s32(acc0);
  out[1] = vaddvq_s32(acc1);
  out[2] = vaddvq_s32(acc2);
  out[3] = vaddvq_s32(acc3);
}

// Integer SQ8 dot products with ARMv8.2 SDOT (vdotq_s32).
// Unsigned uint8 codes c in [0, 255] are shifted to signed c_s = (c ^ 0x80) = c - 128 in [-128, 127],
// so sum(w_i * c_i) = sum(w_i * c_s_i) + 128 * sum(w_i). Exact int32 equality with sq8_int_dot_scalar.
std::int32_t sq8_int_dot_neon_dotprod(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  const uint8x16_t sign = vdupq_n_u8(0x80);
  const int8x16_t ones = vdupq_n_s8(1);
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  int32x4_t wsum = vdupq_n_s32(0);
  std::size_t i = 0;
  for (; i + 32 <= dim; i += 32) {
    const int8x16_t w0 = vld1q_s8(w + i);
    const int8x16_t w1 = vld1q_s8(w + i + 16);
    const int8x16_t c0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(codes + i), sign));
    const int8x16_t c1 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(codes + i + 16), sign));
    acc0 = vdotq_s32(acc0, w0, c0);
    acc1 = vdotq_s32(acc1, w1, c1);
    wsum = vdotq_s32(wsum, w0, ones);
    wsum = vdotq_s32(wsum, w1, ones);
  }
  for (; i + 16 <= dim; i += 16) {
    const int8x16_t w0 = vld1q_s8(w + i);
    const int8x16_t c0 = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(codes + i), sign));
    acc0 = vdotq_s32(acc0, w0, c0);
    wsum = vdotq_s32(wsum, w0, ones);
  }
  std::int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1)) + vaddvq_s32(wsum) * 128;
  for (; i < dim; ++i) sum += static_cast<std::int32_t>(w[i]) * static_cast<std::int32_t>(codes[i]);
  return sum;
}

void sq8_int_dot_x4_neon_dotprod(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                                 const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                                 std::int32_t out[4]) noexcept {
  const uint8x16_t sign = vdupq_n_u8(0x80);
  const int8x16_t ones = vdupq_n_s8(1);
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  int32x4_t acc2 = vdupq_n_s32(0);
  int32x4_t acc3 = vdupq_n_s32(0);
  int32x4_t wsum = vdupq_n_s32(0);
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const int8x16_t wv = vld1q_s8(w + i);
    wsum = vdotq_s32(wsum, wv, ones);
    acc0 = vdotq_s32(acc0, wv, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c0 + i), sign)));
    acc1 = vdotq_s32(acc1, wv, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c1 + i), sign)));
    acc2 = vdotq_s32(acc2, wv, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c2 + i), sign)));
    acc3 = vdotq_s32(acc3, wv, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c3 + i), sign)));
  }
  const std::int32_t bias = vaddvq_s32(wsum) * 128;
  out[0] = vaddvq_s32(acc0) + bias;
  out[1] = vaddvq_s32(acc1) + bias;
  out[2] = vaddvq_s32(acc2) + bias;
  out[3] = vaddvq_s32(acc3) + bias;
  for (; i < dim; ++i) {
    const std::int32_t wi = w[i];
    out[0] += wi * static_cast<std::int32_t>(c0[i]);
    out[1] += wi * static_cast<std::int32_t>(c1[i]);
    out[2] += wi * static_cast<std::int32_t>(c2[i]);
    out[3] += wi * static_cast<std::int32_t>(c3[i]);
  }
}

void sq8_int_matvec4_neon_dotprod(const std::int8_t* w0, const std::int8_t* w1, const std::int8_t* w2,
                                  const std::int8_t* w3, const std::uint8_t* codes, std::size_t dim,
                                  std::int32_t out[4]) noexcept {
  const uint8x16_t sign = vdupq_n_u8(0x80);
  const int8x16_t ones = vdupq_n_s8(1);
  int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0), acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
  int32x4_t ws0 = vdupq_n_s32(0), ws1 = vdupq_n_s32(0), ws2 = vdupq_n_s32(0), ws3 = vdupq_n_s32(0);
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const int8x16_t cv = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(codes + i), sign));
    const int8x16_t v0 = vld1q_s8(w0 + i);
    const int8x16_t v1 = vld1q_s8(w1 + i);
    const int8x16_t v2 = vld1q_s8(w2 + i);
    const int8x16_t v3 = vld1q_s8(w3 + i);
    acc0 = vdotq_s32(acc0, v0, cv);
    acc1 = vdotq_s32(acc1, v1, cv);
    acc2 = vdotq_s32(acc2, v2, cv);
    acc3 = vdotq_s32(acc3, v3, cv);
    ws0 = vdotq_s32(ws0, v0, ones);
    ws1 = vdotq_s32(ws1, v1, ones);
    ws2 = vdotq_s32(ws2, v2, ones);
    ws3 = vdotq_s32(ws3, v3, ones);
  }
  out[0] = vaddvq_s32(acc0) + vaddvq_s32(ws0) * 128;
  out[1] = vaddvq_s32(acc1) + vaddvq_s32(ws1) * 128;
  out[2] = vaddvq_s32(acc2) + vaddvq_s32(ws2) * 128;
  out[3] = vaddvq_s32(acc3) + vaddvq_s32(ws3) * 128;
  for (; i < dim; ++i) {
    const std::int32_t ci = codes[i];
    out[0] += static_cast<std::int32_t>(w0[i]) * ci;
    out[1] += static_cast<std::int32_t>(w1[i]) * ci;
    out[2] += static_cast<std::int32_t>(w2[i]) * ci;
    out[3] += static_cast<std::int32_t>(w3[i]) * ci;
  }
}

}  // namespace epzero::kernels

#endif
