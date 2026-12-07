// NEON is mandatory on AArch64 (e.g. Oracle Ampere A1, Apple Silicon), so no runtime check.
#if defined(__aarch64__)

#include <arm_neon.h>

#include "half.h"
#include "kernels.h"

namespace epzero::kernels {

float l2_neon(const float* a, const float* b, std::size_t dim) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    const float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    const float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    acc0 = vfmaq_f32(acc0, d0, d0);
    acc1 = vfmaq_f32(acc1, d1, d1);
    acc2 = vfmaq_f32(acc2, d2, d2);
    acc3 = vfmaq_f32(acc3, d3, d3);
  }
  for (; i + 4 <= dim; i += 4) {
    const float32x4_t d = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
    acc0 = vfmaq_f32(acc0, d, d);
  }
  float sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
  for (; i < dim; ++i) {
    const float d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

float sq8_dot_neon(const float* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const uint8x16_t bytes = vld1q_u8(codes + i);
    const uint16x8_t lo = vmovl_u8(vget_low_u8(bytes));
    const uint16x8_t hi = vmovl_u8(vget_high_u8(bytes));
    acc0 = vfmaq_f32(acc0, vld1q_f32(w + i), vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))));
    acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))));
    acc2 = vfmaq_f32(acc2, vld1q_f32(w + i + 8), vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))));
    acc3 = vfmaq_f32(acc3, vld1q_f32(w + i + 12), vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))));
  }
  float dot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
  for (; i < dim; ++i) dot += w[i] * static_cast<float>(codes[i]);
  return dot;
}

float ip_neon(const float* a, const float* b, std::size_t dim) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
    acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
  }
  for (; i + 4 <= dim; i += 4) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
  }
  float dot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
  for (; i < dim; ++i) {
    dot += a[i] * b[i];
  }
  return 1.0f - dot;
}

void l2_x4_neon(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                std::size_t dim, float out[4]) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    const float32x4_t qv = vld1q_f32(q + i);
    const float32x4_t d0 = vsubq_f32(qv, vld1q_f32(b0 + i));
    const float32x4_t d1 = vsubq_f32(qv, vld1q_f32(b1 + i));
    const float32x4_t d2 = vsubq_f32(qv, vld1q_f32(b2 + i));
    const float32x4_t d3 = vsubq_f32(qv, vld1q_f32(b3 + i));
    acc0 = vfmaq_f32(acc0, d0, d0);
    acc1 = vfmaq_f32(acc1, d1, d1);
    acc2 = vfmaq_f32(acc2, d2, d2);
    acc3 = vfmaq_f32(acc3, d3, d3);
  }
  out[0] = vaddvq_f32(acc0);
  out[1] = vaddvq_f32(acc1);
  out[2] = vaddvq_f32(acc2);
  out[3] = vaddvq_f32(acc3);
  for (; i < dim; ++i) {
    const float qi = q[i];
    const float d0 = qi - b0[i], d1 = qi - b1[i], d2 = qi - b2[i], d3 = qi - b3[i];
    out[0] += d0 * d0;
    out[1] += d1 * d1;
    out[2] += d2 * d2;
    out[3] += d3 * d3;
  }
}

void ip_x4_neon(const float* q, const float* b0, const float* b1, const float* b2, const float* b3,
                std::size_t dim, float out[4]) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    const float32x4_t qv = vld1q_f32(q + i);
    acc0 = vfmaq_f32(acc0, qv, vld1q_f32(b0 + i));
    acc1 = vfmaq_f32(acc1, qv, vld1q_f32(b1 + i));
    acc2 = vfmaq_f32(acc2, qv, vld1q_f32(b2 + i));
    acc3 = vfmaq_f32(acc3, qv, vld1q_f32(b3 + i));
  }
  out[0] = vaddvq_f32(acc0);
  out[1] = vaddvq_f32(acc1);
  out[2] = vaddvq_f32(acc2);
  out[3] = vaddvq_f32(acc3);
  for (; i < dim; ++i) {
    const float qi = q[i];
    out[0] += qi * b0[i];
    out[1] += qi * b1[i];
    out[2] += qi * b2[i];
    out[3] += qi * b3[i];
  }
  out[0] = 1.0f - out[0];
  out[1] = 1.0f - out[1];
  out[2] = 1.0f - out[2];
  out[3] = 1.0f - out[3];
}

namespace {
inline float32x4_t load_half(const std::uint16_t* p) noexcept { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }
}  // namespace

void half_to_float_neon(const std::uint16_t* in, float* out, std::size_t n) noexcept {
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) vst1q_f32(out + i, load_half(in + i));
  for (; i < n; ++i) out[i] = half::to_float(in[i]);
}

void float_to_half_neon(const float* in, std::uint16_t* out, std::size_t n) noexcept {
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) vst1_u16(out + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(in + i))));
  for (; i < n; ++i) out[i] = half::from_float(in[i]);
}

float l2_half_neon(const float* a, const std::uint16_t* b, std::size_t dim) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), load_half(b + i));
    const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), load_half(b + i + 4));
    acc0 = vfmaq_f32(acc0, d0, d0);
    acc1 = vfmaq_f32(acc1, d1, d1);
  }
  float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < dim; ++i) {
    const float d = a[i] - half::to_float(b[i]);
    sum += d * d;
  }
  return sum;
}

float ip_half_neon(const float* a, const std::uint16_t* b, std::size_t dim) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), load_half(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), load_half(b + i + 4));
  }
  float dot = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < dim; ++i) dot += a[i] * half::to_float(b[i]);
  return 1.0f - dot;
}

void l2_half_x4_neon(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                     const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    const float32x4_t qv = vld1q_f32(q + i);
    const float32x4_t d0 = vsubq_f32(qv, load_half(b0 + i));
    const float32x4_t d1 = vsubq_f32(qv, load_half(b1 + i));
    const float32x4_t d2 = vsubq_f32(qv, load_half(b2 + i));
    const float32x4_t d3 = vsubq_f32(qv, load_half(b3 + i));
    acc0 = vfmaq_f32(acc0, d0, d0);
    acc1 = vfmaq_f32(acc1, d1, d1);
    acc2 = vfmaq_f32(acc2, d2, d2);
    acc3 = vfmaq_f32(acc3, d3, d3);
  }
  out[0] = vaddvq_f32(acc0);
  out[1] = vaddvq_f32(acc1);
  out[2] = vaddvq_f32(acc2);
  out[3] = vaddvq_f32(acc3);
  for (; i < dim; ++i) {
    const float qi = q[i];
    const float d0 = qi - half::to_float(b0[i]);
    const float d1 = qi - half::to_float(b1[i]);
    const float d2 = qi - half::to_float(b2[i]);
    const float d3 = qi - half::to_float(b3[i]);
    out[0] += d0 * d0;
    out[1] += d1 * d1;
    out[2] += d2 * d2;
    out[3] += d3 * d3;
  }
}

void ip_half_x4_neon(const float* q, const std::uint16_t* b0, const std::uint16_t* b1, const std::uint16_t* b2,
                     const std::uint16_t* b3, std::size_t dim, float out[4]) noexcept {
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  std::size_t i = 0;
  for (; i + 4 <= dim; i += 4) {
    const float32x4_t qv = vld1q_f32(q + i);
    acc0 = vfmaq_f32(acc0, qv, load_half(b0 + i));
    acc1 = vfmaq_f32(acc1, qv, load_half(b1 + i));
    acc2 = vfmaq_f32(acc2, qv, load_half(b2 + i));
    acc3 = vfmaq_f32(acc3, qv, load_half(b3 + i));
  }
  out[0] = vaddvq_f32(acc0);
  out[1] = vaddvq_f32(acc1);
  out[2] = vaddvq_f32(acc2);
  out[3] = vaddvq_f32(acc3);
  for (; i < dim; ++i) {
    const float qi = q[i];
    out[0] += qi * half::to_float(b0[i]);
    out[1] += qi * half::to_float(b1[i]);
    out[2] += qi * half::to_float(b2[i]);
    out[3] += qi * half::to_float(b3[i]);
  }
  out[0] = 1.0f - out[0];
  out[1] = 1.0f - out[1];
  out[2] = 1.0f - out[2];
  out[3] = 1.0f - out[3];
}

// 4-bit codes (src/sq4.h), 64 per iteration: base ARMv8.0 fallback using vmull_s8 + vpadalq_s16
// (CPUs with ARMv8.2 dotprod dispatch at runtime to distance_neon_dotprod.cpp).
std::int32_t sq4_int_dot_neon(const std::int8_t* w, const std::uint8_t* codes, std::size_t dim) noexcept {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  const auto mul = [](int32x4_t acc, uint8x16_t c, const std::int8_t* x) {
    const int8x16_t s = vreinterpretq_s8_u8(c);
    const int8x16_t v = vld1q_s8(x);
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(s), vget_low_s8(v)));
    return vpadalq_s16(acc, vmull_high_s8(s, v));
  };
  std::size_t i = 0;
  for (; i + 64 <= dim; i += 64, codes += 32) {
    const uint8x16_t a = vld1q_u8(codes);
    const uint8x16_t b = vld1q_u8(codes + 16);
    acc0 = mul(acc0, vandq_u8(a, mask), w + i);
    acc1 = mul(acc1, vandq_u8(b, mask), w + i + 16);
    acc0 = mul(acc0, vshrq_n_u8(a, 4), w + i + 32);
    acc1 = mul(acc1, vshrq_n_u8(b, 4), w + i + 48);
  }
  if (i < dim) {  // a final block of 32 codes in 16 bytes
    const uint8x16_t a = vld1q_u8(codes);
    acc0 = mul(acc0, vandq_u8(a, mask), w + i);
    acc1 = mul(acc1, vshrq_n_u8(a, 4), w + i + 16);
  }
  return vaddvq_s32(vaddq_s32(acc0, acc1));
}

void sq4_int_dot_x4_neon(const std::int8_t* w, const std::uint8_t* c0, const std::uint8_t* c1,
                         const std::uint8_t* c2, const std::uint8_t* c3, std::size_t dim,
                         std::int32_t out[4]) noexcept {
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  int32x4_t acc2 = vdupq_n_s32(0);
  int32x4_t acc3 = vdupq_n_s32(0);
  const auto mul = [](int32x4_t acc, uint8x16_t c, int8x16_t v) {
    const int8x16_t s = vreinterpretq_s8_u8(c);
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(s), vget_low_s8(v)));
    return vpadalq_s16(acc, vmull_high_s8(s, v));
  };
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
      acc = mul(acc, vandq_u8(a, mask), wl0);
      acc = mul(acc, vandq_u8(b, mask), wl1);
      acc = mul(acc, vshrq_n_u8(a, 4), wh0);
      acc = mul(acc, vshrq_n_u8(b, 4), wh1);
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
      acc = mul(acc, vandq_u8(a, mask), wl);
      acc = mul(acc, vshrq_n_u8(a, 4), wh);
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

}  // namespace epzero::kernels

#endif
