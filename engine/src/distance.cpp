#include "epzero/distance.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

#include "kernels.h"
#include "platform.h"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace epzero {

std::string_view to_string(Metric metric) noexcept {
  switch (metric) {
    case Metric::L2: return "l2";
    case Metric::InnerProduct: return "ip";
    case Metric::Cosine: return "cosine";
  }
  return "unknown";
}

std::string_view to_string(SimdLevel level) noexcept {
  switch (level) {
    case SimdLevel::Scalar: return "scalar";
    case SimdLevel::AVX2: return "avx2";
    case SimdLevel::AVX512: return "avx512";
    case SimdLevel::NEON: return "neon";
    case SimdLevel::WasmSimd128: return "wasm";
  }
  return "unknown";
}

bool simd_level_supported(SimdLevel level) noexcept {
  switch (level) {
    case SimdLevel::Scalar: return true;
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX2: return platform::cpu().avx2 && platform::cpu().fma;
    case SimdLevel::AVX512: return platform::cpu().avx512f;
#endif
#if defined(__aarch64__)
    case SimdLevel::NEON: return true;
#endif
#if defined(__wasm_simd128__)
    case SimdLevel::WasmSimd128: return true;
#endif
    default: return false;
  }
}

namespace {

// Intel's first AVX-512 cores (Skylake-SP, Cascade Lake), as against Ice Lake and later and AMD Zen 4:
// the newer ones are also the ones with VBMI2. On the older ones the AVX-512 integer SQ8 kernel is
// slow on short vectors (see get_sq8_int_dot_fn).
#if defined(__x86_64__) || defined(_M_X64)
bool avx512_runs_at_full_clock() noexcept { return platform::cpu().avx512vbmi2; }
#endif

SimdLevel detect_simd_level() noexcept {
  if (const char* forced = std::getenv("EPZERO_SIMD")) {
    const std::string_view name(forced);
    for (SimdLevel level :
         {SimdLevel::Scalar, SimdLevel::AVX2, SimdLevel::AVX512, SimdLevel::NEON, SimdLevel::WasmSimd128}) {
      if (name == to_string(level) && simd_level_supported(level)) return level;
    }
  }
  for (SimdLevel level : {SimdLevel::AVX512, SimdLevel::AVX2, SimdLevel::NEON, SimdLevel::WasmSimd128}) {
    if (simd_level_supported(level)) return level;
  }
  return SimdLevel::Scalar;
}

}  // namespace

SimdLevel active_simd_level() noexcept {
  static const SimdLevel level = detect_simd_level();
  return level;
}

std::string machine_name() {
  std::string cpu;
#if defined(__x86_64__) || defined(_M_X64)
  cpu = platform::cpu_brand();
#elif defined(__APPLE__)
  char brand[256] = {};
  std::size_t size = sizeof(brand);
  if (sysctlbyname("machdep.cpu.brand_string", brand, &size, nullptr, 0) == 0) cpu = brand;
#elif defined(__linux__)
  // Arm Linux has no model name; the implementer and part numbers identify the core.
  if (std::FILE* f = std::fopen("/proc/cpuinfo", "r")) {
    char line[512];
    std::string implementer, part;
    while (std::fgets(line, sizeof(line), f) != nullptr && cpu.empty()) {
      const std::string_view text(line);
      const auto value = [&] {
        const auto colon = text.find(':');
        return std::string(colon == std::string_view::npos ? std::string_view() : text.substr(colon + 1));
      };
      if (text.starts_with("model name")) cpu = value();
      else if (text.starts_with("CPU implementer") && implementer.empty()) implementer = value();
      else if (text.starts_with("CPU part") && part.empty()) part = value();
    }
    std::fclose(f);
    if (cpu.empty() && !part.empty()) cpu = "arm" + implementer + part;
  }
#endif
  // Trim the padding and line ends the sources leave.
  cpu.erase(std::remove_if(cpu.begin(), cpu.end(), [](char c) { return c == '\0' || c == '\n'; }), cpu.end());
  const auto first = cpu.find_first_not_of(' ');
  cpu = first == std::string::npos ? std::string() : cpu.substr(first, cpu.find_last_not_of(' ') - first + 1);
  return cpu + "/" + std::string(to_string(active_simd_level()));
}

HalfDistanceFn get_half_distance_fn(Metric metric, SimdLevel level) noexcept {
  const bool l2 = metric == Metric::L2;
#if defined(__x86_64__) || defined(_M_X64)
  if (level == SimdLevel::AVX512 && simd_level_supported(SimdLevel::AVX512) && platform::cpu().f16c) {
    return l2 ? kernels::l2_half_avx512 : kernels::ip_half_avx512;
  }
  if ((level == SimdLevel::AVX2 || level == SimdLevel::AVX512) && simd_level_supported(level) &&
      platform::cpu().f16c) {
    return l2 ? kernels::l2_half_f16c : kernels::ip_half_f16c;
  }
#elif defined(__aarch64__)
  if (level == SimdLevel::NEON) return l2 ? kernels::l2_half_neon : kernels::ip_half_neon;
#endif
  (void)level;
  return l2 ? kernels::l2_half_scalar : kernels::ip_half_scalar;
}

HalfDistanceX4Fn get_half_distance_x4_fn(Metric metric, SimdLevel level) noexcept {
  const bool l2 = metric == Metric::L2;
#if defined(__x86_64__) || defined(_M_X64)
  if (level == SimdLevel::AVX512 && simd_level_supported(SimdLevel::AVX512) && platform::cpu().f16c) {
    return l2 ? kernels::l2_half_x4_avx512 : kernels::ip_half_x4_avx512;
  }
  if ((level == SimdLevel::AVX2 || level == SimdLevel::AVX512) && simd_level_supported(level) &&
      platform::cpu().f16c) {
    return l2 ? kernels::l2_half_x4_f16c : kernels::ip_half_x4_f16c;
  }
#elif defined(__aarch64__)
  if (level == SimdLevel::NEON) return l2 ? kernels::l2_half_x4_neon : kernels::ip_half_x4_neon;
#endif
  (void)level;
  return l2 ? kernels::l2_half_x4_scalar : kernels::ip_half_x4_scalar;
}

HalfToFloatFn get_half_to_float_fn(SimdLevel level) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  if (level == SimdLevel::AVX512 && simd_level_supported(SimdLevel::AVX512) && platform::cpu().f16c) {
    return kernels::half_to_float_avx512;
  }
  if ((level == SimdLevel::AVX2 || level == SimdLevel::AVX512) && simd_level_supported(level) && platform::cpu().f16c) {
    return kernels::half_to_float_f16c;
  }
#elif defined(__aarch64__)
  if (level == SimdLevel::NEON) return kernels::half_to_float_neon;
#endif
  (void)level;
  return kernels::half_to_float_scalar;
}

FloatToHalfFn get_float_to_half_fn(SimdLevel level) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  if (level == SimdLevel::AVX512 && simd_level_supported(SimdLevel::AVX512) && platform::cpu().f16c) {
    return kernels::float_to_half_avx512;
  }
  if ((level == SimdLevel::AVX2 || level == SimdLevel::AVX512) && simd_level_supported(level) && platform::cpu().f16c) {
    return kernels::float_to_half_f16c;
  }
#elif defined(__aarch64__)
  if (level == SimdLevel::NEON) return kernels::float_to_half_neon;
#endif
  (void)level;
  return kernels::float_to_half_scalar;
}

DistanceFn get_distance_fn(Metric metric, SimdLevel level) noexcept {
  if (!simd_level_supported(level)) return nullptr;
  // Cosine vectors are stored normalized, so cosine distance is the inner-product kernel.
  const bool l2 = metric == Metric::L2;
  switch (level) {
    case SimdLevel::Scalar: return l2 ? kernels::l2_scalar : kernels::ip_scalar;
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX2: return l2 ? kernels::l2_avx2 : kernels::ip_avx2;
    case SimdLevel::AVX512: return l2 ? kernels::l2_avx512 : kernels::ip_avx512;
#endif
#if defined(__aarch64__)
    case SimdLevel::NEON: return l2 ? kernels::l2_neon : kernels::ip_neon;
#endif
#if defined(__wasm_simd128__)
    case SimdLevel::WasmSimd128: return l2 ? kernels::l2_wasm : kernels::ip_wasm;
#endif
    default: return nullptr;
  }
}

DistanceFn get_distance_fn(Metric metric) noexcept {
  return get_distance_fn(metric, active_simd_level());
}

DistanceX4Fn get_distance_x4_fn(Metric metric, SimdLevel level) noexcept {
  if (!simd_level_supported(level)) return nullptr;
  const bool l2 = metric == Metric::L2;
  switch (level) {
    case SimdLevel::Scalar: return l2 ? kernels::l2_x4_scalar : kernels::ip_x4_scalar;
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX2: return l2 ? kernels::l2_x4_avx2 : kernels::ip_x4_avx2;
    case SimdLevel::AVX512: return l2 ? kernels::l2_x4_avx512 : kernels::ip_x4_avx512;
#endif
#if defined(__aarch64__)
    case SimdLevel::NEON: return l2 ? kernels::l2_x4_neon : kernels::ip_x4_neon;
#endif
    default: return l2 ? kernels::l2_x4_scalar : kernels::ip_x4_scalar;
  }
}

DistanceX4Fn get_distance_x4_fn(Metric metric) noexcept {
  return get_distance_x4_fn(metric, active_simd_level());
}

Sq8DotFn get_sq8_dot_fn(SimdLevel level) noexcept {
  if (!simd_level_supported(level)) return nullptr;
  switch (level) {
    case SimdLevel::Scalar: return kernels::sq8_dot_scalar;
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX2: return kernels::sq8_dot_avx2;
    case SimdLevel::AVX512: return kernels::sq8_dot_avx512;
#endif
#if defined(__aarch64__)
    case SimdLevel::NEON: return kernels::sq8_dot_neon;
#endif
#if defined(__wasm_simd128__)
    case SimdLevel::WasmSimd128: return kernels::sq8_dot_wasm;
#endif
    default: return nullptr;
  }
}

namespace {

#if defined(__x86_64__) || defined(_M_X64)
// VNNI is an extension within each SIMD level, so it is checked on its own (CPUID leaf 7).
// The level's own check already covers the OS saving the vector registers.
bool cpu_has_avx_vnni() noexcept { return platform::cpu().avx_vnni; }
bool cpu_has_avx512_vnni() noexcept { return platform::cpu().avx512vnni; }  // with AVX512BW
#elif defined(__aarch64__)
bool cpu_has_neon_dotprod() noexcept { return platform::arm_cpu().dotprod; }
#endif

}  // namespace

std::vector<std::pair<std::string_view, Sq8IntDotFn>> sq8_int_dot_variants() {
  std::vector<std::pair<std::string_view, Sq8IntDotFn>> out = {{"scalar", kernels::sq8_int_dot_scalar}};
#if defined(__x86_64__) || defined(_M_X64)
  if (simd_level_supported(SimdLevel::AVX2)) out.emplace_back("avx2", kernels::sq8_int_dot_avx2);
#if defined(EPZERO_HAVE_AVXVNNI)
  if (simd_level_supported(SimdLevel::AVX2) && cpu_has_avx_vnni()) out.emplace_back("avx-vnni", kernels::sq8_int_dot_avxvnni);
#endif
#if defined(EPZERO_HAVE_AVX512VNNI)
  if (simd_level_supported(SimdLevel::AVX512) && cpu_has_avx512_vnni()) {
    out.emplace_back("avx512-vnni", kernels::sq8_int_dot_avx512vnni);
  }
#endif
#endif
#if defined(__aarch64__) && defined(EPZERO_HAVE_NEON_DOTPROD)
  if (cpu_has_neon_dotprod()) out.emplace_back("neon-dotprod", kernels::sq8_int_dot_neon_dotprod);
#endif
  return out;
}

std::vector<std::pair<std::string_view, Sq8IntDotX4Fn>> sq8_int_dot_x4_variants() {
  std::vector<std::pair<std::string_view, Sq8IntDotX4Fn>> out = {{"scalar", kernels::sq8_int_dot_x4_scalar}};
#if defined(__x86_64__) || defined(_M_X64)
  if (simd_level_supported(SimdLevel::AVX2)) out.emplace_back("avx2", kernels::sq8_int_dot_x4_avx2);
#if defined(EPZERO_HAVE_AVXVNNI)
  if (simd_level_supported(SimdLevel::AVX2) && cpu_has_avx_vnni()) {
    out.emplace_back("avx-vnni", kernels::sq8_int_dot_x4_avxvnni);
  }
#endif
#if defined(EPZERO_HAVE_AVX512VNNI)
  if (simd_level_supported(SimdLevel::AVX512) && cpu_has_avx512_vnni()) {
    out.emplace_back("avx512-vnni", kernels::sq8_int_dot_x4_avx512vnni);
  }
#endif
#endif
#if defined(__aarch64__) && defined(EPZERO_HAVE_NEON_DOTPROD)
  if (cpu_has_neon_dotprod()) out.emplace_back("neon-dotprod", kernels::sq8_int_dot_x4_neon_dotprod);
#endif
  return out;
}

std::vector<std::pair<std::string_view, Sq8IntMatvec4Fn>> sq8_int_matvec4_variants() {
  std::vector<std::pair<std::string_view, Sq8IntMatvec4Fn>> out = {{"scalar", kernels::sq8_int_matvec4_scalar}};
#if defined(__x86_64__) || defined(_M_X64)
  if (simd_level_supported(SimdLevel::AVX2)) out.emplace_back("avx2", kernels::sq8_int_matvec4_avx2);
#if defined(EPZERO_HAVE_AVXVNNI)
  if (simd_level_supported(SimdLevel::AVX2) && cpu_has_avx_vnni()) {
    out.emplace_back("avx-vnni", kernels::sq8_int_matvec4_avxvnni);
  }
#endif
#if defined(EPZERO_HAVE_AVX512VNNI)
  if (simd_level_supported(SimdLevel::AVX512) && cpu_has_avx512_vnni()) {
    out.emplace_back("avx512-vnni", kernels::sq8_int_matvec4_avx512vnni);
  }
#endif
#endif
#if defined(__aarch64__) && defined(EPZERO_HAVE_NEON_DOTPROD)
  if (cpu_has_neon_dotprod()) out.emplace_back("neon-dotprod", kernels::sq8_int_matvec4_neon_dotprod);
#endif
  return out;
}

Sq8IntDotX4Fn get_sq8_int_dot_x4_fn(SimdLevel level, [[maybe_unused]] std::size_t dim) noexcept {
  if (!simd_level_supported(level)) return nullptr;
  switch (level) {
    case SimdLevel::Scalar: return kernels::sq8_int_dot_x4_scalar;
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX512:
#if defined(EPZERO_HAVE_AVX512VNNI)
      if (cpu_has_avx512_vnni()) {
        const char* forced = std::getenv("EPZERO_SQ8_KERNEL");
        const bool whole_blocks = dim > 0 && dim % 64 == 0;
        const std::string_view choice = forced != nullptr ? forced : "";
        if (choice != "avx2" && (avx512_runs_at_full_clock() || whole_blocks || choice == "avx512")) {
          return kernels::sq8_int_dot_x4_avx512vnni;
        }
      }
#endif
      [[fallthrough]];
    case SimdLevel::AVX2:
#if defined(EPZERO_HAVE_AVXVNNI)
      if (cpu_has_avx_vnni()) return kernels::sq8_int_dot_x4_avxvnni;
#endif
      return kernels::sq8_int_dot_x4_avx2;
#endif
#if defined(__aarch64__) && defined(EPZERO_HAVE_NEON_DOTPROD)
    case SimdLevel::NEON:
      if (cpu_has_neon_dotprod()) return kernels::sq8_int_dot_x4_neon_dotprod;
      return nullptr;
#endif
    default: return nullptr;
  }
}

Sq8IntMatvec4Fn get_sq8_int_matvec4_fn(SimdLevel level, [[maybe_unused]] std::size_t dim) noexcept {
  if (!simd_level_supported(level)) return nullptr;
  switch (level) {
    case SimdLevel::Scalar: return kernels::sq8_int_matvec4_scalar;
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX512:
#if defined(EPZERO_HAVE_AVX512VNNI)
      if (cpu_has_avx512_vnni()) {
        const char* forced = std::getenv("EPZERO_SQ8_KERNEL");
        const bool whole_blocks = dim > 0 && dim % 64 == 0;
        const std::string_view choice = forced != nullptr ? forced : "";
        if (choice != "avx2" && (avx512_runs_at_full_clock() || whole_blocks || choice == "avx512")) {
          return kernels::sq8_int_matvec4_avx512vnni;
        }
      }
#endif
      [[fallthrough]];
    case SimdLevel::AVX2:
#if defined(EPZERO_HAVE_AVXVNNI)
      if (cpu_has_avx_vnni()) return kernels::sq8_int_matvec4_avxvnni;
#endif
      return kernels::sq8_int_matvec4_avx2;
#endif
#if defined(__aarch64__) && defined(EPZERO_HAVE_NEON_DOTPROD)
    case SimdLevel::NEON:
      if (cpu_has_neon_dotprod()) return kernels::sq8_int_matvec4_neon_dotprod;
      return nullptr;
#endif
    default: return nullptr;
  }
}

Sq8IntDotFn get_sq8_int_dot_fn(SimdLevel level, [[maybe_unused]] std::size_t dim) noexcept {
  if (!simd_level_supported(level)) return nullptr;
  switch (level) {
    case SimdLevel::Scalar: return kernels::sq8_int_dot_scalar;
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX512:
#if defined(EPZERO_HAVE_AVX512VNNI)
      // On the first AVX-512 Xeons only for whole 64-byte blocks: on a Gold 6226 (Cascade Lake),
      // SQ8 search with the AVX2 integer kernel was 61% faster on GloVe-100 and 73% on DEEP10M (100
      // and 96 dimensions: the AVX-512 kernel's tail, which reads past the record's lines), while on GIST1M and DBpedia (960 and
      // 1,536) the AVX-512 kernel was 3-5% faster. Float search stays on AVX-512 throughout.
      // EPZERO_SQ8_KERNEL=avx512 forces it and =avx2 avoids it (for A/B runs).
      if (cpu_has_avx512_vnni()) {
        const char* forced = std::getenv("EPZERO_SQ8_KERNEL");
        const bool whole_blocks = dim > 0 && dim % 64 == 0;
        const std::string_view choice = forced != nullptr ? forced : "";
        if (choice != "avx2" && (avx512_runs_at_full_clock() || whole_blocks || choice == "avx512")) {
          return kernels::sq8_int_dot_avx512vnni;
        }
      }
#endif
      [[fallthrough]];
    case SimdLevel::AVX2:
#if defined(EPZERO_HAVE_AVXVNNI)
      if (cpu_has_avx_vnni()) return kernels::sq8_int_dot_avxvnni;
#endif
      return kernels::sq8_int_dot_avx2;
#endif
#if defined(__aarch64__) && defined(EPZERO_HAVE_NEON_DOTPROD)
    case SimdLevel::NEON:
      if (cpu_has_neon_dotprod()) return kernels::sq8_int_dot_neon_dotprod;
      return nullptr;
#endif
    default: return nullptr;  // Base ARMv8 (no dotprod) and WebAssembly: float kernel is as fast
  }
}

std::vector<std::pair<std::string_view, Sq8IntDotFn>> sq4_int_dot_variants() {
  std::vector<std::pair<std::string_view, Sq8IntDotFn>> out = {{"scalar", kernels::sq4_int_dot_scalar}};
#if defined(__x86_64__) || defined(_M_X64)
  if (simd_level_supported(SimdLevel::AVX2)) out.emplace_back("avx2", kernels::sq4_int_dot_avx2);
#if defined(EPZERO_HAVE_AVXVNNI)
  if (simd_level_supported(SimdLevel::AVX2) && cpu_has_avx_vnni()) out.emplace_back("avx-vnni", kernels::sq4_int_dot_avxvnni);
#endif
#if defined(EPZERO_HAVE_AVX512VNNI)
  if (simd_level_supported(SimdLevel::AVX512) && cpu_has_avx512_vnni()) {
    out.emplace_back("avx512-vnni", kernels::sq4_int_dot_avx512vnni);
  }
#endif
#endif
#if defined(__aarch64__)
  out.emplace_back("neon", kernels::sq4_int_dot_neon);
#if defined(EPZERO_HAVE_NEON_DOTPROD)
  if (cpu_has_neon_dotprod()) out.emplace_back("neon-dotprod", kernels::sq4_int_dot_neon_dotprod);
#endif
#endif
  return out;
}

std::vector<std::pair<std::string_view, Sq8IntDotX4Fn>> sq4_int_dot_x4_variants() {
  std::vector<std::pair<std::string_view, Sq8IntDotX4Fn>> out = {{"scalar", kernels::sq4_int_dot_x4_scalar}};
#if defined(__x86_64__) || defined(_M_X64)
  if (simd_level_supported(SimdLevel::AVX2)) out.emplace_back("avx2", kernels::sq4_int_dot_x4_avx2);
#if defined(EPZERO_HAVE_AVXVNNI)
  if (simd_level_supported(SimdLevel::AVX2) && cpu_has_avx_vnni()) {
    out.emplace_back("avx-vnni", kernels::sq4_int_dot_x4_avxvnni);
  }
#endif
#if defined(EPZERO_HAVE_AVX512VNNI)
  if (simd_level_supported(SimdLevel::AVX512) && cpu_has_avx512_vnni()) {
    out.emplace_back("avx512-vnni", kernels::sq4_int_dot_x4_avx512vnni);
  }
#endif
#endif
#if defined(__aarch64__)
  out.emplace_back("neon", kernels::sq4_int_dot_x4_neon);
#if defined(EPZERO_HAVE_NEON_DOTPROD)
  if (cpu_has_neon_dotprod()) out.emplace_back("neon-dotprod", kernels::sq4_int_dot_x4_neon_dotprod);
#endif
#endif
  return out;
}

void sq4_prepack_weights_avx512(std::int8_t* w, std::size_t dim) noexcept {
  for (std::size_t i = 0; i + 128 <= dim; i += 128) {
    std::int8_t tmp[32];
    std::memcpy(tmp, w + i + 32, 32);
    std::memcpy(w + i + 32, w + i + 64, 32);
    std::memcpy(w + i + 64, tmp, 32);
  }
}

Sq4Kernels get_sq4_kernels(SimdLevel level, [[maybe_unused]] std::size_t dim) noexcept {
  if (!simd_level_supported(level)) return {kernels::sq4_int_dot_scalar, kernels::sq4_int_dot_x4_scalar, false};
  switch (level) {
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX512:
#if defined(EPZERO_HAVE_AVX512VNNI)
      if (cpu_has_avx512_vnni()) {
        const char* forced = std::getenv("EPZERO_SQ8_KERNEL");
        const std::string_view choice = forced != nullptr ? forced : "";
        const bool whole_blocks = dim > 0 && dim % 128 == 0;
        if (choice != "avx2" && (avx512_runs_at_full_clock() || whole_blocks || choice == "avx512")) {
          return {kernels::sq4_int_dot_avx512vnni_prepacked, kernels::sq4_int_dot_x4_avx512vnni_prepacked, true};
        }
      }
#endif
      [[fallthrough]];
    case SimdLevel::AVX2:
#if defined(EPZERO_HAVE_AVXVNNI)
      if (cpu_has_avx_vnni()) return {kernels::sq4_int_dot_avxvnni, kernels::sq4_int_dot_x4_avxvnni, false};
#endif
      return {kernels::sq4_int_dot_avx2, kernels::sq4_int_dot_x4_avx2, false};
#endif
#if defined(__aarch64__)
    case SimdLevel::NEON:
#if defined(EPZERO_HAVE_NEON_DOTPROD)
      if (cpu_has_neon_dotprod()) {
        return {kernels::sq4_int_dot_neon_dotprod, kernels::sq4_int_dot_x4_neon_dotprod, false};
      }
#endif
      return {kernels::sq4_int_dot_neon, kernels::sq4_int_dot_x4_neon, false};
#endif
    default: return {kernels::sq4_int_dot_scalar, kernels::sq4_int_dot_x4_scalar, false};
  }
}

// As for 8-bit codes: on the first AVX-512 Xeons, which lower their clock under 512-bit work, the AVX-512
// kernel only where it runs whole 128-code iterations; EPZERO_SQ8_KERNEL=avx2 / avx512 decides for both.
Sq8IntDotFn get_sq4_int_dot_fn(SimdLevel level, [[maybe_unused]] std::size_t dim) noexcept {
  if (!simd_level_supported(level)) return kernels::sq4_int_dot_scalar;
  switch (level) {
#if defined(__x86_64__) || defined(_M_X64)
    case SimdLevel::AVX512:
#if defined(EPZERO_HAVE_AVX512VNNI)
      if (cpu_has_avx512_vnni()) {
        const char* forced = std::getenv("EPZERO_SQ8_KERNEL");
        const std::string_view choice = forced != nullptr ? forced : "";
        const bool whole_blocks = dim > 0 && dim % 128 == 0;
        if (choice != "avx2" && (avx512_runs_at_full_clock() || whole_blocks || choice == "avx512")) {
          return kernels::sq4_int_dot_avx512vnni;
        }
      }
#endif
      [[fallthrough]];
    case SimdLevel::AVX2:
#if defined(EPZERO_HAVE_AVXVNNI)
      if (cpu_has_avx_vnni()) return kernels::sq4_int_dot_avxvnni;
#endif
      return kernels::sq4_int_dot_avx2;
#endif
#if defined(__aarch64__)
    case SimdLevel::NEON:
#if defined(EPZERO_HAVE_NEON_DOTPROD)
      if (cpu_has_neon_dotprod()) return kernels::sq4_int_dot_neon_dotprod;
#endif
      return kernels::sq4_int_dot_neon;
#endif
    default: return kernels::sq4_int_dot_scalar;
  }
}

RabitqIpFn get_rabitq_ip_fn(SimdLevel level) noexcept {
  if (!simd_level_supported(level)) return nullptr;
#if defined(__x86_64__) || defined(_M_X64)
  if (level == SimdLevel::AVX2 || level == SimdLevel::AVX512) return kernels::rabitq_ip_popcnt;
#endif
  return kernels::rabitq_ip_scalar;
}

void normalize(float* v, std::size_t dim) noexcept {
  float norm_sq = 0.0f;
  for (std::size_t i = 0; i < dim; ++i) norm_sq += v[i] * v[i];
  if (norm_sq <= 0.0f) return;
  const float inv = 1.0f / std::sqrt(norm_sq);
  for (std::size_t i = 0; i < dim; ++i) v[i] *= inv;
}

}  // namespace epzero
