#include "epzero/gpu.h"

#include <stdexcept>

namespace epzero {

namespace {
[[noreturn]] void throw_no_cuda() {
  throw std::runtime_error("Epzero was built without CUDA support; rebuild with -DEPZERO_BUILD_CUDA=ON");
}
}  // namespace

struct GpuIndex::Impl {};
struct GpuHnswIndex::Impl {};

bool gpu_available() noexcept { return false; }
int gpu_device_count() noexcept { return 0; }
GpuDeviceInfo gpu_device_info(int) { throw_no_cuda(); }

GpuIndex::GpuIndex(std::size_t, Metric, bool, int) { throw_no_cuda(); }
GpuIndex::~GpuIndex() = default;
GpuIndex::GpuIndex(GpuIndex&&) noexcept = default;
GpuIndex& GpuIndex::operator=(GpuIndex&&) noexcept = default;
void GpuIndex::add_batch(const std::uint64_t*, const float*, std::size_t) { throw_no_cuda(); }
void GpuIndex::search_batch(const float*, std::size_t, std::size_t, std::uint64_t*, float*, const std::uint8_t*) const {
  throw_no_cuda();
}
std::size_t GpuIndex::size() const noexcept { return 0; }
std::size_t GpuIndex::dim() const noexcept { return 0; }
Metric GpuIndex::metric() const noexcept { return Metric::L2; }
bool GpuIndex::use_fp16() const noexcept { return false; }
int GpuIndex::device_id() const noexcept { return 0; }
std::size_t GpuIndex::vram_bytes() const noexcept { return 0; }

GpuHnswIndex::GpuHnswIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuHnswIndex::~GpuHnswIndex() = default;
GpuHnswIndex::GpuHnswIndex(GpuHnswIndex&&) noexcept = default;
GpuHnswIndex& GpuHnswIndex::operator=(GpuHnswIndex&&) noexcept = default;
std::unique_ptr<GpuHnswIndex> GpuHnswIndex::from_index(const HnswIndex&, bool, int) { throw_no_cuda(); }
void GpuHnswIndex::search_batch(const float*, std::size_t, std::size_t, std::size_t, std::uint64_t*, float*) const {
  throw_no_cuda();
}
std::size_t GpuHnswIndex::size() const noexcept { return 0; }
std::size_t GpuHnswIndex::dim() const noexcept { return 0; }
Metric GpuHnswIndex::metric() const noexcept { return Metric::L2; }
bool GpuHnswIndex::use_fp16() const noexcept { return false; }
int GpuHnswIndex::device_id() const noexcept { return 0; }
std::size_t GpuHnswIndex::vram_bytes() const noexcept { return 0; }

bool gpu_matmul(const float*, const float*, float*, std::size_t, std::size_t, std::size_t, bool, bool, int) noexcept {
  return false;
}
bool gpu_gram_xtx(const float*, std::size_t, std::size_t, float*, int) noexcept { return false; }
bool gpu_exact_knn(const float*, std::size_t, const float*, std::size_t, std::size_t, Metric, std::size_t,
                   std::uint32_t*, float*, bool, int) noexcept {
  return false;
}

}  // namespace epzero
