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
struct MultiGpuIndex::Impl {};
struct MultiGpuHnswIndex::Impl {};

bool gpu_available() noexcept { return false; }
int gpu_device_count() noexcept { return 0; }
GpuDeviceInfo gpu_device_info(int) { throw_no_cuda(); }

GpuIndex::GpuIndex(std::size_t, Metric, bool, int) { throw_no_cuda(); }
GpuIndex::~GpuIndex() = default;
GpuIndex::GpuIndex(GpuIndex&&) noexcept = default;
GpuIndex& GpuIndex::operator=(GpuIndex&&) noexcept = default;
void GpuIndex::add_batch(const std::uint64_t*, const float*, std::size_t) { throw_no_cuda(); }
bool GpuIndex::remove(std::uint64_t) { throw_no_cuda(); }
std::size_t GpuIndex::compact() { throw_no_cuda(); }
void GpuIndex::search_batch(const float*, std::size_t, std::size_t, std::uint64_t*, float*, const std::uint8_t*) const {
  throw_no_cuda();
}
void GpuIndex::search_filtered(const float*, std::size_t, std::size_t, std::uint64_t*, float*, const std::uint64_t*,
                               std::size_t) const {
  throw_no_cuda();
}
bool GpuIndex::contains(std::uint64_t) const noexcept { return false; }
std::size_t GpuIndex::size() const noexcept { return 0; }
std::size_t GpuIndex::slot_count() const noexcept { return 0; }
std::size_t GpuIndex::deleted_count() const noexcept { return 0; }
std::size_t GpuIndex::dim() const noexcept { return 0; }
Metric GpuIndex::metric() const noexcept { return Metric::L2; }
bool GpuIndex::use_fp16() const noexcept { return false; }
int GpuIndex::device_id() const noexcept { return 0; }
std::size_t GpuIndex::vram_bytes() const noexcept { return 0; }

GpuHnswIndex::GpuHnswIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuHnswIndex::~GpuHnswIndex() = default;
GpuHnswIndex::GpuHnswIndex(GpuHnswIndex&&) noexcept = default;
GpuHnswIndex& GpuHnswIndex::operator=(GpuHnswIndex&&) noexcept = default;
std::unique_ptr<GpuHnswIndex> GpuHnswIndex::from_index(const HnswIndex&, bool, int, bool, bool) { throw_no_cuda(); }
void GpuHnswIndex::add_batch(const std::uint64_t*, const float*, std::size_t, std::size_t) { throw_no_cuda(); }
bool GpuHnswIndex::remove(std::uint64_t) { throw_no_cuda(); }
bool GpuHnswIndex::contains(std::uint64_t) const noexcept { return false; }
std::size_t GpuHnswIndex::compact() { throw_no_cuda(); }
void GpuHnswIndex::search_batch(const float*, std::size_t, std::size_t, std::size_t, std::uint64_t*, float*,
                                const std::uint8_t*, std::size_t) const {
  throw_no_cuda();
}
void GpuHnswIndex::search_filtered(const float*, std::size_t, std::size_t, std::size_t, std::uint64_t*, float*,
                                   const std::uint64_t*, std::size_t, std::size_t) const {
  throw_no_cuda();
}
std::size_t GpuHnswIndex::size() const noexcept { return 0; }
std::size_t GpuHnswIndex::slot_count() const noexcept { return 0; }
std::size_t GpuHnswIndex::deleted_count() const noexcept { return 0; }
std::size_t GpuHnswIndex::dim() const noexcept { return 0; }
Metric GpuHnswIndex::metric() const noexcept { return Metric::L2; }
bool GpuHnswIndex::use_fp16() const noexcept { return false; }
bool GpuHnswIndex::use_sq8() const noexcept { return false; }
bool GpuHnswIndex::rerank_on_gpu() const noexcept { return false; }
int GpuHnswIndex::device_id() const noexcept { return 0; }
std::size_t GpuHnswIndex::vram_bytes() const noexcept { return 0; }

MultiGpuIndex::MultiGpuIndex(std::size_t, Metric, bool, std::vector<int>) { throw_no_cuda(); }
MultiGpuIndex::~MultiGpuIndex() = default;
MultiGpuIndex::MultiGpuIndex(MultiGpuIndex&&) noexcept = default;
MultiGpuIndex& MultiGpuIndex::operator=(MultiGpuIndex&&) noexcept = default;
void MultiGpuIndex::add_batch(const std::uint64_t*, const float*, std::size_t) { throw_no_cuda(); }
bool MultiGpuIndex::remove(std::uint64_t) { throw_no_cuda(); }
std::size_t MultiGpuIndex::compact() { throw_no_cuda(); }
void MultiGpuIndex::search_batch(const float*, std::size_t, std::size_t, std::uint64_t*, float*) const {
  throw_no_cuda();
}
void MultiGpuIndex::search_filtered(const float*, std::size_t, std::size_t, std::uint64_t*, float*,
                                    const std::uint64_t*, std::size_t) const {
  throw_no_cuda();
}
bool MultiGpuIndex::contains(std::uint64_t) const noexcept { return false; }
std::size_t MultiGpuIndex::size() const noexcept { return 0; }
std::size_t MultiGpuIndex::deleted_count() const noexcept { return 0; }
std::size_t MultiGpuIndex::dim() const noexcept { return 0; }
Metric MultiGpuIndex::metric() const noexcept { return Metric::L2; }
bool MultiGpuIndex::use_fp16() const noexcept { return false; }
std::vector<int> MultiGpuIndex::device_ids() const { return {}; }
std::size_t MultiGpuIndex::vram_bytes() const noexcept { return 0; }

MultiGpuHnswIndex::MultiGpuHnswIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MultiGpuHnswIndex::~MultiGpuHnswIndex() = default;
MultiGpuHnswIndex::MultiGpuHnswIndex(MultiGpuHnswIndex&&) noexcept = default;
MultiGpuHnswIndex& MultiGpuHnswIndex::operator=(MultiGpuHnswIndex&&) noexcept = default;
std::unique_ptr<MultiGpuHnswIndex> MultiGpuHnswIndex::from_index(const HnswIndex&, bool, std::vector<int>, bool, bool) {
  throw_no_cuda();
}
void MultiGpuHnswIndex::add_batch(const std::uint64_t*, const float*, std::size_t, std::size_t) { throw_no_cuda(); }
bool MultiGpuHnswIndex::remove(std::uint64_t) { throw_no_cuda(); }
std::size_t MultiGpuHnswIndex::compact() { throw_no_cuda(); }
void MultiGpuHnswIndex::search_batch(const float*, std::size_t, std::size_t, std::size_t, std::uint64_t*,
                                     float*, std::size_t) const {
  throw_no_cuda();
}
void MultiGpuHnswIndex::search_filtered(const float*, std::size_t, std::size_t, std::size_t, std::uint64_t*, float*,
                                        const std::uint64_t*, std::size_t, std::size_t) const {
  throw_no_cuda();
}
bool MultiGpuHnswIndex::contains(std::uint64_t) const noexcept { return false; }
std::size_t MultiGpuHnswIndex::size() const noexcept { return 0; }
std::size_t MultiGpuHnswIndex::deleted_count() const noexcept { return 0; }
std::size_t MultiGpuHnswIndex::dim() const noexcept { return 0; }
Metric MultiGpuHnswIndex::metric() const noexcept { return Metric::L2; }
bool MultiGpuHnswIndex::use_fp16() const noexcept { return false; }
bool MultiGpuHnswIndex::use_sq8() const noexcept { return false; }
bool MultiGpuHnswIndex::rerank_on_gpu() const noexcept { return false; }
std::vector<int> MultiGpuHnswIndex::device_ids() const { return {}; }
std::size_t MultiGpuHnswIndex::vram_bytes() const noexcept { return 0; }

bool gpu_matmul(const float*, const float*, float*, std::size_t, std::size_t, std::size_t, bool, bool, int) noexcept {
  return false;
}
bool gpu_gram_xtx(const float*, std::size_t, std::size_t, float*, int) noexcept { return false; }
bool gpu_exact_knn(const float*, std::size_t, const float*, std::size_t, std::size_t, Metric, std::size_t,
                   std::uint32_t*, float*, bool, int) noexcept {
  return false;
}

}  // namespace epzero
