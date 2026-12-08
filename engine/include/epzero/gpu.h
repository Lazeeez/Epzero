#pragma once

// Native CUDA C++ GPU acceleration backend for Epzero.
//
// When compiled with -DEPZERO_BUILD_CUDA=ON (or AUTO with CUDA Toolkit present), provides:
//   1. GpuIndex: VRAM-resident FP32 and FP16 Tensor-Core exact batch search via cuBLAS GEMM +
//      fused warp-cooperative Top-K selection (L2, InnerProduct, Cosine, optional filter mask).
//   2. GpuHnswIndex: CAGRA-style warp-cooperative GPU HNSW layer-0 graph traversal in VRAM,
//      uploaded directly from any built CPU HnswIndex.
//   3. GPU linear algebra & kNN primitives (`gpu_covariance`, `gpu_matmul`, `gpu_exact_knn`) used
//      to accelerate PCA/subspace training, calibration ground truth, and OOD bridging.
//
// When built without CUDA, `gpu_available()` returns false and GPU operations throw std::runtime_error.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "epzero/distance.h"
#include "epzero/hnsw.h"

namespace epzero {

struct GpuDeviceInfo {
  int device_id = 0;
  std::string name;
  std::size_t total_vram_bytes = 0;
  std::size_t free_vram_bytes = 0;
  int sm_major = 0;
  int sm_minor = 0;
  int multiprocessors = 0;
};

// True if Epzero was compiled with CUDA support AND at least one CUDA-capable GPU is usable.
bool gpu_available() noexcept;
int gpu_device_count() noexcept;
GpuDeviceInfo gpu_device_info(int device_id = 0);

// VRAM-resident exact vector search index powered by cuBLAS GEMM (FP32 or FP16 Tensor Cores)
// and a fused CUDA Top-K selection kernel.
class GpuIndex {
 public:
  GpuIndex(std::size_t dim, Metric metric = Metric::L2, bool use_fp16 = false, int device_id = 0);
  ~GpuIndex();

  GpuIndex(const GpuIndex&) = delete;
  GpuIndex& operator=(const GpuIndex&) = delete;
  GpuIndex(GpuIndex&& other) noexcept;
  GpuIndex& operator=(GpuIndex&& other) noexcept;

  // Appends or upserts `n` vectors (n * dim floats) with `labels` (optional: if null, uses consecutive ids).
  // Re-adding an existing label tombstones its previous slot and maps the label to the new slot.
  void add_batch(const std::uint64_t* labels, const float* vectors, std::size_t n);

  // Tombstones `label` so it is excluded from search. Returns true if it was live.
  bool remove(std::uint64_t label);

  // Compacts deleted slots directly on GPU VRAM, reclaiming memory. Returns tombstones removed.
  std::size_t compact();

  // Batch exact top-k search. Writes `n_queries * k` labels and distances (closest first).
  // `allowed_mask` (optional, length == slot_count()): 1 = allowed, 0 = excluded.
  void search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::uint64_t* out_labels,
                    float* out_distances, const std::uint8_t* allowed_mask = nullptr) const;

  // Batch exact top-k search restricted to `allowed_labels[0..allowed_count)`.
  void search_filtered(const float* queries, std::size_t n_queries, std::size_t k, std::uint64_t* out_labels,
                       float* out_distances, const std::uint64_t* allowed_labels, std::size_t allowed_count) const;

  bool contains(std::uint64_t label) const noexcept;
  std::size_t size() const noexcept;          // live vectors
  std::size_t slot_count() const noexcept;    // physical VRAM slots (live + tombstones)
  std::size_t deleted_count() const noexcept; // tombstoned slots awaiting compact()
  std::size_t dim() const noexcept;
  Metric metric() const noexcept;
  bool use_fp16() const noexcept;
  bool use_sq8() const noexcept;
  int device_id() const noexcept;
  std::size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// GPU-resident CAGRA-style warp-cooperative HNSW graph index uploaded from a built CPU HnswIndex.
// Runs 1 CUDA block (128 threads, shared-memory visited table + beam) per query for high-throughput
// batched graph search directly in VRAM.
class GpuHnswIndex {
 public:
  static std::unique_ptr<GpuHnswIndex> from_index(const HnswIndex& cpu_index, bool use_fp16 = true,
                                                  int device_id = 0, bool use_sq8 = false,
                                                  bool rerank_on_gpu = false);
  ~GpuHnswIndex();

  GpuHnswIndex(const GpuHnswIndex&) = delete;
  GpuHnswIndex& operator=(const GpuHnswIndex&) = delete;
  GpuHnswIndex(GpuHnswIndex&& other) noexcept;
  GpuHnswIndex& operator=(GpuHnswIndex&& other) noexcept;

  // Inserts or upserts `n` new vectors directly into the GPU graph, linking each to its nearest
  // neighbors found on GPU (`ef_construction` beam width) and adding reciprocal links.
  void add_batch(const std::uint64_t* labels, const float* vectors, std::size_t n, std::size_t ef_construction = 64);

  // Tombstones `label` on the GPU so future searches never return it (still routes graph traversal).
  bool remove(std::uint64_t label);
  bool contains(std::uint64_t label) const noexcept;

  // Compacts deleted slots out of VRAM, remapping live adjacency lists and updating entry_id.
  // Returns the number of tombstones reclaimed.
  std::size_t compact();

  // Batched GPU graph traversal. Uses shared memory for ef <= 256 and global workspace up to ef <= 1024.
  // Optional `allowed_mask` (length == slot_count()): 1 = allowed, 0 = excluded from top-k results.
  void search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                    std::uint64_t* out_labels, float* out_distances,
                    const std::uint8_t* allowed_mask = nullptr, std::size_t rerank = 0) const;

  // Batched GPU graph traversal restricted to `allowed_labels[0..allowed_count)`.
  void search_filtered(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                       std::uint64_t* out_labels, float* out_distances,
                       const std::uint64_t* allowed_labels, std::size_t allowed_count,
                       std::size_t rerank = 0) const;

  std::size_t size() const noexcept;          // live vectors
  std::size_t slot_count() const noexcept;    // physical graph slots
  std::size_t deleted_count() const noexcept; // tombstoned slots
  std::size_t dim() const noexcept;
  Metric metric() const noexcept;
  bool use_fp16() const noexcept;
  bool use_sq8() const noexcept;
  bool rerank_on_gpu() const noexcept;
  int device_id() const noexcept;
  std::size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  explicit GpuHnswIndex(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Multi-GPU sharded exact search index: balances vectors across multiple CUDA devices, runs
// search_batch / search_filtered in parallel across devices, and k-way merges exact top-k.
class MultiGpuIndex {
 public:
  MultiGpuIndex(std::size_t dim, Metric metric = Metric::L2, bool use_fp16 = false,
                std::vector<int> device_ids = {});
  ~MultiGpuIndex();

  MultiGpuIndex(const MultiGpuIndex&) = delete;
  MultiGpuIndex& operator=(const MultiGpuIndex&) = delete;
  MultiGpuIndex(MultiGpuIndex&& other) noexcept;
  MultiGpuIndex& operator=(MultiGpuIndex&& other) noexcept;

  void add_batch(const std::uint64_t* labels, const float* vectors, std::size_t n);
  bool remove(std::uint64_t label);
  std::size_t compact();
  void search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::uint64_t* out_labels,
                    float* out_distances) const;
  void search_filtered(const float* queries, std::size_t n_queries, std::size_t k, std::uint64_t* out_labels,
                       float* out_distances, const std::uint64_t* allowed_labels, std::size_t allowed_count) const;

  bool contains(std::uint64_t label) const noexcept;
  std::size_t size() const noexcept;
  std::size_t deleted_count() const noexcept;
  std::size_t dim() const noexcept;
  Metric metric() const noexcept;
  bool use_fp16() const noexcept;
  std::vector<int> device_ids() const;
  std::size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Multi-GPU sharded HNSW graph index: distributes graph shards across CUDA devices (with optional
// FP16 2x or SQ8 4x VRAM compression), fans out search_batch/search_filtered in parallel, and
// k-way merges top-k results.
class MultiGpuHnswIndex {
 public:
  static std::unique_ptr<MultiGpuHnswIndex> from_index(const HnswIndex& cpu_index, bool use_fp16 = true,
                                                       std::vector<int> device_ids = {}, bool use_sq8 = false,
                                                       bool rerank_on_gpu = false);
  ~MultiGpuHnswIndex();

  MultiGpuHnswIndex(const MultiGpuHnswIndex&) = delete;
  MultiGpuHnswIndex& operator=(const MultiGpuHnswIndex&) = delete;
  MultiGpuHnswIndex(MultiGpuHnswIndex&& other) noexcept;
  MultiGpuHnswIndex& operator=(MultiGpuHnswIndex&& other) noexcept;

  void add_batch(const std::uint64_t* labels, const float* vectors, std::size_t n, std::size_t ef_construction = 64);
  bool remove(std::uint64_t label);
  std::size_t compact();
  void search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                    std::uint64_t* out_labels, float* out_distances, std::size_t rerank = 0) const;
  void search_filtered(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                       std::uint64_t* out_labels, float* out_distances, const std::uint64_t* allowed_labels,
                       std::size_t allowed_count, std::size_t rerank = 0) const;

  bool contains(std::uint64_t label) const noexcept;
  std::size_t size() const noexcept;
  std::size_t deleted_count() const noexcept;
  std::size_t dim() const noexcept;
  Metric metric() const noexcept;
  bool use_fp16() const noexcept;
  bool use_sq8() const noexcept;
  bool rerank_on_gpu() const noexcept;
  std::vector<int> device_ids() const;
  std::size_t vram_bytes() const noexcept;

 private:
  struct Impl;
  explicit MultiGpuHnswIndex(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// GPU linear algebra & exact kNN helpers (return false if CUDA unavailable or call fails, so callers
// can cleanly fall back to CPU without throwing).
bool gpu_matmul(const float* a, const float* b, float* c, std::size_t m, std::size_t k, std::size_t n,
                bool trans_a = false, bool trans_b = false, int device_id = 0) noexcept;

// Computes row-major gram = X^T * X (dim x dim) for row-major X (n x dim).
bool gpu_gram_xtx(const float* x, std::size_t n, std::size_t dim, float* out_gram, int device_id = 0) noexcept;

// Exact top-k indices [0..n_base) and distances for `n_queries` queries against `n_base` vectors.
bool gpu_exact_knn(const float* base, std::size_t n_base, const float* queries, std::size_t n_queries,
                   std::size_t dim, Metric metric, std::size_t k, std::uint32_t* out_indices, float* out_distances,
                   bool use_fp16 = false, int device_id = 0) noexcept;

}  // namespace epzero
