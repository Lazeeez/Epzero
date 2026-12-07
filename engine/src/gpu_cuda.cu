#include "epzero/gpu.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace epzero {
namespace {

inline void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error (") + what + "): " + cudaGetErrorString(err));
  }
}

inline void cublas_check(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLAS error (") + what + "): status " + std::to_string(static_cast<int>(st)));
  }
}

struct DeviceGuard {
  int prev = 0;
  bool changed = false;
  explicit DeviceGuard(int dev) {
    if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
      cuda_check(cudaSetDevice(dev), "cudaSetDevice");
      changed = true;
    } else if (prev != dev) {
      cuda_check(cudaSetDevice(dev), "cudaSetDevice");
    }
  }
  ~DeviceGuard() {
    if (changed) cudaSetDevice(prev);
  }
};

// Normalize (if cosine), compute squared norms (for L2), and optionally cast to FP16.
__global__ void prepare_vectors_kernel(const float* __restrict__ in, float* __restrict__ out_f32,
                                       __half* __restrict__ out_f16, float* __restrict__ out_norms,
                                       std::size_t n, std::size_t dim, bool normalize, bool to_fp16) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= n) return;
  const float* src = in + row * dim;

  // Block-level reduction for squared L2 norm.
  float sum = 0.0f;
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = src[i];
    sum += v * v;
  }
  // Warp reduce.
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  }
  __shared__ float warp_sums[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < (blockDim.x + 31) / 32) ? warp_sums[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) warp_sums[0] = v;
  }
  __syncthreads();

  const float norm_sq = warp_sums[0];
  const float inv = (normalize && norm_sq > 0.0f) ? rsqrtf(norm_sq) : 1.0f;
  if (threadIdx.x == 0 && out_norms != nullptr) {
    out_norms[row] = normalize ? (norm_sq > 0.0f ? 1.0f : 0.0f) : norm_sq;
  }

  if (to_fp16) {
    __half* dst = out_f16 + row * dim;
    for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
      dst[i] = __float2half_rn(src[i] * inv);
    }
  } else {
    float* dst = out_f32 + row * dim;
    for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
      dst[i] = src[i] * inv;
    }
  }
}

// Convert GEMM inner-product matrix S (B x N) into metric distances in place and apply filter mask.
__global__ void transform_distances_kernel(float* __restrict__ scores, const float* __restrict__ q_norms,
                                           const float* __restrict__ x_norms, const std::uint8_t* __restrict__ mask,
                                           std::size_t b, std::size_t n, bool is_l2) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = b * n;
  if (idx >= total) return;
  const std::size_t qi = idx / n;
  const std::size_t xi = idx - qi * n;
  if (mask != nullptr && mask[xi] == 0) {
    scores[idx] = CUDART_INF_F;
    return;
  }
  const float dot = scores[idx];
  if (is_l2) {
    float d = q_norms[qi] + x_norms[xi] - 2.0f * dot;
    scores[idx] = d > 0.0f ? d : 0.0f;
  } else {
    scores[idx] = 1.0f - dot;
  }
}

// Block-cooperative Top-K selection per query row (1 block = 256 threads per query).
// Handles k <= 256 directly in shared memory with zero extra global memory.
__global__ void row_topk_kernel(const float* __restrict__ dists, const std::uint64_t* __restrict__ labels,
                                std::size_t b, std::size_t n, std::size_t k, std::uint64_t* __restrict__ out_labels,
                                float* __restrict__ out_dists, bool return_raw_index) {
  const std::size_t qi = static_cast<std::size_t>(blockIdx.x);
  if (qi >= b) return;
  const float* row = dists + qi * n;

  // Iterative warp/block min-reduction for small k (super fast when k <= 64 and clean for k <= 256).
  // Each thread tracks a local top-4 cache or participates in cooperative reduction.
  __shared__ float s_dist[256];
  __shared__ std::uint32_t s_idx[256];
  __shared__ std::uint32_t chosen_idx[256];
  __shared__ float chosen_dist[256];

  const std::size_t take = (k < n) ? k : n;

  for (std::size_t step = 0; step < take; ++step) {
    float best_d = CUDART_INF_F;
    std::uint32_t best_i = 0xffffffffu;

    for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
      const float d = row[i];
      if (d < best_d) {
        // Check if already chosen.
        bool used = false;
        for (std::size_t prev = 0; prev < step; ++prev) {
          if (chosen_idx[prev] == static_cast<std::uint32_t>(i)) {
            used = true;
            break;
          }
        }
        if (!used) {
          best_d = d;
          best_i = static_cast<std::uint32_t>(i);
        }
      }
    }
    s_dist[threadIdx.x] = best_d;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        const float od = s_dist[threadIdx.x + stride];
        const std::uint32_t oi = s_idx[threadIdx.x + stride];
        if (od < s_dist[threadIdx.x] || (od == s_dist[threadIdx.x] && oi < s_idx[threadIdx.x])) {
          s_dist[threadIdx.x] = od;
          s_idx[threadIdx.x] = oi;
        }
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      chosen_idx[step] = s_idx[0];
      chosen_dist[step] = s_dist[0];
    }
    __syncthreads();
  }

  for (std::size_t i = threadIdx.x; i < k; i += blockDim.x) {
    if (i < take && chosen_idx[i] != 0xffffffffu && isfinite(chosen_dist[i])) {
      const std::uint32_t slot = chosen_idx[i];
      out_labels[qi * k + i] = return_raw_index ? static_cast<std::uint64_t>(slot) : labels[slot];
      out_dists[qi * k + i] = chosen_dist[i];
    } else {
      out_labels[qi * k + i] = ~std::uint64_t{0};
      out_dists[qi * k + i] = CUDART_INF_F;
    }
  }
}

// ---------------------------------------------------------------------------------------------
// CAGRA-style Warp-Cooperative GPU HNSW Layer-0 Traversal Kernel
// ---------------------------------------------------------------------------------------------
// 1 block of 128 threads (4 warps) per query.
// Shared-memory open-addressing visited set (2048 slots) + shared-memory sorted beam (cap = 256).
// Each of the 4 warps scores one neighbor in parallel using 32-lane warp shuffle reduction.

constexpr int kGpuHnswThreads = 128;
constexpr int kGpuHnswWarps = kGpuHnswThreads / 32;
constexpr int kGpuHnswMaxEf = 256;
constexpr int kGpuVisitedSize = 2048;  // power of 2
constexpr std::uint32_t kEmptyHash = 0xffffffffu;

__device__ inline bool visited_insert(std::uint32_t* table, std::uint32_t id) {
  std::uint32_t h = (id * 2654435761u) & (kGpuVisitedSize - 1);
  for (int probe = 0; probe < 64; ++probe) {
    const std::uint32_t prev = atomicCAS(&table[h], kEmptyHash, id);
    if (prev == kEmptyHash) return true;   // newly inserted
    if (prev == id) return false;          // already visited
    h = (h + 1) & (kGpuVisitedSize - 1);
  }
  return false;  // table saturated; treat as visited to keep traversal bounded
}

__device__ inline float warp_distance_f32(const float* __restrict__ q, const float* __restrict__ v,
                                          std::size_t dim, bool is_l2, int lane) {
  float acc = 0.0f;
  if (is_l2) {
    for (std::size_t i = static_cast<std::size_t>(lane); i < dim; i += 32) {
      const float d = q[i] - v[i];
      acc += d * d;
    }
  } else {
    for (std::size_t i = static_cast<std::size_t>(lane); i < dim; i += 32) {
      acc += q[i] * v[i];
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, offset);
  }
  return is_l2 ? acc : (1.0f - acc);
}

__device__ inline float warp_distance_f16(const float* __restrict__ q, const __half* __restrict__ v,
                                          std::size_t dim, bool is_l2, int lane) {
  float acc = 0.0f;
  if (is_l2) {
    for (std::size_t i = static_cast<std::size_t>(lane); i < dim; i += 32) {
      const float d = q[i] - __half2float(v[i]);
      acc += d * d;
    }
  } else {
    for (std::size_t i = static_cast<std::size_t>(lane); i < dim; i += 32) {
      acc += q[i] * __half2float(v[i]);
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, offset);
  }
  return is_l2 ? acc : (1.0f - acc);
}

__global__ void cagra_hnsw_search_kernel(const float* __restrict__ queries, std::size_t n_queries,
                                         const float* __restrict__ vecs_f32, const __half* __restrict__ vecs_f16,
                                         const std::uint32_t* __restrict__ links0, std::size_t link_stride,
                                         const std::uint64_t* __restrict__ labels,
                                         const std::uint8_t* __restrict__ deleted, std::uint32_t entry_id,
                                         std::size_t dim, bool is_l2, bool use_fp16, std::size_t k, std::size_t ef,
                                         std::uint64_t* __restrict__ out_labels, float* __restrict__ out_dists) {
  const std::size_t qi = static_cast<std::size_t>(blockIdx.x);
  if (qi >= n_queries) return;

  __shared__ std::uint32_t visited[kGpuVisitedSize];
  __shared__ float beam_dist[kGpuHnswMaxEf];
  __shared__ std::uint32_t beam_id[kGpuHnswMaxEf];
  __shared__ std::uint8_t beam_exp[kGpuHnswMaxEf];
  __shared__ int beam_size;
  __shared__ int cur_slot;
  __shared__ std::uint32_t cand_ids[128];
  __shared__ float cand_dists[128];
  __shared__ int cand_count;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int i = tid; i < kGpuVisitedSize; i += kGpuHnswThreads) {
    visited[i] = kEmptyHash;
  }
  __syncthreads();

  const float* q = queries + qi * dim;

  // Score entry point on warp 0.
  if (warp == 0) {
    const float d0 = use_fp16 ? warp_distance_f16(q, vecs_f16 + static_cast<std::size_t>(entry_id) * dim, dim, is_l2, lane)
                              : warp_distance_f32(q, vecs_f32 + static_cast<std::size_t>(entry_id) * dim, dim, is_l2, lane);
    if (lane == 0) {
      visited_insert(visited, entry_id);
      beam_dist[0] = d0;
      beam_id[0] = entry_id;
      beam_exp[0] = 0;
      beam_size = 1;
    }
  }
  __syncthreads();

  const int ef_cap = static_cast<int>(ef);
  constexpr int kMaxSteps = 512;

  for (int iter = 0; iter < kMaxSteps; ++iter) {
    if (tid == 0) {
      int pick = -1;
      for (int i = 0; i < beam_size; ++i) {
        if (beam_exp[i] == 0) {
          pick = i;
          beam_exp[i] = 1;
          break;
        }
      }
      cur_slot = pick;
      cand_count = 0;
    }
    __syncthreads();

    if (cur_slot < 0) break;

    const std::uint32_t cur_node = beam_id[cur_slot];
    const std::uint32_t* adj = links0 + static_cast<std::size_t>(cur_node) * link_stride;
    const std::uint32_t deg = adj[0];

    // Gather unvisited neighbors in parallel across threads.
    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < deg; j += kGpuHnswThreads) {
      const std::uint32_t nb = adj[1 + j];
      if (visited_insert(visited, nb)) {
        const int pos = atomicAdd(&cand_count, 1);
        if (pos < 128) cand_ids[pos] = nb;
      }
    }
    __syncthreads();

    const int nc = cand_count < 128 ? cand_count : 128;

    // Score gathered neighbors cooperatively: 4 warps process 4 neighbors simultaneously.
    for (int j = warp; j < nc; j += kGpuHnswWarps) {
      const std::uint32_t nb = cand_ids[j];
      const float d = use_fp16 ? warp_distance_f16(q, vecs_f16 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane)
                               : warp_distance_f32(q, vecs_f32 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane);
      if (lane == 0) cand_dists[j] = d;
    }
    __syncthreads();

    // Thread 0 inserts scored neighbors into the sorted shared-memory beam.
    if (tid == 0) {
      for (int j = 0; j < nc; ++j) {
        const float d = cand_dists[j];
        const std::uint32_t nb = cand_ids[j];
        if (beam_size >= ef_cap && d >= beam_dist[beam_size - 1]) continue;
        int pos = beam_size < ef_cap ? beam_size : (ef_cap - 1);
        if (beam_size < ef_cap) ++beam_size;
        while (pos > 0 && d < beam_dist[pos - 1]) {
          beam_dist[pos] = beam_dist[pos - 1];
          beam_id[pos] = beam_id[pos - 1];
          beam_exp[pos] = beam_exp[pos - 1];
          --pos;
        }
        beam_dist[pos] = d;
        beam_id[pos] = nb;
        beam_exp[pos] = 0;
      }
    }
    __syncthreads();
  }

  // Write top-k live results back to global memory.
  if (tid == 0) {
    std::size_t written = 0;
    for (int i = 0; i < beam_size && written < k; ++i) {
      const std::uint32_t id = beam_id[i];
      if (deleted[id] != 0) continue;
      out_labels[qi * k + written] = labels[id];
      out_dists[qi * k + written] = beam_dist[i];
      ++written;
    }
    for (; written < k; ++written) {
      out_labels[qi * k + written] = ~std::uint64_t{0};
      out_dists[qi * k + written] = CUDART_INF_F;
    }
  }
}

}  // namespace

bool gpu_available() noexcept {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

int gpu_device_count() noexcept {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

GpuDeviceInfo gpu_device_info(int device_id) {
  const int count = gpu_device_count();
  if (device_id < 0 || device_id >= count) {
    throw std::invalid_argument("invalid CUDA device id: " + std::to_string(device_id));
  }
  DeviceGuard guard(device_id);
  cudaDeviceProp prop{};
  cuda_check(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");
  std::size_t free_b = 0, total_b = 0;
  cuda_check(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  GpuDeviceInfo info;
  info.device_id = device_id;
  info.name = prop.name;
  info.total_vram_bytes = total_b;
  info.free_vram_bytes = free_b;
  info.sm_major = prop.major;
  info.sm_minor = prop.minor;
  info.multiprocessors = prop.multiProcessorCount;
  return info;
}

// ---------------------------------------------------------------------------------------------
// GpuIndex
// ---------------------------------------------------------------------------------------------

struct GpuIndex::Impl {
  std::size_t dim = 0;
  Metric metric = Metric::L2;
  bool use_fp16 = false;
  int device_id = 0;
  std::size_t count = 0;
  std::size_t capacity = 0;

  cublasHandle_t cublas = nullptr;
  float* d_vecs_f32 = nullptr;
  __half* d_vecs_f16 = nullptr;
  float* d_norms = nullptr;
  std::uint64_t* d_labels = nullptr;

  Impl(std::size_t d, Metric m, bool fp16, int dev) : dim(d), metric(m), use_fp16(fp16), device_id(dev) {
    if (d == 0) throw std::invalid_argument("GpuIndex dim must be > 0");
    if (!gpu_available()) throw std::runtime_error("no CUDA GPU available");
    DeviceGuard guard(device_id);
    cublas_check(cublasCreate(&cublas), "cublasCreate");
    if (use_fp16) {
      cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);
    }
  }

  ~Impl() {
    DeviceGuard guard(device_id);
    if (d_vecs_f32) cudaFree(d_vecs_f32);
    if (d_vecs_f16) cudaFree(d_vecs_f16);
    if (d_norms) cudaFree(d_norms);
    if (d_labels) cudaFree(d_labels);
    if (cublas) cublasDestroy(cublas);
  }

  void ensure_capacity(std::size_t need) {
    if (need <= capacity) return;
    const std::size_t new_cap = std::max(need, std::max<std::size_t>(1024, capacity * 2));
    const std::size_t elem_bytes = use_fp16 ? sizeof(__half) : sizeof(float);

    void* new_vecs = nullptr;
    float* new_norms = nullptr;
    std::uint64_t* new_labels = nullptr;

    cuda_check(cudaMalloc(&new_vecs, new_cap * dim * elem_bytes), "cudaMalloc vecs");
    cuda_check(cudaMalloc(&new_norms, new_cap * sizeof(float)), "cudaMalloc norms");
    cuda_check(cudaMalloc(&new_labels, new_cap * sizeof(std::uint64_t)), "cudaMalloc labels");

    if (count > 0) {
      const void* old_vecs = use_fp16 ? static_cast<const void*>(d_vecs_f16) : static_cast<const void*>(d_vecs_f32);
      cuda_check(cudaMemcpy(new_vecs, old_vecs, count * dim * elem_bytes, cudaMemcpyDeviceToDevice), "copy vecs");
      cuda_check(cudaMemcpy(new_norms, d_norms, count * sizeof(float), cudaMemcpyDeviceToDevice), "copy norms");
      cuda_check(cudaMemcpy(new_labels, d_labels, count * sizeof(std::uint64_t), cudaMemcpyDeviceToDevice), "copy labels");
    }

    if (d_vecs_f32) cudaFree(d_vecs_f32);
    if (d_vecs_f16) cudaFree(d_vecs_f16);
    if (d_norms) cudaFree(d_norms);
    if (d_labels) cudaFree(d_labels);

    if (use_fp16) {
      d_vecs_f16 = static_cast<__half*>(new_vecs);
      d_vecs_f32 = nullptr;
    } else {
      d_vecs_f32 = static_cast<float*>(new_vecs);
      d_vecs_f16 = nullptr;
    }
    d_norms = new_norms;
    d_labels = new_labels;
    capacity = new_cap;
  }
};

GpuIndex::GpuIndex(std::size_t dim, Metric metric, bool use_fp16, int device_id)
    : impl_(std::make_unique<Impl>(dim, metric, use_fp16, device_id)) {}
GpuIndex::~GpuIndex() = default;
GpuIndex::GpuIndex(GpuIndex&&) noexcept = default;
GpuIndex& GpuIndex::operator=(GpuIndex&&) noexcept = default;

void GpuIndex::add_batch(const std::uint64_t* labels, const float* vectors, std::size_t n) {
  if (n == 0) return;
  if (vectors == nullptr) throw std::invalid_argument("GpuIndex::add_batch vectors must be non-null");
  DeviceGuard guard(impl_->device_id);
  impl_->ensure_capacity(impl_->count + n);

  std::vector<std::uint64_t> default_labels;
  const std::uint64_t* lbl_ptr = labels;
  if (lbl_ptr == nullptr) {
    default_labels.resize(n);
    for (std::size_t i = 0; i < n; ++i) default_labels[i] = impl_->count + i;
    lbl_ptr = default_labels.data();
  }
  cuda_check(cudaMemcpy(impl_->d_labels + impl_->count, lbl_ptr, n * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
             "upload labels");

  float* d_tmp = nullptr;
  cuda_check(cudaMalloc(&d_tmp, n * impl_->dim * sizeof(float)), "cudaMalloc tmp upload");
  cuda_check(cudaMemcpy(d_tmp, vectors, n * impl_->dim * sizeof(float), cudaMemcpyHostToDevice), "upload vecs");

  const int threads = 256;
  prepare_vectors_kernel<<<static_cast<unsigned int>(n), threads>>>(
      d_tmp,
      impl_->use_fp16 ? nullptr : (impl_->d_vecs_f32 + impl_->count * impl_->dim),
      impl_->use_fp16 ? (impl_->d_vecs_f16 + impl_->count * impl_->dim) : nullptr,
      impl_->d_norms + impl_->count, n, impl_->dim, impl_->metric == Metric::Cosine, impl_->use_fp16);
  cuda_check(cudaGetLastError(), "prepare_vectors_kernel");
  cuda_check(cudaDeviceSynchronize(), "sync add_batch");
  cudaFree(d_tmp);
  impl_->count += n;
}

void GpuIndex::search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::uint64_t* out_labels,
                            float* out_distances, const std::uint8_t* allowed_mask) const {
  if (n_queries == 0 || k == 0) return;
  if (impl_->count == 0) {
    std::fill_n(out_labels, n_queries * k, std::numeric_limits<std::uint64_t>::max());
    std::fill_n(out_distances, n_queries * k, std::numeric_limits<float>::infinity());
    return;
  }
  if (k > 256) throw std::invalid_argument("GpuIndex::search_batch supports k <= 256");

  DeviceGuard guard(impl_->device_id);
  const std::size_t n = impl_->count;
  const std::size_t dim = impl_->dim;

  std::uint8_t* d_mask = nullptr;
  if (allowed_mask != nullptr) {
    cuda_check(cudaMalloc(&d_mask, n), "cudaMalloc mask");
    cuda_check(cudaMemcpy(d_mask, allowed_mask, n, cudaMemcpyHostToDevice), "upload mask");
  }

  std::size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  const std::size_t budget = free_b > (128ull << 20) ? (free_b / 2) : (64ull << 20);
  const std::size_t row_bytes = n * sizeof(float) + dim * sizeof(float) * 2 + 64;
  const std::size_t max_chunk = std::clamp<std::size_t>(budget / std::max<std::size_t>(row_bytes, 1), 1, 512);
  const std::size_t chunk_b = std::min(n_queries, max_chunk);

  float* d_q_raw = nullptr;
  float* d_q_f32 = nullptr;
  __half* d_q_f16 = nullptr;
  float* d_q_norms = nullptr;
  float* d_scores = nullptr;
  std::uint64_t* d_out_lbl = nullptr;
  float* d_out_dist = nullptr;

  cuda_check(cudaMalloc(&d_q_raw, chunk_b * dim * sizeof(float)), "malloc q_raw");
  if (impl_->use_fp16) {
    cuda_check(cudaMalloc(&d_q_f16, chunk_b * dim * sizeof(__half)), "malloc q_f16");
  } else {
    cuda_check(cudaMalloc(&d_q_f32, chunk_b * dim * sizeof(float)), "malloc q_f32");
  }
  cuda_check(cudaMalloc(&d_q_norms, chunk_b * sizeof(float)), "malloc q_norms");
  cuda_check(cudaMalloc(&d_scores, chunk_b * n * sizeof(float)), "malloc scores");
  cuda_check(cudaMalloc(&d_out_lbl, chunk_b * k * sizeof(std::uint64_t)), "malloc out_lbl");
  cuda_check(cudaMalloc(&d_out_dist, chunk_b * k * sizeof(float)), "malloc out_dist");

  const float alpha = 1.0f;
  const float beta = 0.0f;

  for (std::size_t q0 = 0; q0 < n_queries; q0 += chunk_b) {
    const std::size_t cur_b = std::min(chunk_b, n_queries - q0);
    cuda_check(cudaMemcpy(d_q_raw, queries + q0 * dim, cur_b * dim * sizeof(float), cudaMemcpyHostToDevice),
               "upload queries");

    prepare_vectors_kernel<<<static_cast<unsigned int>(cur_b), 256>>>(
        d_q_raw, d_q_f32, d_q_f16, d_q_norms, cur_b, dim, impl_->metric == Metric::Cosine, impl_->use_fp16);
    cuda_check(cudaGetLastError(), "prepare queries");

    if (impl_->use_fp16) {
      cublas_check(cublasGemmEx(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(cur_b),
                                static_cast<int>(dim), &alpha, impl_->d_vecs_f16, CUDA_R_16F, static_cast<int>(dim),
                                d_q_f16, CUDA_R_16F, static_cast<int>(dim), &beta, d_scores, CUDA_R_32F,
                                static_cast<int>(n), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                   "cublasGemmEx fp16");
    } else {
      cublas_check(cublasSgemm(impl_->cublas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(cur_b),
                               static_cast<int>(dim), &alpha, impl_->d_vecs_f32, static_cast<int>(dim), d_q_f32,
                               static_cast<int>(dim), &beta, d_scores, static_cast<int>(n)),
                   "cublasSgemm fp32");
    }

    const std::size_t total = cur_b * n;
    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
    transform_distances_kernel<<<blocks, 256>>>(d_scores, d_q_norms, impl_->d_norms, d_mask, cur_b, n,
                                                impl_->metric == Metric::L2);
    cuda_check(cudaGetLastError(), "transform_distances_kernel");

    row_topk_kernel<<<static_cast<unsigned int>(cur_b), 256>>>(d_scores, impl_->d_labels, cur_b, n, k, d_out_lbl,
                                                               d_out_dist, false);
    cuda_check(cudaGetLastError(), "row_topk_kernel");

    cuda_check(cudaMemcpy(out_labels + q0 * k, d_out_lbl, cur_b * k * sizeof(std::uint64_t), cudaMemcpyDeviceToHost),
               "download labels");
    cuda_check(cudaMemcpy(out_distances + q0 * k, d_out_dist, cur_b * k * sizeof(float), cudaMemcpyDeviceToHost),
               "download dists");
  }

  if (d_mask) cudaFree(d_mask);
  cudaFree(d_q_raw);
  if (d_q_f32) cudaFree(d_q_f32);
  if (d_q_f16) cudaFree(d_q_f16);
  cudaFree(d_q_norms);
  cudaFree(d_scores);
  cudaFree(d_out_lbl);
  cudaFree(d_out_dist);
}

std::size_t GpuIndex::size() const noexcept { return impl_->count; }
std::size_t GpuIndex::dim() const noexcept { return impl_->dim; }
Metric GpuIndex::metric() const noexcept { return impl_->metric; }
bool GpuIndex::use_fp16() const noexcept { return impl_->use_fp16; }
int GpuIndex::device_id() const noexcept { return impl_->device_id; }
std::size_t GpuIndex::vram_bytes() const noexcept {
  const std::size_t elem_b = impl_->use_fp16 ? sizeof(__half) : sizeof(float);
  return impl_->capacity * (impl_->dim * elem_b + sizeof(float) + sizeof(std::uint64_t));
}

// ---------------------------------------------------------------------------------------------
// GpuHnswIndex (CAGRA-style GPU HNSW)
// ---------------------------------------------------------------------------------------------

struct GpuHnswIndex::Impl {
  std::size_t n = 0;
  std::size_t dim = 0;
  Metric metric = Metric::L2;
  bool use_fp16 = true;
  int device_id = 0;
  std::size_t link_stride = 0;
  std::uint32_t entry_id = 0;

  float* d_vecs_f32 = nullptr;
  __half* d_vecs_f16 = nullptr;
  std::uint32_t* d_links0 = nullptr;
  std::uint64_t* d_labels = nullptr;
  std::uint8_t* d_deleted = nullptr;

  ~Impl() {
    DeviceGuard guard(device_id);
    if (d_vecs_f32) cudaFree(d_vecs_f32);
    if (d_vecs_f16) cudaFree(d_vecs_f16);
    if (d_links0) cudaFree(d_links0);
    if (d_labels) cudaFree(d_labels);
    if (d_deleted) cudaFree(d_deleted);
  }
};

GpuHnswIndex::GpuHnswIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuHnswIndex::~GpuHnswIndex() = default;
GpuHnswIndex::GpuHnswIndex(GpuHnswIndex&&) noexcept = default;
GpuHnswIndex& GpuHnswIndex::operator=(GpuHnswIndex&&) noexcept = default;

std::unique_ptr<GpuHnswIndex> GpuHnswIndex::from_index(const HnswIndex& cpu_index, bool use_fp16, int device_id) {
  if (!gpu_available()) throw std::runtime_error("no CUDA GPU available");
  const std::size_t n = cpu_index.size();
  const std::size_t dim = cpu_index.params().dim;
  auto impl = std::make_unique<Impl>();
  impl->n = n;
  impl->dim = dim;
  impl->metric = cpu_index.params().metric;
  impl->use_fp16 = use_fp16;
  impl->device_id = device_id;
  impl->link_stride = 1 + cpu_index.max_links0_;

  const std::uint64_t entry = cpu_index.entry_.load(std::memory_order_acquire);
  if (n == 0 || entry == HnswIndex::kEmpty) {
    return std::unique_ptr<GpuHnswIndex>(new GpuHnswIndex(std::move(impl)));
  }
  impl->entry_id = static_cast<std::uint32_t>(entry & 0xffffffffu);

  // Extract contiguous host arrays for vectors, layer-0 links, labels, and deleted flags.
  std::vector<float> host_vecs(n * dim);
  std::vector<std::uint32_t> host_links(n * impl->link_stride, 0);
  std::vector<std::uint64_t> host_labels(n);
  std::vector<std::uint8_t> host_deleted(n, 0);
  std::vector<float> scratch;

  for (std::size_t id = 0; id < n; ++id) {
    const auto uid = static_cast<HnswIndex::id_t>(id);
    if (cpu_index.has_full_vectors()) {
      std::memcpy(host_vecs.data() + id * dim, cpu_index.full_floats(uid, scratch), dim * sizeof(float));
    } else {
      cpu_index.decode(uid, host_vecs.data() + id * dim);
    }
    const HnswIndex::id_t* l0 = cpu_index.links_of(uid, 0);
    const std::uint32_t deg = l0[0];
    host_links[id * impl->link_stride] = deg;
    if (deg > 0) {
      std::memcpy(host_links.data() + id * impl->link_stride + 1, l0 + 1, deg * sizeof(std::uint32_t));
    }
    host_labels[id] = cpu_index.labels_[id];
    host_deleted[id] = cpu_index.is_deleted(uid) ? 1 : 0;
  }

  DeviceGuard guard(device_id);
  float* d_tmp = nullptr;
  cuda_check(cudaMalloc(&d_tmp, n * dim * sizeof(float)), "malloc tmp hnsw vecs");
  cuda_check(cudaMemcpy(d_tmp, host_vecs.data(), n * dim * sizeof(float), cudaMemcpyHostToDevice), "upload hnsw vecs");

  if (use_fp16) {
    cuda_check(cudaMalloc(&impl->d_vecs_f16, n * dim * sizeof(__half)), "malloc hnsw vecs f16");
    prepare_vectors_kernel<<<static_cast<unsigned int>(n), 256>>>(d_tmp, nullptr, impl->d_vecs_f16, nullptr, n, dim,
                                                                  false, true);
    cuda_check(cudaGetLastError(), "convert hnsw f16");
    cuda_check(cudaDeviceSynchronize(), "sync hnsw f16");
    cudaFree(d_tmp);
  } else {
    impl->d_vecs_f32 = d_tmp;
  }

  cuda_check(cudaMalloc(&impl->d_links0, host_links.size() * sizeof(std::uint32_t)), "malloc hnsw links");
  cuda_check(cudaMemcpy(impl->d_links0, host_links.data(), host_links.size() * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice),
             "upload hnsw links");
  cuda_check(cudaMalloc(&impl->d_labels, n * sizeof(std::uint64_t)), "malloc hnsw labels");
  cuda_check(cudaMemcpy(impl->d_labels, host_labels.data(), n * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
             "upload hnsw labels");
  cuda_check(cudaMalloc(&impl->d_deleted, n), "malloc hnsw deleted");
  cuda_check(cudaMemcpy(impl->d_deleted, host_deleted.data(), n, cudaMemcpyHostToDevice), "upload hnsw deleted");

  return std::unique_ptr<GpuHnswIndex>(new GpuHnswIndex(std::move(impl)));
}

void GpuHnswIndex::search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                                std::uint64_t* out_labels, float* out_distances) const {
  if (n_queries == 0 || k == 0) return;
  if (impl_->n == 0) {
    std::fill_n(out_labels, n_queries * k, std::numeric_limits<std::uint64_t>::max());
    std::fill_n(out_distances, n_queries * k, std::numeric_limits<float>::infinity());
    return;
  }
  const std::size_t clamped_ef = std::clamp<std::size_t>(std::max(ef, k), 1, kGpuHnswMaxEf);
  DeviceGuard guard(impl_->device_id);

  float* d_q_raw = nullptr;
  float* d_q = nullptr;
  std::uint64_t* d_out_lbl = nullptr;
  float* d_out_dist = nullptr;

  cuda_check(cudaMalloc(&d_q_raw, n_queries * impl_->dim * sizeof(float)), "malloc gpu hnsw q_raw");
  cuda_check(cudaMemcpy(d_q_raw, queries, n_queries * impl_->dim * sizeof(float), cudaMemcpyHostToDevice),
             "upload gpu hnsw q");
  if (impl_->metric == Metric::Cosine) {
    cuda_check(cudaMalloc(&d_q, n_queries * impl_->dim * sizeof(float)), "malloc gpu hnsw q_norm");
    prepare_vectors_kernel<<<static_cast<unsigned int>(n_queries), 256>>>(d_q_raw, d_q, nullptr, nullptr, n_queries,
                                                                          impl_->dim, true, false);
    cuda_check(cudaGetLastError(), "normalize gpu hnsw q");
  } else {
    d_q = d_q_raw;
  }
  cuda_check(cudaMalloc(&d_out_lbl, n_queries * k * sizeof(std::uint64_t)), "malloc gpu hnsw out_lbl");
  cuda_check(cudaMalloc(&d_out_dist, n_queries * k * sizeof(float)), "malloc gpu hnsw out_dist");

  cagra_hnsw_search_kernel<<<static_cast<unsigned int>(n_queries), kGpuHnswThreads>>>(
      d_q, n_queries, impl_->d_vecs_f32, impl_->d_vecs_f16, impl_->d_links0, impl_->link_stride, impl_->d_labels,
      impl_->d_deleted, impl_->entry_id, impl_->dim, impl_->metric == Metric::L2, impl_->use_fp16, k, clamped_ef,
      d_out_lbl, d_out_dist);
  cuda_check(cudaGetLastError(), "cagra_hnsw_search_kernel");
  cuda_check(cudaDeviceSynchronize(), "sync gpu hnsw search");

  cuda_check(cudaMemcpy(out_labels, d_out_lbl, n_queries * k * sizeof(std::uint64_t), cudaMemcpyDeviceToHost),
             "download gpu hnsw labels");
  cuda_check(cudaMemcpy(out_distances, d_out_dist, n_queries * k * sizeof(float), cudaMemcpyDeviceToHost),
             "download gpu hnsw dists");

  if (d_q != d_q_raw) cudaFree(d_q);
  cudaFree(d_q_raw);
  cudaFree(d_out_lbl);
  cudaFree(d_out_dist);
}

std::size_t GpuHnswIndex::size() const noexcept { return impl_->n; }
std::size_t GpuHnswIndex::dim() const noexcept { return impl_->dim; }
Metric GpuHnswIndex::metric() const noexcept { return impl_->metric; }
bool GpuHnswIndex::use_fp16() const noexcept { return impl_->use_fp16; }
int GpuHnswIndex::device_id() const noexcept { return impl_->device_id; }
std::size_t GpuHnswIndex::vram_bytes() const noexcept {
  const std::size_t elem_b = impl_->use_fp16 ? sizeof(__half) : sizeof(float);
  return impl_->n * (impl_->dim * elem_b + impl_->link_stride * sizeof(std::uint32_t) + sizeof(std::uint64_t) + 1);
}

// ---------------------------------------------------------------------------------------------
// GPU Linear Algebra & Exact kNN Primitives
// ---------------------------------------------------------------------------------------------

bool gpu_matmul(const float* a, const float* b, float* c, std::size_t m, std::size_t k, std::size_t n,
                bool trans_a, bool trans_b, int device_id) noexcept {
  if (!gpu_available() || m == 0 || k == 0 || n == 0 || !a || !b || !c) return false;
  try {
    DeviceGuard guard(device_id);
    cublasHandle_t handle = nullptr;
    cublas_check(cublasCreate(&handle), "cublasCreate matmul");
    const std::size_t a_elems = trans_a ? (k * m) : (m * k);
    const std::size_t b_elems = trans_b ? (n * k) : (k * n);
    float* d_a = nullptr;
    float* d_b = nullptr;
    float* d_c = nullptr;
    cuda_check(cudaMalloc(&d_a, a_elems * sizeof(float)), "malloc A");
    cuda_check(cudaMalloc(&d_b, b_elems * sizeof(float)), "malloc B");
    cuda_check(cudaMalloc(&d_c, m * n * sizeof(float)), "malloc C");
    cuda_check(cudaMemcpy(d_a, a, a_elems * sizeof(float), cudaMemcpyHostToDevice), "copy A");
    cuda_check(cudaMemcpy(d_b, b, b_elems * sizeof(float), cudaMemcpyHostToDevice), "copy B");

    // Row-major C(m x n) = op(A)(m x k) * op(B)(k x n)
    // <=> Col-major C^T(n x m) = op(B)^T(n x k) * op(A)^T(k x m).
    const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int ldb = static_cast<int>(trans_b ? k : n);
    const int lda = static_cast<int>(trans_a ? m : k);
    const float alpha = 1.0f, beta = 0.0f;
    cublas_check(cublasSgemm(handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), &alpha,
                             d_b, ldb, d_a, lda, &beta, d_c, static_cast<int>(n)),
                 "cublasSgemm");
    cuda_check(cudaMemcpy(c, d_c, m * n * sizeof(float), cudaMemcpyDeviceToHost), "copy C");
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cublasDestroy(handle);
    return true;
  } catch (...) {
    return false;
  }
}

bool gpu_gram_xtx(const float* x, std::size_t n, std::size_t dim, float* out_gram, int device_id) noexcept {
  if (!gpu_available() || n == 0 || dim == 0 || !x || !out_gram) return false;
  try {
    DeviceGuard guard(device_id);
    cublasHandle_t handle = nullptr;
    cublas_check(cublasCreate(&handle), "cublasCreate gram");

    const std::size_t chunk_n = std::min<std::size_t>(n, std::max<std::size_t>(1024, (128ull << 20) / (dim * sizeof(float))));
    float* d_chunk = nullptr;
    float* d_gram = nullptr;
    cuda_check(cudaMalloc(&d_chunk, chunk_n * dim * sizeof(float)), "malloc gram chunk");
    cuda_check(cudaMalloc(&d_gram, dim * dim * sizeof(float)), "malloc gram out");
    cuda_check(cudaMemset(d_gram, 0, dim * dim * sizeof(float)), "zero gram");

    const float alpha = 1.0f;
    const float beta = 1.0f;
    for (std::size_t offset = 0; offset < n; offset += chunk_n) {
      const std::size_t cur = std::min(chunk_n, n - offset);
      cuda_check(cudaMemcpy(d_chunk, x + offset * dim, cur * dim * sizeof(float), cudaMemcpyHostToDevice),
                 "copy gram chunk");
      cublas_check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(dim), static_cast<int>(dim),
                               static_cast<int>(cur), &alpha, d_chunk, static_cast<int>(dim), d_chunk,
                               static_cast<int>(dim), &beta, d_gram, static_cast<int>(dim)),
                   "cublasSgemm gram");
    }
    cuda_check(cudaMemcpy(out_gram, d_gram, dim * dim * sizeof(float), cudaMemcpyDeviceToHost), "download gram");
    cudaFree(d_chunk);
    cudaFree(d_gram);
    cublasDestroy(handle);
    return true;
  } catch (...) {
    return false;
  }
}

bool gpu_exact_knn(const float* base, std::size_t n_base, const float* queries, std::size_t n_queries,
                   std::size_t dim, Metric metric, std::size_t k, std::uint32_t* out_indices, float* out_distances,
                   bool use_fp16, int device_id) noexcept {
  if (!gpu_available() || n_base == 0 || n_queries == 0 || dim == 0 || k == 0 || k > 256) return false;
  try {
    GpuIndex idx(dim, metric, use_fp16, device_id);
    idx.add_batch(nullptr, base, n_base);
    std::vector<std::uint64_t> labels(n_queries * k);
    idx.search_batch(queries, n_queries, k, labels.data(), out_distances, nullptr);
    for (std::size_t i = 0; i < n_queries * k; ++i) {
      out_indices[i] = static_cast<std::uint32_t>(labels[i]);
    }
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace epzero
