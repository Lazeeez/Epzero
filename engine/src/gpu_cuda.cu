#include "epzero/gpu.h"
#include "epzero/parallel.h"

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
#include <unordered_map>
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

// Normalize (if cosine) and quantize FP32 rows to per-dimension SQ8 uint8 codes directly in VRAM.
__global__ void prepare_sq8_vectors_kernel(const float* __restrict__ in, std::uint8_t* __restrict__ out_sq8,
                                           const float* __restrict__ sq8_min, const float* __restrict__ sq8_inv_scale,
                                           std::size_t n, std::size_t dim, bool normalize) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= n) return;
  const float* src = in + row * dim;
  float inv = 1.0f;
  if (normalize) {
    float sum = 0.0f;
    for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
      const float v = src[i];
      sum += v * v;
    }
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
      for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
      if (lane == 0) warp_sums[0] = v;
    }
    __syncthreads();
    if (warp_sums[0] > 0.0f) inv = rsqrtf(warp_sums[0]);
  }
  std::uint8_t* dst = out_sq8 + row * dim;
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float q = (src[i] * inv - sq8_min[i]) * sq8_inv_scale[i];
    const int c = __float2int_rn(q);
    dst[i] = static_cast<std::uint8_t>(c < 0 ? 0 : (c > 255 ? 255 : c));
  }
}

__global__ void compact_gather_sq8_kernel(const std::uint8_t* __restrict__ src_sq8,
                                          const std::uint64_t* __restrict__ src_labels,
                                          const std::uint32_t* __restrict__ live_slots,
                                          std::uint8_t* __restrict__ dst_sq8,
                                          std::uint64_t* __restrict__ dst_labels, std::size_t n_live,
                                          std::size_t dim) {
  const std::size_t out_row = static_cast<std::size_t>(blockIdx.x);
  if (out_row >= n_live) return;
  const std::size_t in_row = static_cast<std::size_t>(live_slots[out_row]);
  if (threadIdx.x == 0) dst_labels[out_row] = src_labels[in_row];
  const std::uint8_t* s = src_sq8 + in_row * dim;
  std::uint8_t* d = dst_sq8 + out_row * dim;
  for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) d[i] = s[i];
}

// Convert GEMM inner-product matrix S (B x N) into metric distances in place and apply deleted + filter masks.
__global__ void transform_distances_kernel(float* __restrict__ scores, const float* __restrict__ q_norms,
                                           const float* __restrict__ x_norms, const std::uint8_t* __restrict__ deleted,
                                           const std::uint8_t* __restrict__ mask, std::size_t b, std::size_t n,
                                           bool is_l2) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = b * n;
  if (idx >= total) return;
  const std::size_t qi = idx / n;
  const std::size_t xi = idx - qi * n;
  if ((deleted != nullptr && deleted[xi] != 0) || (mask != nullptr && mask[xi] == 0)) {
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

// Gather live rows directly in VRAM during GpuIndex::compact() with zero PCIe vector round-trip.
__global__ void compact_gather_kernel(const float* __restrict__ src_f32, const __half* __restrict__ src_f16,
                                      const float* __restrict__ src_norms, const std::uint64_t* __restrict__ src_labels,
                                      const std::uint32_t* __restrict__ live_slots, float* __restrict__ dst_f32,
                                      __half* __restrict__ dst_f16, float* __restrict__ dst_norms,
                                      std::uint64_t* __restrict__ dst_labels, std::size_t n_live, std::size_t dim,
                                      bool use_fp16) {
  const std::size_t dst_row = static_cast<std::size_t>(blockIdx.x);
  if (dst_row >= n_live) return;
  const std::size_t src_row = static_cast<std::size_t>(live_slots[dst_row]);
  if (threadIdx.x == 0) {
    if (dst_norms != nullptr && src_norms != nullptr) dst_norms[dst_row] = src_norms[src_row];
    dst_labels[dst_row] = src_labels[src_row];
  }
  if (use_fp16) {
    const __half* s = src_f16 + src_row * dim;
    __half* d = dst_f16 + dst_row * dim;
    for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) d[i] = s[i];
  } else {
    const float* s = src_f32 + src_row * dim;
    float* d = dst_f32 + dst_row * dim;
    for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) d[i] = s[i];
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
constexpr int kGpuHnswLargeMaxEf = 1024;
constexpr int kGpuVisitedSize = 2048;       // power of 2 (shared-memory path)
constexpr int kGpuLargeVisitedSize = 8192;  // power of 2 (global-memory large-ef path)
constexpr std::uint32_t kEmptyHash = 0xffffffffu;

__device__ inline bool visited_insert_sized(std::uint32_t* table, int mask, std::uint32_t id) {
  std::uint32_t h = (id * 2654435761u) & static_cast<std::uint32_t>(mask);
  for (int probe = 0; probe < 64; ++probe) {
    const std::uint32_t prev = atomicCAS(&table[h], kEmptyHash, id);
    if (prev == kEmptyHash) return true;   // newly inserted
    if (prev == id) return false;          // already visited
    h = (h + 1) & static_cast<std::uint32_t>(mask);
  }
  return false;  // table saturated; treat as visited to keep traversal bounded
}

__device__ inline bool visited_insert(std::uint32_t* table, std::uint32_t id) {
  return visited_insert_sized(table, kGpuVisitedSize - 1, id);
}

__device__ inline void insert_topk(float* res_dist, std::uint32_t* res_id, int& res_size, int k_cap,
                                   std::uint32_t id, float d) {
  if (k_cap <= 0) return;
  if (res_size >= k_cap && d >= res_dist[res_size - 1]) return;
  int pos = res_size < k_cap ? res_size : (k_cap - 1);
  if (res_size < k_cap) ++res_size;
  while (pos > 0 && d < res_dist[pos - 1]) {
    res_dist[pos] = res_dist[pos - 1];
    res_id[pos] = res_id[pos - 1];
    --pos;
  }
  res_dist[pos] = d;
  res_id[pos] = id;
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

__device__ inline float warp_distance_sq8(const float* __restrict__ q, const std::uint8_t* __restrict__ v,
                                          const float* __restrict__ sq8_min, const float* __restrict__ sq8_scale,
                                          std::size_t dim, bool is_l2, int lane) {
  float acc = 0.0f;
  if (is_l2) {
    for (std::size_t i = static_cast<std::size_t>(lane); i < dim; i += 32) {
      const float val = sq8_min[i] + static_cast<float>(v[i]) * sq8_scale[i];
      const float d = q[i] - val;
      acc += d * d;
    }
  } else {
    for (std::size_t i = static_cast<std::size_t>(lane); i < dim; i += 32) {
      const float val = sq8_min[i] + static_cast<float>(v[i]) * sq8_scale[i];
      acc += q[i] * val;
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, offset);
  }
  return is_l2 ? acc : (1.0f - acc);
}

__global__ void cagra_hnsw_search_kernel(const float* __restrict__ queries, std::size_t n_queries,
                                         const float* __restrict__ vecs_f32, const __half* __restrict__ vecs_f16,
                                         const std::uint8_t* __restrict__ vecs_sq8, const float* __restrict__ sq8_min,
                                         const float* __restrict__ sq8_scale, const std::uint32_t* __restrict__ links0,
                                         std::size_t link_stride, const std::uint64_t* __restrict__ labels,
                                         const std::uint8_t* __restrict__ deleted,
                                         const std::uint8_t* __restrict__ allowed_mask, std::uint32_t entry_id,
                                         std::size_t dim, bool is_l2, bool use_fp16, bool use_sq8, bool rerank_on_gpu,
                                         std::size_t k, std::size_t rerank_k, std::size_t ef,
                                         std::uint64_t* __restrict__ out_labels, float* __restrict__ out_dists) {
  const std::size_t qi = static_cast<std::size_t>(blockIdx.x);
  if (qi >= n_queries) return;

  __shared__ std::uint32_t visited[kGpuVisitedSize];
  __shared__ float beam_dist[kGpuHnswMaxEf];
  __shared__ std::uint32_t beam_id[kGpuHnswMaxEf];
  __shared__ std::uint8_t beam_exp[kGpuHnswMaxEf];
  __shared__ float res_dist[kGpuHnswMaxEf];
  __shared__ std::uint32_t res_id[kGpuHnswMaxEf];
  __shared__ int res_size;
  __shared__ int beam_size;
  __shared__ int cur_slot;
  __shared__ std::uint32_t cand_ids[128];
  __shared__ float cand_dists[128];
  __shared__ int cand_count;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const std::size_t collect_k = rerank_on_gpu ? rerank_k : k;
  const int k_cap = static_cast<int>(collect_k < kGpuHnswMaxEf ? collect_k : kGpuHnswMaxEf);

  for (int i = tid; i < kGpuVisitedSize; i += kGpuHnswThreads) {
    visited[i] = kEmptyHash;
  }
  __syncthreads();

  const float* q = queries + qi * dim;

  // Score entry point on warp 0.
  if (warp == 0) {
    const float d0 =
        use_sq8 ? warp_distance_sq8(q, vecs_sq8 + static_cast<std::size_t>(entry_id) * dim, sq8_min, sq8_scale, dim,
                                    is_l2, lane)
                : (use_fp16
                       ? warp_distance_f16(q, vecs_f16 + static_cast<std::size_t>(entry_id) * dim, dim, is_l2, lane)
                       : warp_distance_f32(q, vecs_f32 + static_cast<std::size_t>(entry_id) * dim, dim, is_l2, lane));
    if (lane == 0) {
      visited_insert(visited, entry_id);
      beam_dist[0] = d0;
      beam_id[0] = entry_id;
      beam_exp[0] = 0;
      beam_size = 1;
      res_size = 0;
      if (deleted[entry_id] == 0 && (allowed_mask == nullptr || allowed_mask[entry_id] != 0)) {
        insert_topk(res_dist, res_id, res_size, k_cap, entry_id, d0);
      }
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
      const float d =
          use_sq8 ? warp_distance_sq8(q, vecs_sq8 + static_cast<std::size_t>(nb) * dim, sq8_min, sq8_scale, dim, is_l2,
                                      lane)
                  : (use_fp16 ? warp_distance_f16(q, vecs_f16 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane)
                              : warp_distance_f32(q, vecs_f32 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane));
      if (lane == 0) cand_dists[j] = d;
    }
    __syncthreads();

    // Thread 0 inserts scored neighbors into the routing beam and the live+allowed top-k collector.
    if (tid == 0) {
      for (int j = 0; j < nc; ++j) {
        const float d = cand_dists[j];
        const std::uint32_t nb = cand_ids[j];
        if (deleted[nb] == 0 && (allowed_mask == nullptr || allowed_mask[nb] != 0)) {
          insert_topk(res_dist, res_id, res_size, k_cap, nb, d);
        }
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

  // Optional on-GPU exact FP16/FP32 rerank of SQ8 candidates before emitting top-k.
  if (rerank_on_gpu && res_size > 0) {
    for (int j = warp; j < res_size; j += kGpuHnswWarps) {
      const std::uint32_t nb = res_id[j];
      const float exact_d =
          use_fp16 ? warp_distance_f16(q, vecs_f16 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane)
                   : warp_distance_f32(q, vecs_f32 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane);
      if (lane == 0) res_dist[j] = exact_d;
    }
    __syncthreads();
    if (tid == 0) {
      for (int i = 1; i < res_size; ++i) {
        const float d = res_dist[i];
        const std::uint32_t id = res_id[i];
        int p = i;
        while (p > 0 && d < res_dist[p - 1]) {
          res_dist[p] = res_dist[p - 1];
          res_id[p] = res_id[p - 1];
          --p;
        }
        res_dist[p] = d;
        res_id[p] = id;
      }
    }
    __syncthreads();
  }

  // Write top-k live+allowed results back to global memory.
  if (tid == 0) {
    std::size_t written = 0;
    for (int i = 0; i < res_size && written < k; ++i) {
      out_labels[qi * k + written] = labels[res_id[i]];
      out_dists[qi * k + written] = res_dist[i];
      ++written;
    }
    for (; written < k; ++written) {
      out_labels[qi * k + written] = ~std::uint64_t{0};
      out_dists[qi * k + written] = CUDART_INF_F;
    }
  }
}

// Global-workspace GPU HNSW kernel for wide beams (256 < ef <= 1024) with 8192-slot visited table.
__global__ void cagra_hnsw_search_large_kernel(
    const float* __restrict__ queries, std::size_t n_queries, const float* __restrict__ vecs_f32,
    const __half* __restrict__ vecs_f16, const std::uint8_t* __restrict__ vecs_sq8, const float* __restrict__ sq8_min,
    const float* __restrict__ sq8_scale, const std::uint32_t* __restrict__ links0, std::size_t link_stride,
    const std::uint64_t* __restrict__ labels, const std::uint8_t* __restrict__ deleted,
    const std::uint8_t* __restrict__ allowed_mask, std::uint32_t entry_id, std::size_t dim, bool is_l2, bool use_fp16,
    bool use_sq8, bool rerank_on_gpu, std::size_t k, std::size_t rerank_k, std::size_t ef,
    std::uint32_t* __restrict__ g_visited, float* __restrict__ g_beam_dist, std::uint32_t* __restrict__ g_beam_id,
    std::uint8_t* __restrict__ g_beam_exp, float* __restrict__ g_res_dist, std::uint32_t* __restrict__ g_res_id,
    std::uint64_t* __restrict__ out_labels, float* __restrict__ out_dists) {
  const std::size_t qi = static_cast<std::size_t>(blockIdx.x);
  if (qi >= n_queries) return;

  const std::size_t collect_k = rerank_on_gpu ? rerank_k : k;
  std::uint32_t* visited = g_visited + qi * kGpuLargeVisitedSize;
  float* beam_dist = g_beam_dist + qi * ef;
  std::uint32_t* beam_id = g_beam_id + qi * ef;
  std::uint8_t* beam_exp = g_beam_exp + qi * ef;
  float* res_dist = g_res_dist + qi * collect_k;
  std::uint32_t* res_id = g_res_id + qi * collect_k;

  __shared__ int res_size;
  __shared__ int beam_size;
  __shared__ int cur_slot;
  __shared__ std::uint32_t cand_ids[128];
  __shared__ float cand_dists[128];
  __shared__ int cand_count;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k_cap = static_cast<int>(collect_k);
  const int ef_cap = static_cast<int>(ef);

  for (int i = tid; i < kGpuLargeVisitedSize; i += kGpuHnswThreads) {
    visited[i] = kEmptyHash;
  }
  __syncthreads();

  const float* q = queries + qi * dim;

  if (warp == 0) {
    const float d0 =
        use_sq8 ? warp_distance_sq8(q, vecs_sq8 + static_cast<std::size_t>(entry_id) * dim, sq8_min, sq8_scale, dim,
                                    is_l2, lane)
                : (use_fp16
                       ? warp_distance_f16(q, vecs_f16 + static_cast<std::size_t>(entry_id) * dim, dim, is_l2, lane)
                       : warp_distance_f32(q, vecs_f32 + static_cast<std::size_t>(entry_id) * dim, dim, is_l2, lane));
    if (lane == 0) {
      visited_insert_sized(visited, kGpuLargeVisitedSize - 1, entry_id);
      beam_dist[0] = d0;
      beam_id[0] = entry_id;
      beam_exp[0] = 0;
      beam_size = 1;
      res_size = 0;
      if (deleted[entry_id] == 0 && (allowed_mask == nullptr || allowed_mask[entry_id] != 0)) {
        insert_topk(res_dist, res_id, res_size, k_cap, entry_id, d0);
      }
    }
  }
  __syncthreads();

  constexpr int kMaxSteps = 2048;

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

    for (std::uint32_t j = static_cast<std::uint32_t>(tid); j < deg; j += kGpuHnswThreads) {
      const std::uint32_t nb = adj[1 + j];
      if (visited_insert_sized(visited, kGpuLargeVisitedSize - 1, nb)) {
        const int pos = atomicAdd(&cand_count, 1);
        if (pos < 128) cand_ids[pos] = nb;
      }
    }
    __syncthreads();

    const int nc = cand_count < 128 ? cand_count : 128;

    for (int j = warp; j < nc; j += kGpuHnswWarps) {
      const std::uint32_t nb = cand_ids[j];
      const float d =
          use_sq8 ? warp_distance_sq8(q, vecs_sq8 + static_cast<std::size_t>(nb) * dim, sq8_min, sq8_scale, dim, is_l2,
                                      lane)
                  : (use_fp16 ? warp_distance_f16(q, vecs_f16 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane)
                              : warp_distance_f32(q, vecs_f32 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane));
      if (lane == 0) cand_dists[j] = d;
    }
    __syncthreads();

    if (tid == 0) {
      for (int j = 0; j < nc; ++j) {
        const float d = cand_dists[j];
        const std::uint32_t nb = cand_ids[j];
        if (deleted[nb] == 0 && (allowed_mask == nullptr || allowed_mask[nb] != 0)) {
          insert_topk(res_dist, res_id, res_size, k_cap, nb, d);
        }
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

  if (rerank_on_gpu && res_size > 0) {
    for (int j = warp; j < res_size; j += kGpuHnswWarps) {
      const std::uint32_t nb = res_id[j];
      const float exact_d =
          use_fp16 ? warp_distance_f16(q, vecs_f16 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane)
                   : warp_distance_f32(q, vecs_f32 + static_cast<std::size_t>(nb) * dim, dim, is_l2, lane);
      if (lane == 0) res_dist[j] = exact_d;
    }
    __syncthreads();
    if (tid == 0) {
      for (int i = 1; i < res_size; ++i) {
        const float d = res_dist[i];
        const std::uint32_t id = res_id[i];
        int p = i;
        while (p > 0 && d < res_dist[p - 1]) {
          res_dist[p] = res_dist[p - 1];
          res_id[p] = res_id[p - 1];
          --p;
        }
        res_dist[p] = d;
        res_id[p] = id;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    std::size_t written = 0;
    for (int i = 0; i < res_size && written < k; ++i) {
      out_labels[qi * k + written] = labels[res_id[i]];
      out_dists[qi * k + written] = res_dist[i];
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
  std::size_t live = 0;
  std::size_t capacity = 0;
  std::uint64_t next_auto_label = 0;

  cublasHandle_t cublas = nullptr;
  float* d_vecs_f32 = nullptr;
  __half* d_vecs_f16 = nullptr;
  float* d_norms = nullptr;
  std::uint64_t* d_labels = nullptr;
  std::uint8_t* d_deleted = nullptr;

  std::unordered_map<std::uint64_t, std::size_t> slot_of;
  std::vector<std::uint8_t> h_deleted;
  std::vector<std::uint64_t> h_labels;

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
    if (d_deleted) cudaFree(d_deleted);
    if (cublas) cublasDestroy(cublas);
  }

  void ensure_capacity(std::size_t need) {
    if (need <= capacity) return;
    const std::size_t new_cap = std::max(need, std::max<std::size_t>(1024, capacity * 2));
    const std::size_t elem_bytes = use_fp16 ? sizeof(__half) : sizeof(float);

    void* new_vecs = nullptr;
    float* new_norms = nullptr;
    std::uint64_t* new_labels = nullptr;
    std::uint8_t* new_deleted = nullptr;

    cuda_check(cudaMalloc(&new_vecs, new_cap * dim * elem_bytes), "cudaMalloc vecs");
    cuda_check(cudaMalloc(&new_norms, new_cap * sizeof(float)), "cudaMalloc norms");
    cuda_check(cudaMalloc(&new_labels, new_cap * sizeof(std::uint64_t)), "cudaMalloc labels");
    cuda_check(cudaMalloc(&new_deleted, new_cap), "cudaMalloc deleted");
    cuda_check(cudaMemset(new_deleted, 0, new_cap), "zero deleted");

    if (count > 0) {
      const void* old_vecs = use_fp16 ? static_cast<const void*>(d_vecs_f16) : static_cast<const void*>(d_vecs_f32);
      cuda_check(cudaMemcpy(new_vecs, old_vecs, count * dim * elem_bytes, cudaMemcpyDeviceToDevice), "copy vecs");
      cuda_check(cudaMemcpy(new_norms, d_norms, count * sizeof(float), cudaMemcpyDeviceToDevice), "copy norms");
      cuda_check(cudaMemcpy(new_labels, d_labels, count * sizeof(std::uint64_t), cudaMemcpyDeviceToDevice), "copy labels");
      cuda_check(cudaMemcpy(new_deleted, d_deleted, count, cudaMemcpyDeviceToDevice), "copy deleted");
    }

    if (d_vecs_f32) cudaFree(d_vecs_f32);
    if (d_vecs_f16) cudaFree(d_vecs_f16);
    if (d_norms) cudaFree(d_norms);
    if (d_labels) cudaFree(d_labels);
    if (d_deleted) cudaFree(d_deleted);

    if (use_fp16) {
      d_vecs_f16 = static_cast<__half*>(new_vecs);
      d_vecs_f32 = nullptr;
    } else {
      d_vecs_f32 = static_cast<float*>(new_vecs);
      d_vecs_f16 = nullptr;
    }
    d_norms = new_norms;
    d_labels = new_labels;
    d_deleted = new_deleted;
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
  const std::size_t base_slot = impl_->count;
  impl_->ensure_capacity(base_slot + n);

  std::vector<std::uint64_t> default_labels;
  const std::uint64_t* lbl_ptr = labels;
  if (lbl_ptr == nullptr) {
    default_labels.resize(n);
    for (std::size_t i = 0; i < n; ++i) default_labels[i] = impl_->next_auto_label + i;
    lbl_ptr = default_labels.data();
  }
  cuda_check(cudaMemcpy(impl_->d_labels + base_slot, lbl_ptr, n * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
             "upload labels");

  float* d_tmp = nullptr;
  cuda_check(cudaMalloc(&d_tmp, n * impl_->dim * sizeof(float)), "cudaMalloc tmp upload");
  cuda_check(cudaMemcpy(d_tmp, vectors, n * impl_->dim * sizeof(float), cudaMemcpyHostToDevice), "upload vecs");

  const int threads = 256;
  prepare_vectors_kernel<<<static_cast<unsigned int>(n), threads>>>(
      d_tmp,
      impl_->use_fp16 ? nullptr : (impl_->d_vecs_f32 + base_slot * impl_->dim),
      impl_->use_fp16 ? (impl_->d_vecs_f16 + base_slot * impl_->dim) : nullptr,
      impl_->d_norms + base_slot, n, impl_->dim, impl_->metric == Metric::Cosine, impl_->use_fp16);
  cuda_check(cudaGetLastError(), "prepare_vectors_kernel");
  cuda_check(cudaDeviceSynchronize(), "sync add_batch");
  cudaFree(d_tmp);

  impl_->h_deleted.resize(base_slot + n, 0);
  impl_->h_labels.resize(base_slot + n);
  bool had_upsert = false;
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t lbl = lbl_ptr[i];
    if (lbl < std::numeric_limits<std::uint64_t>::max()) {
      impl_->next_auto_label = std::max(impl_->next_auto_label, lbl + 1);
    }
    const std::size_t slot = base_slot + i;
    impl_->h_labels[slot] = lbl;
    impl_->h_deleted[slot] = 0;
    const auto it = impl_->slot_of.find(lbl);
    if (it != impl_->slot_of.end()) {
      impl_->h_deleted[it->second] = 1;
      it->second = slot;
      had_upsert = true;
    } else {
      impl_->slot_of.emplace(lbl, slot);
      ++impl_->live;
    }
  }
  impl_->count = base_slot + n;
  if (had_upsert) {
    cuda_check(cudaMemcpy(impl_->d_deleted, impl_->h_deleted.data(), impl_->count, cudaMemcpyHostToDevice),
               "sync deleted upserts");
  }
}

bool GpuIndex::remove(std::uint64_t label) {
  const auto it = impl_->slot_of.find(label);
  if (it == impl_->slot_of.end()) return false;
  const std::size_t slot = it->second;
  impl_->h_deleted[slot] = 1;
  impl_->slot_of.erase(it);
  --impl_->live;
  DeviceGuard guard(impl_->device_id);
  const std::uint8_t one = 1;
  cuda_check(cudaMemcpy(impl_->d_deleted + slot, &one, 1, cudaMemcpyHostToDevice), "mark deleted");
  return true;
}

std::size_t GpuIndex::compact() {
  const std::size_t removed = impl_->count - impl_->live;
  if (removed == 0) return 0;
  DeviceGuard guard(impl_->device_id);

  const std::size_t n_live = impl_->live;
  if (n_live == 0) {
    if (impl_->d_vecs_f32) cudaFree(impl_->d_vecs_f32);
    if (impl_->d_vecs_f16) cudaFree(impl_->d_vecs_f16);
    if (impl_->d_norms) cudaFree(impl_->d_norms);
    if (impl_->d_labels) cudaFree(impl_->d_labels);
    if (impl_->d_deleted) cudaFree(impl_->d_deleted);
    impl_->d_vecs_f32 = nullptr;
    impl_->d_vecs_f16 = nullptr;
    impl_->d_norms = nullptr;
    impl_->d_labels = nullptr;
    impl_->d_deleted = nullptr;
    impl_->count = 0;
    impl_->capacity = 0;
    impl_->h_deleted.clear();
    impl_->h_labels.clear();
    impl_->slot_of.clear();
    return removed;
  }

  std::vector<std::uint32_t> live_slots;
  live_slots.reserve(n_live);
  std::vector<std::uint64_t> new_h_labels;
  new_h_labels.reserve(n_live);
  for (std::size_t i = 0; i < impl_->count; ++i) {
    if (impl_->h_deleted[i] == 0) {
      live_slots.push_back(static_cast<std::uint32_t>(i));
      new_h_labels.push_back(impl_->h_labels[i]);
    }
  }

  std::uint32_t* d_live_slots = nullptr;
  cuda_check(cudaMalloc(&d_live_slots, n_live * sizeof(std::uint32_t)), "malloc live_slots");
  cuda_check(cudaMemcpy(d_live_slots, live_slots.data(), n_live * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
             "upload live_slots");

  const std::size_t elem_bytes = impl_->use_fp16 ? sizeof(__half) : sizeof(float);
  void* new_vecs = nullptr;
  float* new_norms = nullptr;
  std::uint64_t* new_labels = nullptr;
  std::uint8_t* new_deleted = nullptr;

  cuda_check(cudaMalloc(&new_vecs, n_live * impl_->dim * elem_bytes), "malloc compact vecs");
  cuda_check(cudaMalloc(&new_norms, n_live * sizeof(float)), "malloc compact norms");
  cuda_check(cudaMalloc(&new_labels, n_live * sizeof(std::uint64_t)), "malloc compact labels");
  cuda_check(cudaMalloc(&new_deleted, n_live), "malloc compact deleted");
  cuda_check(cudaMemset(new_deleted, 0, n_live), "zero compact deleted");

  compact_gather_kernel<<<static_cast<unsigned int>(n_live), 256>>>(
      impl_->d_vecs_f32, impl_->d_vecs_f16, impl_->d_norms, impl_->d_labels, d_live_slots,
      impl_->use_fp16 ? nullptr : static_cast<float*>(new_vecs),
      impl_->use_fp16 ? static_cast<__half*>(new_vecs) : nullptr, new_norms, new_labels, n_live, impl_->dim,
      impl_->use_fp16);
  cuda_check(cudaGetLastError(), "compact_gather_kernel");
  cuda_check(cudaDeviceSynchronize(), "sync compact");
  cudaFree(d_live_slots);

  if (impl_->d_vecs_f32) cudaFree(impl_->d_vecs_f32);
  if (impl_->d_vecs_f16) cudaFree(impl_->d_vecs_f16);
  if (impl_->d_norms) cudaFree(impl_->d_norms);
  if (impl_->d_labels) cudaFree(impl_->d_labels);
  if (impl_->d_deleted) cudaFree(impl_->d_deleted);

  if (impl_->use_fp16) {
    impl_->d_vecs_f16 = static_cast<__half*>(new_vecs);
    impl_->d_vecs_f32 = nullptr;
  } else {
    impl_->d_vecs_f32 = static_cast<float*>(new_vecs);
    impl_->d_vecs_f16 = nullptr;
  }
  impl_->d_norms = new_norms;
  impl_->d_labels = new_labels;
  impl_->d_deleted = new_deleted;
  impl_->count = n_live;
  impl_->capacity = n_live;
  impl_->h_deleted.assign(n_live, 0);
  impl_->h_labels = std::move(new_h_labels);
  impl_->slot_of.clear();
  impl_->slot_of.reserve(n_live);
  for (std::size_t i = 0; i < n_live; ++i) {
    impl_->slot_of.emplace(impl_->h_labels[i], i);
  }
  return removed;
}

void GpuIndex::search_filtered(const float* queries, std::size_t n_queries, std::size_t k, std::uint64_t* out_labels,
                               float* out_distances, const std::uint64_t* allowed_labels,
                               std::size_t allowed_count) const {
  if (n_queries == 0 || k == 0) return;
  if (impl_->live == 0 || allowed_count == 0 || allowed_labels == nullptr) {
    std::fill_n(out_labels, n_queries * k, std::numeric_limits<std::uint64_t>::max());
    std::fill_n(out_distances, n_queries * k, std::numeric_limits<float>::infinity());
    return;
  }
  std::vector<std::uint8_t> mask(impl_->count, 0);
  for (std::size_t i = 0; i < allowed_count; ++i) {
    const auto it = impl_->slot_of.find(allowed_labels[i]);
    if (it != impl_->slot_of.end()) mask[it->second] = 1;
  }
  search_batch(queries, n_queries, k, out_labels, out_distances, mask.data());
}

void GpuIndex::search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::uint64_t* out_labels,
                            float* out_distances, const std::uint8_t* allowed_mask) const {
  if (n_queries == 0 || k == 0) return;
  if (impl_->live == 0) {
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
    transform_distances_kernel<<<blocks, 256>>>(d_scores, d_q_norms, impl_->d_norms, impl_->d_deleted, d_mask, cur_b, n,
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

bool GpuIndex::contains(std::uint64_t label) const noexcept { return impl_->slot_of.contains(label); }
std::size_t GpuIndex::size() const noexcept { return impl_->live; }
std::size_t GpuIndex::slot_count() const noexcept { return impl_->count; }
std::size_t GpuIndex::deleted_count() const noexcept { return impl_->count - impl_->live; }
std::size_t GpuIndex::dim() const noexcept { return impl_->dim; }
Metric GpuIndex::metric() const noexcept { return impl_->metric; }
bool GpuIndex::use_fp16() const noexcept { return impl_->use_fp16; }
int GpuIndex::device_id() const noexcept { return impl_->device_id; }
std::size_t GpuIndex::vram_bytes() const noexcept {
  const std::size_t elem_b = impl_->use_fp16 ? sizeof(__half) : sizeof(float);
  return impl_->capacity * (impl_->dim * elem_b + sizeof(float) + sizeof(std::uint64_t) + 1);
}

// ---------------------------------------------------------------------------------------------
// GpuHnswIndex (CAGRA-style GPU HNSW)
// ---------------------------------------------------------------------------------------------

struct GpuHnswIndex::Impl {
  std::size_t n = 0;
  std::size_t live = 0;
  std::size_t capacity = 0;
  std::size_t dim = 0;
  Metric metric = Metric::L2;
  bool use_fp16 = true;
  bool use_sq8 = false;
  bool rerank_on_gpu = false;
  int device_id = 0;
  std::size_t link_stride = 0;
  std::uint32_t entry_id = 0;
  std::uint64_t next_auto_label = 0;

  float* d_vecs_f32 = nullptr;
  __half* d_vecs_f16 = nullptr;
  std::uint8_t* d_vecs_sq8 = nullptr;
  float* d_sq8_min = nullptr;
  float* d_sq8_scale = nullptr;
  float* d_sq8_inv_scale = nullptr;
  std::uint32_t* d_links0 = nullptr;
  std::uint64_t* d_labels = nullptr;
  std::uint8_t* d_deleted = nullptr;

  std::unordered_map<std::uint64_t, std::uint32_t> slot_of;
  std::vector<std::uint8_t> h_deleted;
  std::vector<std::uint64_t> h_labels;
  std::vector<std::uint32_t> h_links0;

  ~Impl() {
    DeviceGuard guard(device_id);
    if (d_vecs_f32) cudaFree(d_vecs_f32);
    if (d_vecs_f16) cudaFree(d_vecs_f16);
    if (d_vecs_sq8) cudaFree(d_vecs_sq8);
    if (d_sq8_min) cudaFree(d_sq8_min);
    if (d_sq8_scale) cudaFree(d_sq8_scale);
    if (d_sq8_inv_scale) cudaFree(d_sq8_inv_scale);
    if (d_links0) cudaFree(d_links0);
    if (d_labels) cudaFree(d_labels);
    if (d_deleted) cudaFree(d_deleted);
  }

  void ensure_capacity(std::size_t need) {
    if (need <= capacity) return;
    const std::size_t new_cap = std::max(need, std::max<std::size_t>(1024, capacity * 2));
    const std::size_t elem_bytes = use_sq8 ? sizeof(std::uint8_t) : (use_fp16 ? sizeof(__half) : sizeof(float));

    void* new_vecs = nullptr;
    void* new_rerank_vecs = nullptr;
    std::uint32_t* new_links = nullptr;
    std::uint64_t* new_labels = nullptr;
    std::uint8_t* new_deleted = nullptr;

    cuda_check(cudaMalloc(&new_vecs, new_cap * dim * elem_bytes), "malloc hnsw grow vecs");
    if (use_sq8 && rerank_on_gpu) {
      const std::size_t r_bytes = use_fp16 ? sizeof(__half) : sizeof(float);
      cuda_check(cudaMalloc(&new_rerank_vecs, new_cap * dim * r_bytes), "malloc hnsw grow rerank vecs");
    }
    cuda_check(cudaMalloc(&new_links, new_cap * link_stride * sizeof(std::uint32_t)), "malloc hnsw grow links");
    cuda_check(cudaMalloc(&new_labels, new_cap * sizeof(std::uint64_t)), "malloc hnsw grow labels");
    cuda_check(cudaMalloc(&new_deleted, new_cap), "malloc hnsw grow deleted");
    cuda_check(cudaMemset(new_links, 0, new_cap * link_stride * sizeof(std::uint32_t)), "zero hnsw links");
    cuda_check(cudaMemset(new_deleted, 0, new_cap), "zero hnsw deleted");

    if (n > 0) {
      const void* old_vecs = use_sq8 ? static_cast<const void*>(d_vecs_sq8)
                                     : (use_fp16 ? static_cast<const void*>(d_vecs_f16) : static_cast<const void*>(d_vecs_f32));
      cuda_check(cudaMemcpy(new_vecs, old_vecs, n * dim * elem_bytes, cudaMemcpyDeviceToDevice), "copy hnsw vecs");
      if (use_sq8 && rerank_on_gpu) {
        const std::size_t r_bytes = use_fp16 ? sizeof(__half) : sizeof(float);
        const void* old_r = use_fp16 ? static_cast<const void*>(d_vecs_f16) : static_cast<const void*>(d_vecs_f32);
        cuda_check(cudaMemcpy(new_rerank_vecs, old_r, n * dim * r_bytes, cudaMemcpyDeviceToDevice),
                   "copy hnsw rerank vecs");
      }
      cuda_check(cudaMemcpy(new_links, d_links0, n * link_stride * sizeof(std::uint32_t), cudaMemcpyDeviceToDevice),
                 "copy hnsw links");
      cuda_check(cudaMemcpy(new_labels, d_labels, n * sizeof(std::uint64_t), cudaMemcpyDeviceToDevice),
                 "copy hnsw labels");
      cuda_check(cudaMemcpy(new_deleted, d_deleted, n, cudaMemcpyDeviceToDevice), "copy hnsw deleted");
    }

    if (d_vecs_f32) cudaFree(d_vecs_f32);
    if (d_vecs_f16) cudaFree(d_vecs_f16);
    if (d_vecs_sq8) cudaFree(d_vecs_sq8);
    if (d_links0) cudaFree(d_links0);
    if (d_labels) cudaFree(d_labels);
    if (d_deleted) cudaFree(d_deleted);

    if (use_sq8) {
      d_vecs_sq8 = static_cast<std::uint8_t*>(new_vecs);
      d_vecs_f16 = (rerank_on_gpu && use_fp16) ? static_cast<__half*>(new_rerank_vecs) : nullptr;
      d_vecs_f32 = (rerank_on_gpu && !use_fp16) ? static_cast<float*>(new_rerank_vecs) : nullptr;
    } else if (use_fp16) {
      d_vecs_f16 = static_cast<__half*>(new_vecs);
      d_vecs_f32 = nullptr;
      d_vecs_sq8 = nullptr;
    } else {
      d_vecs_f32 = static_cast<float*>(new_vecs);
      d_vecs_f16 = nullptr;
      d_vecs_sq8 = nullptr;
    }
    d_links0 = new_links;
    d_labels = new_labels;
    d_deleted = new_deleted;
    capacity = new_cap;
  }
};

GpuHnswIndex::GpuHnswIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuHnswIndex::~GpuHnswIndex() = default;
GpuHnswIndex::GpuHnswIndex(GpuHnswIndex&&) noexcept = default;
GpuHnswIndex& GpuHnswIndex::operator=(GpuHnswIndex&&) noexcept = default;

std::unique_ptr<GpuHnswIndex> GpuHnswIndex::from_index(const HnswIndex& cpu_index, bool use_fp16, int device_id,
                                                       bool use_sq8, bool rerank_on_gpu) {
  if (!gpu_available()) throw std::runtime_error("no CUDA GPU available");
  const std::size_t n = cpu_index.size();
  const std::size_t dim = cpu_index.params().dim;
  auto impl = std::make_unique<Impl>();
  impl->n = n;
  impl->dim = dim;
  impl->metric = cpu_index.params().metric;
  impl->use_sq8 = use_sq8;
  impl->rerank_on_gpu = use_sq8 && rerank_on_gpu;
  impl->use_fp16 = (!use_sq8 || impl->rerank_on_gpu) && use_fp16;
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

  impl->slot_of.reserve(n);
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
    const bool del = cpu_index.is_deleted(uid);
    host_deleted[id] = del ? 1 : 0;
    if (!del) {
      impl->slot_of[host_labels[id]] = static_cast<std::uint32_t>(id);
      ++impl->live;
    }
    if (host_labels[id] < std::numeric_limits<std::uint64_t>::max()) {
      impl->next_auto_label = std::max(impl->next_auto_label, host_labels[id] + 1);
    }
  }
  impl->capacity = n;
  impl->h_deleted = host_deleted;
  impl->h_labels = host_labels;
  impl->h_links0 = host_links;

  DeviceGuard guard(device_id);
  float* d_tmp = nullptr;
  cuda_check(cudaMalloc(&d_tmp, n * dim * sizeof(float)), "malloc tmp hnsw vecs");
  cuda_check(cudaMemcpy(d_tmp, host_vecs.data(), n * dim * sizeof(float), cudaMemcpyHostToDevice), "upload hnsw vecs");

  if (impl->use_sq8) {
    std::vector<float> sq_min(dim, std::numeric_limits<float>::infinity());
    std::vector<float> sq_max(dim, -std::numeric_limits<float>::infinity());
    for (std::size_t i = 0; i < n; ++i) {
      const float* row = host_vecs.data() + i * dim;
      for (std::size_t d = 0; d < dim; ++d) {
        if (row[d] < sq_min[d]) sq_min[d] = row[d];
        if (row[d] > sq_max[d]) sq_max[d] = row[d];
      }
    }
    std::vector<float> sq_scale(dim, 1.0f), sq_inv(dim, 1.0f);
    for (std::size_t d = 0; d < dim; ++d) {
      const float span = sq_max[d] - sq_min[d];
      if (span > 1e-12f) {
        sq_scale[d] = span / 255.0f;
        sq_inv[d] = 255.0f / span;
      } else {
        sq_scale[d] = 0.0f;
        sq_inv[d] = 0.0f;
      }
    }
    cuda_check(cudaMalloc(&impl->d_sq8_min, dim * sizeof(float)), "malloc hnsw sq8 min");
    cuda_check(cudaMalloc(&impl->d_sq8_scale, dim * sizeof(float)), "malloc hnsw sq8 scale");
    cuda_check(cudaMalloc(&impl->d_sq8_inv_scale, dim * sizeof(float)), "malloc hnsw sq8 inv_scale");
    cuda_check(cudaMemcpy(impl->d_sq8_min, sq_min.data(), dim * sizeof(float), cudaMemcpyHostToDevice), "upload sq8 min");
    cuda_check(cudaMemcpy(impl->d_sq8_scale, sq_scale.data(), dim * sizeof(float), cudaMemcpyHostToDevice),
               "upload sq8 scale");
    cuda_check(cudaMemcpy(impl->d_sq8_inv_scale, sq_inv.data(), dim * sizeof(float), cudaMemcpyHostToDevice),
               "upload sq8 inv_scale");
    cuda_check(cudaMalloc(&impl->d_vecs_sq8, n * dim), "malloc hnsw vecs sq8");
    prepare_sq8_vectors_kernel<<<static_cast<unsigned int>(n), 256>>>(d_tmp, impl->d_vecs_sq8, impl->d_sq8_min,
                                                                      impl->d_sq8_inv_scale, n, dim, false);
    cuda_check(cudaGetLastError(), "convert hnsw sq8");
    if (impl->rerank_on_gpu) {
      if (impl->use_fp16) {
        cuda_check(cudaMalloc(&impl->d_vecs_f16, n * dim * sizeof(__half)), "malloc hnsw sq8 rerank f16");
        prepare_vectors_kernel<<<static_cast<unsigned int>(n), 256>>>(d_tmp, nullptr, impl->d_vecs_f16, nullptr, n, dim,
                                                                      false, true);
        cuda_check(cudaGetLastError(), "convert hnsw sq8 rerank f16");
        cuda_check(cudaDeviceSynchronize(), "sync hnsw sq8 rerank f16");
        cudaFree(d_tmp);
      } else {
        cuda_check(cudaDeviceSynchronize(), "sync hnsw sq8 rerank f32");
        impl->d_vecs_f32 = d_tmp;
      }
    } else {
      cuda_check(cudaDeviceSynchronize(), "sync hnsw sq8");
      cudaFree(d_tmp);
    }
  } else if (impl->use_fp16) {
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

bool GpuHnswIndex::remove(std::uint64_t label) {
  const auto it = impl_->slot_of.find(label);
  if (it == impl_->slot_of.end()) return false;
  const std::uint32_t slot = it->second;
  impl_->h_deleted[slot] = 1;
  impl_->slot_of.erase(it);
  --impl_->live;
  DeviceGuard guard(impl_->device_id);
  const std::uint8_t one = 1;
  cuda_check(cudaMemcpy(impl_->d_deleted + slot, &one, 1, cudaMemcpyHostToDevice), "mark hnsw deleted");
  return true;
}

void GpuHnswIndex::add_batch(const std::uint64_t* labels, const float* vectors, std::size_t count,
                             std::size_t ef_construction) {
  if (count == 0) return;
  if (vectors == nullptr) throw std::invalid_argument("GpuHnswIndex::add_batch vectors must be non-null");
  DeviceGuard guard(impl_->device_id);

  const std::size_t max_deg = impl_->link_stride > 1 ? (impl_->link_stride - 1) : 16;
  const std::size_t k_link = std::min<std::size_t>(max_deg, std::max<std::size_t>(1, impl_->live));
  const std::size_t ef = std::clamp<std::size_t>(std::max(ef_construction, k_link * 2), 16, kGpuHnswLargeMaxEf);

  // 1. Find nearest existing neighbors on GPU before appending new nodes.
  std::vector<std::uint64_t> nb_labels;
  std::vector<float> nb_dists;
  const bool has_existing = impl_->live > 0;
  if (has_existing) {
    nb_labels.resize(count * k_link);
    nb_dists.resize(count * k_link);
    search_batch(vectors, count, k_link, ef, nb_labels.data(), nb_dists.data(), nullptr);
  }

  // 2. Grow VRAM buffers and upload normalized/FP16 new vectors + labels.
  const std::size_t base_slot = impl_->n;
  impl_->ensure_capacity(base_slot + count);

  std::vector<std::uint64_t> default_labels;
  const std::uint64_t* lbl_ptr = labels;
  if (lbl_ptr == nullptr) {
    default_labels.resize(count);
    for (std::size_t i = 0; i < count; ++i) default_labels[i] = impl_->next_auto_label + i;
    lbl_ptr = default_labels.data();
  }

  float* d_tmp = nullptr;
  cuda_check(cudaMalloc(&d_tmp, count * impl_->dim * sizeof(float)), "malloc hnsw add tmp");
  cuda_check(cudaMemcpy(d_tmp, vectors, count * impl_->dim * sizeof(float), cudaMemcpyHostToDevice),
             "upload hnsw add vecs");
  if (impl_->use_sq8) {
    if (impl_->d_sq8_min == nullptr) {
      std::vector<float> sq_min(impl_->dim, std::numeric_limits<float>::infinity());
      std::vector<float> sq_max(impl_->dim, -std::numeric_limits<float>::infinity());
      for (std::size_t i = 0; i < count; ++i) {
        const float* row = vectors + i * impl_->dim;
        float inv = 1.0f;
        if (impl_->metric == Metric::Cosine) {
          float s = 0.0f;
          for (std::size_t d = 0; d < impl_->dim; ++d) s += row[d] * row[d];
          if (s > 0.0f) inv = 1.0f / std::sqrt(s);
        }
        for (std::size_t d = 0; d < impl_->dim; ++d) {
          const float v = row[d] * inv;
          if (v < sq_min[d]) sq_min[d] = v;
          if (v > sq_max[d]) sq_max[d] = v;
        }
      }
      std::vector<float> sq_scale(impl_->dim, 0.0f), sq_inv(impl_->dim, 0.0f);
      for (std::size_t d = 0; d < impl_->dim; ++d) {
        const float span = sq_max[d] - sq_min[d];
        if (span > 1e-12f) {
          sq_scale[d] = span / 255.0f;
          sq_inv[d] = 255.0f / span;
        }
      }
      cuda_check(cudaMalloc(&impl_->d_sq8_min, impl_->dim * sizeof(float)), "malloc add sq8 min");
      cuda_check(cudaMalloc(&impl_->d_sq8_scale, impl_->dim * sizeof(float)), "malloc add sq8 scale");
      cuda_check(cudaMalloc(&impl_->d_sq8_inv_scale, impl_->dim * sizeof(float)), "malloc add sq8 inv");
      cuda_check(cudaMemcpy(impl_->d_sq8_min, sq_min.data(), impl_->dim * sizeof(float), cudaMemcpyHostToDevice),
                 "upload add sq8 min");
      cuda_check(cudaMemcpy(impl_->d_sq8_scale, sq_scale.data(), impl_->dim * sizeof(float), cudaMemcpyHostToDevice),
                 "upload add sq8 scale");
      cuda_check(cudaMemcpy(impl_->d_sq8_inv_scale, sq_inv.data(), impl_->dim * sizeof(float), cudaMemcpyHostToDevice),
                 "upload add sq8 inv");
    }
    prepare_sq8_vectors_kernel<<<static_cast<unsigned int>(count), 256>>>(
        d_tmp, impl_->d_vecs_sq8 + base_slot * impl_->dim, impl_->d_sq8_min, impl_->d_sq8_inv_scale, count, impl_->dim,
        impl_->metric == Metric::Cosine);
    if (impl_->rerank_on_gpu) {
      prepare_vectors_kernel<<<static_cast<unsigned int>(count), 256>>>(
          d_tmp, impl_->use_fp16 ? nullptr : (impl_->d_vecs_f32 + base_slot * impl_->dim),
          impl_->use_fp16 ? (impl_->d_vecs_f16 + base_slot * impl_->dim) : nullptr, nullptr, count, impl_->dim,
          impl_->metric == Metric::Cosine, impl_->use_fp16);
    }
  } else {
    prepare_vectors_kernel<<<static_cast<unsigned int>(count), 256>>>(
        d_tmp, impl_->use_fp16 ? nullptr : (impl_->d_vecs_f32 + base_slot * impl_->dim),
        impl_->use_fp16 ? (impl_->d_vecs_f16 + base_slot * impl_->dim) : nullptr, nullptr, count, impl_->dim,
        impl_->metric == Metric::Cosine, impl_->use_fp16);
  }
  cuda_check(cudaGetLastError(), "prepare hnsw add vecs");
  cuda_check(cudaDeviceSynchronize(), "sync hnsw add vecs");
  cudaFree(d_tmp);

  cuda_check(cudaMemcpy(impl_->d_labels + base_slot, lbl_ptr, count * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
             "upload hnsw add labels");

  // 3. Update host labels, tombstones (upsert), and bidirectional layer-0 adjacency lists.
  impl_->h_labels.resize(base_slot + count);
  impl_->h_deleted.resize(base_slot + count, 0);
  impl_->h_links0.resize((base_slot + count) * impl_->link_stride, 0);

  const bool was_empty = (impl_->live == 0);
  bool had_upsert = false;
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint64_t lbl = lbl_ptr[i];
    if (lbl < std::numeric_limits<std::uint64_t>::max()) {
      impl_->next_auto_label = std::max(impl_->next_auto_label, lbl + 1);
    }
    const std::uint32_t slot = static_cast<std::uint32_t>(base_slot + i);
    impl_->h_labels[slot] = lbl;
    impl_->h_deleted[slot] = 0;
    const auto it = impl_->slot_of.find(lbl);
    if (it != impl_->slot_of.end()) {
      impl_->h_deleted[it->second] = 1;
      it->second = slot;
      had_upsert = true;
    } else {
      impl_->slot_of.emplace(lbl, slot);
      ++impl_->live;
    }
  }
  if (was_empty) impl_->entry_id = static_cast<std::uint32_t>(base_slot);

  auto add_edge = [&](std::uint32_t from, std::uint32_t to) {
    if (from == to) return;
    std::uint32_t* adj = impl_->h_links0.data() + static_cast<std::size_t>(from) * impl_->link_stride;
    const std::uint32_t deg = adj[0];
    for (std::uint32_t j = 0; j < deg; ++j) {
      if (adj[1 + j] == to) return;
    }
    if (deg < max_deg) {
      adj[1 + deg] = to;
      adj[0] = deg + 1;
    } else if (max_deg > 0) {
      // Replace the last (farthest) edge to maintain incoming connectivity to new nodes.
      adj[max_deg] = to;
    }
  };

  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t slot = static_cast<std::uint32_t>(base_slot + i);
    if (has_existing) {
      for (std::size_t j = 0; j < k_link; ++j) {
        const std::uint64_t nlbl = nb_labels[i * k_link + j];
        if (nlbl == std::numeric_limits<std::uint64_t>::max()) break;
        const auto it = impl_->slot_of.find(nlbl);
        if (it == impl_->slot_of.end()) continue;
        const std::uint32_t nb_slot = it->second;
        add_edge(slot, nb_slot);
        add_edge(nb_slot, slot);
      }
    } else if (i > 0) {
      const std::uint32_t prev = static_cast<std::uint32_t>(base_slot + i - 1);
      add_edge(slot, prev);
      add_edge(prev, slot);
    }
  }

  impl_->n = base_slot + count;
  cuda_check(cudaMemcpy(impl_->d_links0, impl_->h_links0.data(),
                        impl_->n * impl_->link_stride * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
             "upload hnsw links after add");
  if (had_upsert) {
    cuda_check(cudaMemcpy(impl_->d_deleted, impl_->h_deleted.data(), impl_->n, cudaMemcpyHostToDevice),
               "sync hnsw deleted upserts");
  }
}

std::size_t GpuHnswIndex::compact() {
  const std::size_t removed = impl_->n - impl_->live;
  if (removed == 0) return 0;
  DeviceGuard guard(impl_->device_id);

  const std::size_t n_live = impl_->live;
  if (n_live == 0) {
    if (impl_->d_vecs_f32) cudaFree(impl_->d_vecs_f32);
    if (impl_->d_vecs_f16) cudaFree(impl_->d_vecs_f16);
    if (impl_->d_vecs_sq8) cudaFree(impl_->d_vecs_sq8);
    if (impl_->d_links0) cudaFree(impl_->d_links0);
    if (impl_->d_labels) cudaFree(impl_->d_labels);
    if (impl_->d_deleted) cudaFree(impl_->d_deleted);
    impl_->d_vecs_f32 = nullptr;
    impl_->d_vecs_f16 = nullptr;
    impl_->d_vecs_sq8 = nullptr;
    impl_->d_links0 = nullptr;
    impl_->d_labels = nullptr;
    impl_->d_deleted = nullptr;
    impl_->n = 0;
    impl_->capacity = 0;
    impl_->entry_id = 0;
    impl_->h_deleted.clear();
    impl_->h_labels.clear();
    impl_->h_links0.clear();
    impl_->slot_of.clear();
    return removed;
  }

  std::vector<std::uint32_t> live_slots;
  live_slots.reserve(n_live);
  std::vector<std::uint32_t> remap(impl_->n, 0xffffffffu);
  std::vector<std::uint64_t> new_h_labels;
  new_h_labels.reserve(n_live);
  for (std::size_t i = 0; i < impl_->n; ++i) {
    if (impl_->h_deleted[i] == 0) {
      remap[i] = static_cast<std::uint32_t>(live_slots.size());
      live_slots.push_back(static_cast<std::uint32_t>(i));
      new_h_labels.push_back(impl_->h_labels[i]);
    }
  }

  std::vector<std::uint32_t> new_h_links(n_live * impl_->link_stride, 0);
  const std::size_t max_deg = impl_->link_stride > 1 ? (impl_->link_stride - 1) : 0;
  for (std::size_t ni = 0; ni < n_live; ++ni) {
    const std::uint32_t old_slot = live_slots[ni];
    const std::uint32_t* old_adj = impl_->h_links0.data() + static_cast<std::size_t>(old_slot) * impl_->link_stride;
    std::uint32_t* dst_adj = new_h_links.data() + ni * impl_->link_stride;
    std::uint32_t deg = 0;
    for (std::uint32_t j = 0; j < old_adj[0] && deg < max_deg; ++j) {
      const std::uint32_t old_nb = old_adj[1 + j];
      if (old_nb < impl_->n && remap[old_nb] != 0xffffffffu && remap[old_nb] != static_cast<std::uint32_t>(ni)) {
        dst_adj[1 + deg] = remap[old_nb];
        ++deg;
      }
    }
    dst_adj[0] = deg;
  }

  std::uint32_t* d_live_slots = nullptr;
  cuda_check(cudaMalloc(&d_live_slots, n_live * sizeof(std::uint32_t)), "malloc hnsw compact slots");
  cuda_check(cudaMemcpy(d_live_slots, live_slots.data(), n_live * sizeof(std::uint32_t), cudaMemcpyHostToDevice),
             "upload hnsw compact slots");

  const std::size_t elem_bytes =
      impl_->use_sq8 ? sizeof(std::uint8_t) : (impl_->use_fp16 ? sizeof(__half) : sizeof(float));
  void* new_vecs = nullptr;
  void* new_rerank_vecs = nullptr;
  std::uint32_t* new_links = nullptr;
  std::uint64_t* new_labels = nullptr;
  std::uint8_t* new_deleted = nullptr;

  cuda_check(cudaMalloc(&new_vecs, n_live * impl_->dim * elem_bytes), "malloc hnsw compact vecs");
  if (impl_->use_sq8 && impl_->rerank_on_gpu) {
    const std::size_t r_bytes = impl_->use_fp16 ? sizeof(__half) : sizeof(float);
    cuda_check(cudaMalloc(&new_rerank_vecs, n_live * impl_->dim * r_bytes), "malloc hnsw compact rerank vecs");
  }
  cuda_check(cudaMalloc(&new_links, n_live * impl_->link_stride * sizeof(std::uint32_t)), "malloc hnsw compact links");
  cuda_check(cudaMalloc(&new_labels, n_live * sizeof(std::uint64_t)), "malloc hnsw compact labels");
  cuda_check(cudaMalloc(&new_deleted, n_live), "malloc hnsw compact deleted");
  cuda_check(cudaMemset(new_deleted, 0, n_live), "zero hnsw compact deleted");

  if (impl_->use_sq8) {
    compact_gather_sq8_kernel<<<static_cast<unsigned int>(n_live), 256>>>(
        impl_->d_vecs_sq8, impl_->d_labels, d_live_slots, static_cast<std::uint8_t*>(new_vecs), new_labels, n_live,
        impl_->dim);
    if (impl_->rerank_on_gpu) {
      compact_gather_kernel<<<static_cast<unsigned int>(n_live), 256>>>(
          impl_->d_vecs_f32, impl_->d_vecs_f16, nullptr, impl_->d_labels, d_live_slots,
          impl_->use_fp16 ? nullptr : static_cast<float*>(new_rerank_vecs),
          impl_->use_fp16 ? static_cast<__half*>(new_rerank_vecs) : nullptr, nullptr, new_labels, n_live, impl_->dim,
          impl_->use_fp16);
    }
  } else {
    compact_gather_kernel<<<static_cast<unsigned int>(n_live), 256>>>(
        impl_->d_vecs_f32, impl_->d_vecs_f16, nullptr, impl_->d_labels, d_live_slots,
        impl_->use_fp16 ? nullptr : static_cast<float*>(new_vecs),
        impl_->use_fp16 ? static_cast<__half*>(new_vecs) : nullptr, nullptr, new_labels, n_live, impl_->dim,
        impl_->use_fp16);
  }
  cuda_check(cudaGetLastError(), "hnsw compact_gather_kernel");
  cuda_check(cudaMemcpy(new_links, new_h_links.data(), n_live * impl_->link_stride * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice),
             "upload hnsw compact links");
  cuda_check(cudaDeviceSynchronize(), "sync hnsw compact");
  cudaFree(d_live_slots);

  if (impl_->d_vecs_f32) cudaFree(impl_->d_vecs_f32);
  if (impl_->d_vecs_f16) cudaFree(impl_->d_vecs_f16);
  if (impl_->d_vecs_sq8) cudaFree(impl_->d_vecs_sq8);
  if (impl_->d_links0) cudaFree(impl_->d_links0);
  if (impl_->d_labels) cudaFree(impl_->d_labels);
  if (impl_->d_deleted) cudaFree(impl_->d_deleted);

  if (impl_->use_sq8) {
    impl_->d_vecs_sq8 = static_cast<std::uint8_t*>(new_vecs);
    impl_->d_vecs_f16 = (impl_->rerank_on_gpu && impl_->use_fp16) ? static_cast<__half*>(new_rerank_vecs) : nullptr;
    impl_->d_vecs_f32 = (impl_->rerank_on_gpu && !impl_->use_fp16) ? static_cast<float*>(new_rerank_vecs) : nullptr;
  } else if (impl_->use_fp16) {
    impl_->d_vecs_f16 = static_cast<__half*>(new_vecs);
    impl_->d_vecs_f32 = nullptr;
    impl_->d_vecs_sq8 = nullptr;
  } else {
    impl_->d_vecs_f32 = static_cast<float*>(new_vecs);
    impl_->d_vecs_f16 = nullptr;
    impl_->d_vecs_sq8 = nullptr;
  }
  impl_->d_links0 = new_links;
  impl_->d_labels = new_labels;
  impl_->d_deleted = new_deleted;
  impl_->entry_id = (impl_->entry_id < impl_->n && remap[impl_->entry_id] != 0xffffffffu) ? remap[impl_->entry_id] : 0;
  impl_->n = n_live;
  impl_->capacity = n_live;
  impl_->h_deleted.assign(n_live, 0);
  impl_->h_labels = std::move(new_h_labels);
  impl_->h_links0 = std::move(new_h_links);
  impl_->slot_of.clear();
  impl_->slot_of.reserve(n_live);
  for (std::size_t i = 0; i < n_live; ++i) impl_->slot_of.emplace(impl_->h_labels[i], static_cast<std::uint32_t>(i));
  return removed;
}

bool GpuHnswIndex::contains(std::uint64_t label) const noexcept { return impl_->slot_of.contains(label); }

void GpuHnswIndex::search_filtered(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                                   std::uint64_t* out_labels, float* out_distances,
                                   const std::uint64_t* allowed_labels, std::size_t allowed_count,
                                   std::size_t rerank) const {
  if (n_queries == 0 || k == 0) return;
  if (impl_->live == 0 || allowed_count == 0 || allowed_labels == nullptr) {
    std::fill_n(out_labels, n_queries * k, std::numeric_limits<std::uint64_t>::max());
    std::fill_n(out_distances, n_queries * k, std::numeric_limits<float>::infinity());
    return;
  }
  std::vector<std::uint8_t> mask(impl_->n, 0);
  for (std::size_t i = 0; i < allowed_count; ++i) {
    const auto it = impl_->slot_of.find(allowed_labels[i]);
    if (it != impl_->slot_of.end()) mask[it->second] = 1;
  }
  search_batch(queries, n_queries, k, ef, out_labels, out_distances, mask.data(), rerank);
}

void GpuHnswIndex::search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                                std::uint64_t* out_labels, float* out_distances,
                                const std::uint8_t* allowed_mask, std::size_t rerank) const {
  if (n_queries == 0 || k == 0) return;
  if (impl_->live == 0) {
    std::fill_n(out_labels, n_queries * k, std::numeric_limits<std::uint64_t>::max());
    std::fill_n(out_distances, n_queries * k, std::numeric_limits<float>::infinity());
    return;
  }
  if (k > kGpuHnswLargeMaxEf) {
    throw std::invalid_argument("GpuHnswIndex::search_batch supports k <= 1024");
  }
  const std::size_t clamped_ef = std::clamp<std::size_t>(std::max(ef, k), 1, kGpuHnswLargeMaxEf);
  const bool do_rerank = impl_->rerank_on_gpu;
  const std::size_t rerank_k =
      do_rerank ? (rerank > 0 ? std::clamp(rerank, k, clamped_ef)
                              : std::min(clamped_ef, std::max<std::size_t>(k * 4, 32)))
                : k;
  const bool use_large = clamped_ef > kGpuHnswMaxEf || rerank_k > kGpuHnswMaxEf;
  DeviceGuard guard(impl_->device_id);

  std::uint8_t* d_mask = nullptr;
  if (allowed_mask != nullptr) {
    cuda_check(cudaMalloc(&d_mask, impl_->n), "malloc gpu hnsw mask");
    cuda_check(cudaMemcpy(d_mask, allowed_mask, impl_->n, cudaMemcpyHostToDevice), "upload gpu hnsw mask");
  }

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

  if (!use_large) {
    cagra_hnsw_search_kernel<<<static_cast<unsigned int>(n_queries), kGpuHnswThreads>>>(
        d_q, n_queries, impl_->d_vecs_f32, impl_->d_vecs_f16, impl_->d_vecs_sq8, impl_->d_sq8_min, impl_->d_sq8_scale,
        impl_->d_links0, impl_->link_stride, impl_->d_labels, impl_->d_deleted, d_mask, impl_->entry_id, impl_->dim,
        impl_->metric == Metric::L2, impl_->use_fp16, impl_->use_sq8, do_rerank, k, rerank_k, clamped_ef, d_out_lbl,
        d_out_dist);
    cuda_check(cudaGetLastError(), "cagra_hnsw_search_kernel");
  } else {
    // Chunk large-ef queries so global workspace stays comfortably within free VRAM.
    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    const std::size_t per_q = kGpuLargeVisitedSize * sizeof(std::uint32_t) +
                              clamped_ef * (sizeof(float) + sizeof(std::uint32_t) + 1) +
                              rerank_k * (sizeof(float) + sizeof(std::uint32_t));
    const std::size_t budget = free_b > (64ull << 20) ? (free_b / 2) : (32ull << 20);
    const std::size_t chunk_b = std::min(n_queries, std::max<std::size_t>(1, budget / std::max<std::size_t>(per_q, 1)));

    std::uint32_t* d_visited = nullptr;
    float* d_bdist = nullptr;
    std::uint32_t* d_bid = nullptr;
    std::uint8_t* d_bexp = nullptr;
    float* d_rdist = nullptr;
    std::uint32_t* d_rid = nullptr;

    cuda_check(cudaMalloc(&d_visited, chunk_b * kGpuLargeVisitedSize * sizeof(std::uint32_t)), "malloc large visited");
    cuda_check(cudaMalloc(&d_bdist, chunk_b * clamped_ef * sizeof(float)), "malloc large bdist");
    cuda_check(cudaMalloc(&d_bid, chunk_b * clamped_ef * sizeof(std::uint32_t)), "malloc large bid");
    cuda_check(cudaMalloc(&d_bexp, chunk_b * clamped_ef), "malloc large bexp");
    cuda_check(cudaMalloc(&d_rdist, chunk_b * rerank_k * sizeof(float)), "malloc large rdist");
    cuda_check(cudaMalloc(&d_rid, chunk_b * rerank_k * sizeof(std::uint32_t)), "malloc large rid");

    for (std::size_t q0 = 0; q0 < n_queries; q0 += chunk_b) {
      const std::size_t cur_b = std::min(chunk_b, n_queries - q0);
      cagra_hnsw_search_large_kernel<<<static_cast<unsigned int>(cur_b), kGpuHnswThreads>>>(
          d_q + q0 * impl_->dim, cur_b, impl_->d_vecs_f32, impl_->d_vecs_f16, impl_->d_vecs_sq8, impl_->d_sq8_min,
          impl_->d_sq8_scale, impl_->d_links0, impl_->link_stride, impl_->d_labels, impl_->d_deleted, d_mask,
          impl_->entry_id, impl_->dim, impl_->metric == Metric::L2, impl_->use_fp16, impl_->use_sq8, do_rerank, k,
          rerank_k, clamped_ef, d_visited, d_bdist, d_bid, d_bexp, d_rdist, d_rid, d_out_lbl + q0 * k,
          d_out_dist + q0 * k);
      cuda_check(cudaGetLastError(), "cagra_hnsw_search_large_kernel");
    }
    cuda_check(cudaDeviceSynchronize(), "sync gpu hnsw large search");
    cudaFree(d_visited);
    cudaFree(d_bdist);
    cudaFree(d_bid);
    cudaFree(d_bexp);
    cudaFree(d_rdist);
    cudaFree(d_rid);
  }
  if (!use_large) {
    cuda_check(cudaDeviceSynchronize(), "sync gpu hnsw search");
  }

  cuda_check(cudaMemcpy(out_labels, d_out_lbl, n_queries * k * sizeof(std::uint64_t), cudaMemcpyDeviceToHost),
             "download gpu hnsw labels");
  cuda_check(cudaMemcpy(out_distances, d_out_dist, n_queries * k * sizeof(float), cudaMemcpyDeviceToHost),
             "download gpu hnsw dists");

  if (d_mask) cudaFree(d_mask);
  if (d_q != d_q_raw) cudaFree(d_q);
  cudaFree(d_q_raw);
  cudaFree(d_out_lbl);
  cudaFree(d_out_dist);
}

std::size_t GpuHnswIndex::size() const noexcept { return impl_->live; }
std::size_t GpuHnswIndex::slot_count() const noexcept { return impl_->n; }
std::size_t GpuHnswIndex::deleted_count() const noexcept { return impl_->n - impl_->live; }
std::size_t GpuHnswIndex::dim() const noexcept { return impl_->dim; }
Metric GpuHnswIndex::metric() const noexcept { return impl_->metric; }
bool GpuHnswIndex::use_fp16() const noexcept { return impl_->use_fp16; }
bool GpuHnswIndex::use_sq8() const noexcept { return impl_->use_sq8; }
bool GpuHnswIndex::rerank_on_gpu() const noexcept { return impl_->rerank_on_gpu; }
int GpuHnswIndex::device_id() const noexcept { return impl_->device_id; }
std::size_t GpuHnswIndex::vram_bytes() const noexcept {
  const std::size_t base_b =
      impl_->use_sq8 ? sizeof(std::uint8_t) : (impl_->use_fp16 ? sizeof(__half) : sizeof(float));
  const std::size_t rerank_b =
      (impl_->use_sq8 && impl_->rerank_on_gpu) ? (impl_->use_fp16 ? sizeof(__half) : sizeof(float)) : 0;
  const std::size_t sq8_meta = impl_->use_sq8 ? (3 * impl_->dim * sizeof(float)) : 0;
  return sq8_meta + impl_->capacity * (impl_->dim * (base_b + rerank_b) +
                                       impl_->link_stride * sizeof(std::uint32_t) + sizeof(std::uint64_t) + 1);
}

// ---------------------------------------------------------------------------------------------
// MultiGpuIndex (Sharded Multi-Device Parallel Search & k-Way Merge)
// ---------------------------------------------------------------------------------------------

struct MultiGpuIndex::Impl {
  std::size_t dim = 0;
  Metric metric = Metric::L2;
  bool use_fp16 = false;
  std::vector<int> devices;
  std::vector<std::unique_ptr<GpuIndex>> shards;
  std::unordered_map<std::uint64_t, std::size_t> shard_of;
  std::uint64_t next_auto_label = 0;
  std::size_t rr = 0;
};

MultiGpuIndex::MultiGpuIndex(std::size_t dim, Metric metric, bool use_fp16, std::vector<int> device_ids)
    : impl_(std::make_unique<Impl>()) {
  const int count = gpu_device_count();
  if (count <= 0) throw std::runtime_error("no CUDA GPU available");
  if (device_ids.empty()) {
    device_ids.resize(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) device_ids[static_cast<std::size_t>(i)] = i;
  }
  impl_->dim = dim;
  impl_->metric = metric;
  impl_->use_fp16 = use_fp16;
  impl_->devices = device_ids;
  impl_->shards.reserve(device_ids.size());
  for (int dev : device_ids) {
    impl_->shards.push_back(std::make_unique<GpuIndex>(dim, metric, use_fp16, dev));
  }
}

MultiGpuIndex::~MultiGpuIndex() = default;
MultiGpuIndex::MultiGpuIndex(MultiGpuIndex&&) noexcept = default;
MultiGpuIndex& MultiGpuIndex::operator=(MultiGpuIndex&&) noexcept = default;

void MultiGpuIndex::add_batch(const std::uint64_t* labels, const float* vectors, std::size_t n) {
  if (n == 0) return;
  if (vectors == nullptr) throw std::invalid_argument("MultiGpuIndex::add_batch vectors must be non-null");
  const std::size_t ns = impl_->shards.size();
  const std::size_t d = impl_->dim;

  std::vector<std::vector<std::uint64_t>> shard_labels(ns);
  std::vector<std::vector<float>> shard_vecs(ns);
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t lbl = labels ? labels[i] : impl_->next_auto_label++;
    if (labels && lbl < std::numeric_limits<std::uint64_t>::max()) {
      impl_->next_auto_label = std::max(impl_->next_auto_label, lbl + 1);
    }
    std::size_t target = 0;
    const auto it = impl_->shard_of.find(lbl);
    if (it != impl_->shard_of.end()) {
      target = it->second;  // route upserts to the same shard so prior copy is tombstoned cleanly
    } else {
      target = impl_->rr % ns;
      ++impl_->rr;
      impl_->shard_of.emplace(lbl, target);
    }
    shard_labels[target].push_back(lbl);
    const float* row = vectors + i * d;
    shard_vecs[target].insert(shard_vecs[target].end(), row, row + d);
  }

  parallel_for(0, ns, ns, [&](std::size_t s) {
    if (!shard_labels[s].empty()) {
      impl_->shards[s]->add_batch(shard_labels[s].data(), shard_vecs[s].data(), shard_labels[s].size());
    }
  });
}

bool MultiGpuIndex::remove(std::uint64_t label) {
  const auto it = impl_->shard_of.find(label);
  if (it == impl_->shard_of.end()) return false;
  const bool ok = impl_->shards[it->second]->remove(label);
  impl_->shard_of.erase(it);
  return ok;
}

std::size_t MultiGpuIndex::compact() {
  const std::size_t ns = impl_->shards.size();
  std::vector<std::size_t> counts(ns, 0);
  parallel_for(0, ns, ns, [&](std::size_t s) { counts[s] = impl_->shards[s]->compact(); });
  std::size_t total = 0;
  for (std::size_t c : counts) total += c;
  return total;
}

void MultiGpuIndex::search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::uint64_t* out_labels,
                                 float* out_distances) const {
  if (n_queries == 0 || k == 0) return;
  const std::size_t ns = impl_->shards.size();
  if (ns == 1) {
    impl_->shards[0]->search_batch(queries, n_queries, k, out_labels, out_distances, nullptr);
    return;
  }
  std::vector<std::vector<std::uint64_t>> slbl(ns, std::vector<std::uint64_t>(n_queries * k));
  std::vector<std::vector<float>> sdist(ns, std::vector<float>(n_queries * k));
  parallel_for(0, ns, ns, [&](std::size_t s) {
    impl_->shards[s]->search_batch(queries, n_queries, k, slbl[s].data(), sdist[s].data(), nullptr);
  });

  std::vector<std::pair<float, std::uint64_t>> merged;
  merged.reserve(ns * k);
  for (std::size_t q = 0; q < n_queries; ++q) {
    merged.clear();
    for (std::size_t s = 0; s < ns; ++s) {
      for (std::size_t i = 0; i < k; ++i) {
        const std::uint64_t l = slbl[s][q * k + i];
        const float d = sdist[s][q * k + i];
        if (l != std::numeric_limits<std::uint64_t>::max() && std::isfinite(d)) {
          merged.emplace_back(d, l);
        }
      }
    }
    const std::size_t take = std::min(k, merged.size());
    std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(take), merged.end(),
                      [](const auto& a, const auto& b) {
                        return a.first != b.first ? a.first < b.first : a.second < b.second;
                      });
    for (std::size_t i = 0; i < k; ++i) {
      if (i < take) {
        out_labels[q * k + i] = merged[i].second;
        out_distances[q * k + i] = merged[i].first;
      } else {
        out_labels[q * k + i] = std::numeric_limits<std::uint64_t>::max();
        out_distances[q * k + i] = std::numeric_limits<float>::infinity();
      }
    }
  }
}

void MultiGpuIndex::search_filtered(const float* queries, std::size_t n_queries, std::size_t k,
                                    std::uint64_t* out_labels, float* out_distances,
                                    const std::uint64_t* allowed_labels, std::size_t allowed_count) const {
  if (n_queries == 0 || k == 0) return;
  if (allowed_count == 0 || allowed_labels == nullptr) {
    std::fill_n(out_labels, n_queries * k, std::numeric_limits<std::uint64_t>::max());
    std::fill_n(out_distances, n_queries * k, std::numeric_limits<float>::infinity());
    return;
  }
  const std::size_t ns = impl_->shards.size();
  std::vector<std::vector<std::uint64_t>> shard_allow(ns);
  for (std::size_t i = 0; i < allowed_count; ++i) {
    const auto it = impl_->shard_of.find(allowed_labels[i]);
    if (it != impl_->shard_of.end()) shard_allow[it->second].push_back(allowed_labels[i]);
  }
  std::vector<std::vector<std::uint64_t>> slbl(
      ns, std::vector<std::uint64_t>(n_queries * k, std::numeric_limits<std::uint64_t>::max()));
  std::vector<std::vector<float>> sdist(ns, std::vector<float>(n_queries * k, std::numeric_limits<float>::infinity()));
  parallel_for(0, ns, ns, [&](std::size_t s) {
    if (!shard_allow[s].empty()) {
      impl_->shards[s]->search_filtered(queries, n_queries, k, slbl[s].data(), sdist[s].data(), shard_allow[s].data(),
                                        shard_allow[s].size());
    }
  });
  std::vector<std::pair<float, std::uint64_t>> merged;
  merged.reserve(ns * k);
  for (std::size_t q = 0; q < n_queries; ++q) {
    merged.clear();
    for (std::size_t s = 0; s < ns; ++s) {
      for (std::size_t i = 0; i < k; ++i) {
        const std::uint64_t l = slbl[s][q * k + i];
        const float d = sdist[s][q * k + i];
        if (l != std::numeric_limits<std::uint64_t>::max() && std::isfinite(d)) merged.emplace_back(d, l);
      }
    }
    const std::size_t take = std::min(k, merged.size());
    std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(take), merged.end(),
                      [](const auto& a, const auto& b) {
                        return a.first != b.first ? a.first < b.first : a.second < b.second;
                      });
    for (std::size_t i = 0; i < k; ++i) {
      if (i < take) {
        out_labels[q * k + i] = merged[i].second;
        out_distances[q * k + i] = merged[i].first;
      } else {
        out_labels[q * k + i] = std::numeric_limits<std::uint64_t>::max();
        out_distances[q * k + i] = std::numeric_limits<float>::infinity();
      }
    }
  }
}

bool MultiGpuIndex::contains(std::uint64_t label) const noexcept { return impl_->shard_of.contains(label); }
std::size_t MultiGpuIndex::size() const noexcept { return impl_->shard_of.size(); }
std::size_t MultiGpuIndex::deleted_count() const noexcept {
  std::size_t total = 0;
  for (const auto& s : impl_->shards) total += s->deleted_count();
  return total;
}
std::size_t MultiGpuIndex::dim() const noexcept { return impl_->dim; }
Metric MultiGpuIndex::metric() const noexcept { return impl_->metric; }
bool MultiGpuIndex::use_fp16() const noexcept { return impl_->use_fp16; }
std::vector<int> MultiGpuIndex::device_ids() const { return impl_->devices; }
std::size_t MultiGpuIndex::vram_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& s : impl_->shards) total += s->vram_bytes();
  return total;
}

// ---------------------------------------------------------------------------------------------
// MultiGpuHnswIndex (Multi-Device Sharded HNSW Graph with Parallel Fan-out & k-Way Merge)
// ---------------------------------------------------------------------------------------------

struct MultiGpuHnswIndex::Impl {
  std::size_t dim = 0;
  Metric metric = Metric::L2;
  bool use_fp16 = true;
  bool use_sq8 = false;
  bool rerank_on_gpu = false;
  std::vector<int> devices;
  std::vector<std::unique_ptr<GpuHnswIndex>> shards;
  std::unordered_map<std::uint64_t, std::size_t> shard_of;
  std::uint64_t next_auto_label = 0;
  std::size_t rr = 0;
};

MultiGpuHnswIndex::MultiGpuHnswIndex(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MultiGpuHnswIndex::~MultiGpuHnswIndex() = default;
MultiGpuHnswIndex::MultiGpuHnswIndex(MultiGpuHnswIndex&&) noexcept = default;
MultiGpuHnswIndex& MultiGpuHnswIndex::operator=(MultiGpuHnswIndex&&) noexcept = default;

std::unique_ptr<MultiGpuHnswIndex> MultiGpuHnswIndex::from_index(const HnswIndex& cpu_index, bool use_fp16,
                                                                 std::vector<int> device_ids, bool use_sq8,
                                                                 bool rerank_on_gpu) {
  if (!gpu_available()) throw std::runtime_error("no CUDA GPU available");
  const int avail = gpu_device_count();
  if (device_ids.empty()) {
    for (int d = 0; d < avail; ++d) device_ids.push_back(d);
  }
  for (int d : device_ids) {
    if (d < 0 || d >= avail) throw std::invalid_argument("invalid CUDA device_id: " + std::to_string(d));
  }
  auto impl = std::make_unique<Impl>();
  impl->dim = cpu_index.params().dim;
  impl->metric = cpu_index.params().metric;
  impl->use_sq8 = use_sq8;
  impl->rerank_on_gpu = use_sq8 && rerank_on_gpu;
  impl->use_fp16 = (!use_sq8 || impl->rerank_on_gpu) && use_fp16;
  impl->devices = std::move(device_ids);
  const std::size_t ns = impl->devices.size();
  impl->shards.resize(ns);

  if (ns == 1) {
    impl->shards[0] = GpuHnswIndex::from_index(cpu_index, use_fp16, impl->devices[0], use_sq8, rerank_on_gpu);
    for (const std::uint64_t lbl : cpu_index.live_labels()) {
      impl->shard_of[lbl] = 0;
      if (lbl < std::numeric_limits<std::uint64_t>::max()) {
        impl->next_auto_label = std::max(impl->next_auto_label, lbl + 1);
      }
    }
    return std::unique_ptr<MultiGpuHnswIndex>(new MultiGpuHnswIndex(std::move(impl)));
  }

  // Partition live vectors across devices, build per-shard HNSW graphs in parallel, and upload.
  const std::vector<std::uint64_t> all_labels = cpu_index.live_labels();
  std::vector<std::vector<std::uint64_t>> s_labels(ns);
  std::vector<std::vector<float>> s_vecs(ns);
  std::vector<float> vbuf(impl->dim);
  for (std::size_t i = 0; i < all_labels.size(); ++i) {
    const std::size_t s = i % ns;
    const std::uint64_t lbl = all_labels[i];
    if (!cpu_index.get_vector(lbl, vbuf.data())) continue;
    s_labels[s].push_back(lbl);
    s_vecs[s].insert(s_vecs[s].end(), vbuf.begin(), vbuf.end());
    impl->shard_of[lbl] = s;
    if (lbl < std::numeric_limits<std::uint64_t>::max()) {
      impl->next_auto_label = std::max(impl->next_auto_label, lbl + 1);
    }
  }
  const HnswParams base_p = cpu_index.params();
  parallel_for(0, ns, ns, [&](std::size_t s) {
    HnswParams sp;
    sp.dim = impl->dim;
    sp.metric = impl->metric;
    sp.max_elements = std::max<std::size_t>(1, s_labels[s].size());
    sp.M = base_p.M;
    sp.ef_construction = base_p.ef_construction;
    sp.seed = base_p.seed + s;
    HnswIndex sub(sp);
    for (std::size_t i = 0; i < s_labels[s].size(); ++i) {
      sub.add(s_labels[s][i], s_vecs[s].data() + i * impl->dim);
    }
    impl->shards[s] = GpuHnswIndex::from_index(sub, use_fp16, impl->devices[s], use_sq8, rerank_on_gpu);
  });
  return std::unique_ptr<MultiGpuHnswIndex>(new MultiGpuHnswIndex(std::move(impl)));
}

void MultiGpuHnswIndex::add_batch(const std::uint64_t* labels, const float* vectors, std::size_t n,
                                  std::size_t ef_construction) {
  if (n == 0) return;
  if (vectors == nullptr) throw std::invalid_argument("MultiGpuHnswIndex::add_batch vectors must be non-null");
  const std::size_t ns = impl_->shards.size();
  std::vector<std::vector<std::uint64_t>> shard_lbl(ns);
  std::vector<std::vector<float>> shard_vec(ns);
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t lbl = labels ? labels[i] : impl_->next_auto_label++;
    if (labels && lbl < std::numeric_limits<std::uint64_t>::max()) {
      impl_->next_auto_label = std::max(impl_->next_auto_label, lbl + 1);
    }
    std::size_t target = 0;
    const auto it = impl_->shard_of.find(lbl);
    if (it != impl_->shard_of.end()) {
      target = it->second;
    } else {
      target = impl_->rr++ % ns;
      impl_->shard_of.emplace(lbl, target);
    }
    shard_lbl[target].push_back(lbl);
    const float* row = vectors + i * impl_->dim;
    shard_vec[target].insert(shard_vec[target].end(), row, row + impl_->dim);
  }
  parallel_for(0, ns, ns, [&](std::size_t s) {
    if (!shard_lbl[s].empty()) {
      impl_->shards[s]->add_batch(shard_lbl[s].data(), shard_vec[s].data(), shard_lbl[s].size(), ef_construction);
    }
  });
}

bool MultiGpuHnswIndex::remove(std::uint64_t label) {
  const auto it = impl_->shard_of.find(label);
  if (it == impl_->shard_of.end()) return false;
  const bool ok = impl_->shards[it->second]->remove(label);
  impl_->shard_of.erase(it);
  return ok;
}

std::size_t MultiGpuHnswIndex::compact() {
  std::atomic<std::size_t> total{0};
  const std::size_t ns = impl_->shards.size();
  parallel_for(0, ns, ns, [&](std::size_t s) { total += impl_->shards[s]->compact(); });
  return total.load();
}

void MultiGpuHnswIndex::search_batch(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                                     std::uint64_t* out_labels, float* out_distances, std::size_t rerank) const {
  if (n_queries == 0 || k == 0) return;
  const std::size_t ns = impl_->shards.size();
  if (ns == 1) {
    impl_->shards[0]->search_batch(queries, n_queries, k, ef, out_labels, out_distances, nullptr, rerank);
    return;
  }
  std::vector<std::vector<std::uint64_t>> slbl(
      ns, std::vector<std::uint64_t>(n_queries * k, std::numeric_limits<std::uint64_t>::max()));
  std::vector<std::vector<float>> sdist(ns, std::vector<float>(n_queries * k, std::numeric_limits<float>::infinity()));
  parallel_for(0, ns, ns, [&](std::size_t s) {
    if (impl_->shards[s]->size() > 0) {
      impl_->shards[s]->search_batch(queries, n_queries, k, ef, slbl[s].data(), sdist[s].data(), nullptr, rerank);
    }
  });
  std::vector<std::pair<float, std::uint64_t>> merged;
  merged.reserve(ns * k);
  for (std::size_t q = 0; q < n_queries; ++q) {
    merged.clear();
    for (std::size_t s = 0; s < ns; ++s) {
      for (std::size_t i = 0; i < k; ++i) {
        const std::uint64_t l = slbl[s][q * k + i];
        const float d = sdist[s][q * k + i];
        if (l != std::numeric_limits<std::uint64_t>::max() && std::isfinite(d)) merged.emplace_back(d, l);
      }
    }
    const std::size_t take = std::min(k, merged.size());
    std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(take), merged.end(),
                      [](const auto& a, const auto& b) {
                        return a.first != b.first ? a.first < b.first : a.second < b.second;
                      });
    for (std::size_t i = 0; i < k; ++i) {
      if (i < take) {
        out_labels[q * k + i] = merged[i].second;
        out_distances[q * k + i] = merged[i].first;
      } else {
        out_labels[q * k + i] = std::numeric_limits<std::uint64_t>::max();
        out_distances[q * k + i] = std::numeric_limits<float>::infinity();
      }
    }
  }
}

void MultiGpuHnswIndex::search_filtered(const float* queries, std::size_t n_queries, std::size_t k, std::size_t ef,
                                        std::uint64_t* out_labels, float* out_distances,
                                        const std::uint64_t* allowed_labels, std::size_t allowed_count,
                                        std::size_t rerank) const {
  if (n_queries == 0 || k == 0) return;
  if (allowed_count == 0 || allowed_labels == nullptr) {
    std::fill_n(out_labels, n_queries * k, std::numeric_limits<std::uint64_t>::max());
    std::fill_n(out_distances, n_queries * k, std::numeric_limits<float>::infinity());
    return;
  }
  const std::size_t ns = impl_->shards.size();
  std::vector<std::vector<std::uint64_t>> shard_allow(ns);
  for (std::size_t i = 0; i < allowed_count; ++i) {
    const auto it = impl_->shard_of.find(allowed_labels[i]);
    if (it != impl_->shard_of.end()) shard_allow[it->second].push_back(allowed_labels[i]);
  }
  std::vector<std::vector<std::uint64_t>> slbl(
      ns, std::vector<std::uint64_t>(n_queries * k, std::numeric_limits<std::uint64_t>::max()));
  std::vector<std::vector<float>> sdist(ns, std::vector<float>(n_queries * k, std::numeric_limits<float>::infinity()));
  parallel_for(0, ns, ns, [&](std::size_t s) {
    if (!shard_allow[s].empty()) {
      impl_->shards[s]->search_filtered(queries, n_queries, k, ef, slbl[s].data(), sdist[s].data(),
                                        shard_allow[s].data(), shard_allow[s].size(), rerank);
    }
  });
  std::vector<std::pair<float, std::uint64_t>> merged;
  merged.reserve(ns * k);
  for (std::size_t q = 0; q < n_queries; ++q) {
    merged.clear();
    for (std::size_t s = 0; s < ns; ++s) {
      for (std::size_t i = 0; i < k; ++i) {
        const std::uint64_t l = slbl[s][q * k + i];
        const float d = sdist[s][q * k + i];
        if (l != std::numeric_limits<std::uint64_t>::max() && std::isfinite(d)) merged.emplace_back(d, l);
      }
    }
    const std::size_t take = std::min(k, merged.size());
    std::partial_sort(merged.begin(), merged.begin() + static_cast<std::ptrdiff_t>(take), merged.end(),
                      [](const auto& a, const auto& b) {
                        return a.first != b.first ? a.first < b.first : a.second < b.second;
                      });
    for (std::size_t i = 0; i < k; ++i) {
      if (i < take) {
        out_labels[q * k + i] = merged[i].second;
        out_distances[q * k + i] = merged[i].first;
      } else {
        out_labels[q * k + i] = std::numeric_limits<std::uint64_t>::max();
        out_distances[q * k + i] = std::numeric_limits<float>::infinity();
      }
    }
  }
}

bool MultiGpuHnswIndex::contains(std::uint64_t label) const noexcept { return impl_->shard_of.contains(label); }
std::size_t MultiGpuHnswIndex::size() const noexcept { return impl_->shard_of.size(); }
std::size_t MultiGpuHnswIndex::deleted_count() const noexcept {
  std::size_t total = 0;
  for (const auto& s : impl_->shards) total += s->deleted_count();
  return total;
}
std::size_t MultiGpuHnswIndex::dim() const noexcept { return impl_->dim; }
Metric MultiGpuHnswIndex::metric() const noexcept { return impl_->metric; }
bool MultiGpuHnswIndex::use_fp16() const noexcept { return impl_->use_fp16; }
bool MultiGpuHnswIndex::use_sq8() const noexcept { return impl_->use_sq8; }
bool MultiGpuHnswIndex::rerank_on_gpu() const noexcept { return impl_->rerank_on_gpu; }
std::vector<int> MultiGpuHnswIndex::device_ids() const { return impl_->devices; }
std::size_t MultiGpuHnswIndex::vram_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& s : impl_->shards) total += s->vram_bytes();
  return total;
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
