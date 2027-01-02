#pragma once

// Native bit-packed binary vector index (HNSW + exact Hamming distance via hardware POPCNT).
//
// Each dim-bit vector occupies ceil(dim / 64) * 8 bytes (32x smaller than FP32). Supports direct
// packed binary ingestion (add_bits), sign-binarization from FP32/Int8 embeddings (add_float /
// add_int8), Hamming and Jaccard-style search, filtered search, and binary snapshot save/load.
//
// Thread safety: add() and remove() serialize on a writer lock; search() runs concurrently across
// threads under a shared reader lock.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "epzero/hnsw.h"

namespace epzero {

struct BinaryParams {
  std::size_t dim_bits = 0;       // number of bits per vector (rounded up internally to 64-bit words)
  std::size_t M = 16;             // HNSW max links per layer >= 1 (layer 0 allows 2*M)
  std::size_t ef_construction = 128;
  std::uint64_t seed = 42;
};

class BinaryIndex {
 public:
  explicit BinaryIndex(BinaryParams params);
  BinaryIndex(BinaryIndex&& other) noexcept;
  BinaryIndex& operator=(BinaryIndex&& other) noexcept;

  // Packed bytes (little-endian bit order within each byte, length >= ceil(dim_bits / 8)).
  void add_bits(std::uint64_t label, const std::uint8_t* packed_bytes, std::size_t byte_len);
  // Sign-binarizes a float vector (bit i = 1 iff vec[i] > 0.0f).
  void add_float(std::uint64_t label, const float* vec, std::size_t dim);
  // Sign-binarizes an int8 vector (bit i = 1 iff vec[i] > 0).
  void add_int8(std::uint64_t label, const std::int8_t* vec, std::size_t dim);

  // Batch ingestion: pre-packs/binarizes in parallel and inserts under one write lock.
  // With null labels, allocate unused labels under that lock. Explicit labels upsert.
  void add_batch_bits(const std::uint64_t* labels, const std::uint8_t* packed_bytes, std::size_t n,
                      std::size_t threads = 0);
  void add_batch_float(const std::uint64_t* labels, const float* vecs, std::size_t n, std::size_t threads = 0);
  void add_batch_int8(const std::uint64_t* labels, const std::int8_t* vecs, std::size_t n, std::size_t threads = 0);

  bool remove(std::uint64_t label);

  // Reuse one immutable slot selection for a batch. Deletions take effect
  // immediately. Rows appended or replaced after compilation stay excluded.
  class Filter {
    friend class BinaryIndex;
    std::shared_ptr<const char> owner;
    std::vector<std::uint32_t> sparse;
    std::vector<std::uint64_t> mask;
    std::size_t eligible = 0;
  };
  Filter make_filter(const std::uint64_t* labels, std::size_t n) const;

  // Searches for k nearest neighbors by Hamming distance (distance = number of differing bits).
  std::vector<SearchResult> search_bits(const std::uint8_t* packed_bytes, std::size_t byte_len, std::size_t k,
                                        std::size_t ef = 64, const Filter* filter = nullptr) const;
  std::vector<SearchResult> search_float(const float* query, std::size_t dim, std::size_t k,
                                         std::size_t ef = 64, const Filter* filter = nullptr) const;
  std::vector<SearchResult> search_filtered_bits(const std::uint8_t* packed_bytes, std::size_t byte_len, std::size_t k,
                                                 const std::uint64_t* allowed_labels, std::size_t allowed_count,
                                                 std::size_t ef = 64) const;
  std::vector<SearchResult> search_filtered_float(const float* query, std::size_t dim, std::size_t k,
                                                  const std::uint64_t* allowed_labels, std::size_t allowed_count,
                                                  std::size_t ef = 64) const;

  // Rebuilds from live vectors only, reclaiming tombstones and dead graph links.
  BinaryIndex compacted() const;

  std::size_t dim_bits() const noexcept { return params_.dim_bits; }
  std::size_t byte_size() const noexcept { return (params_.dim_bits + 7) / 8; }
  std::size_t word_count() const noexcept { return words_; }
  std::size_t size() const;
  std::size_t deleted_count() const;
  bool contains(std::uint64_t label) const;

  void save(const std::string& path) const;
  static BinaryIndex load(const std::string& path);

  static std::uint32_t hamming_words(const std::uint64_t* a, const std::uint64_t* b, std::size_t words) noexcept;

 private:
  void pack_bytes(const std::uint8_t* packed_bytes, std::size_t byte_len, std::uint64_t* dst) const;
  void add_words_locked(std::uint64_t label, const std::uint64_t* words);
  void reserve_batch_locked(std::size_t count);
  void insert_batch(const std::uint64_t* labels, const std::uint64_t* packed, std::size_t n);
  std::vector<std::pair<std::uint32_t, std::uint32_t>> search_layer_locked(const std::uint64_t* q, std::uint32_t entry,
                                                                           std::size_t ef, std::size_t level) const;
  Filter make_filter_locked(const std::uint64_t* labels, std::size_t n) const;
  std::vector<SearchResult> search_words_locked(const std::uint64_t* q, std::size_t k,
                                                std::size_t ef, const Filter* filter) const;
  std::uint32_t sample_level();

  BinaryParams params_;
  std::size_t words_ = 0;
  std::uint64_t tail_mask_ = ~std::uint64_t{0};
  double level_mult_ = 1.0;
  std::mt19937_64 rng_;
  std::shared_ptr<const char> filter_identity_ = std::make_shared<char>();

  mutable std::shared_mutex lock_;
  std::vector<std::uint64_t> data_;  // slot * words_
  std::vector<std::uint64_t> labels_;
  std::vector<std::uint8_t> deleted_;
  std::vector<std::vector<std::vector<std::uint32_t>>> links_;  // links_[slot][level]
  std::unordered_map<std::uint64_t, std::uint32_t> slot_of_;
  std::uint32_t entry_point_ = 0;
  std::uint32_t max_level_ = 0;
  bool has_entry_ = false;
  std::size_t live_ = 0;
};

}  // namespace epzero
