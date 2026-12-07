#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace epzero::detail {

// Visited set for one search:
// - Up to 2M nodes: one bit per node (<= 250 KiB, fits in L2 cache), clearing only marked words.
// - Above 2M nodes (e.g. 10M-scale graphs where a bitset exceeds per-core L2): starts in a 32 KiB
//   L1-resident open-addressed hash table (8,192 slots, 50% max load = 4,096 visited nodes),
//   spilling seamlessly to the lazy-allocated bitset only on unusually deep queries.
class VisitedList {
 public:
  static constexpr std::size_t kHashThreshold = 2'000'000;
  static constexpr std::size_t kHashSize = 8192;
  static constexpr std::size_t kHashMask = kHashSize - 1;
  static constexpr std::size_t kHashMaxLoad = kHashSize / 2;
  static constexpr std::uint32_t kEmpty = 0xffffffffu;

  explicit VisitedList(std::size_t capacity)
      : capacity_(capacity), hash_eligible_(capacity > kHashThreshold), use_hash_(hash_eligible_) {
    if (!hash_eligible_) {
      words_.assign((capacity + 63) / 64, 0);
      marked_words_.reserve(1024);
    } else {
      hash_table_ = std::make_unique<std::uint32_t[]>(kHashSize);
      std::memset(hash_table_.get(), 0xFF, kHashSize * sizeof(std::uint32_t));
    }
  }

  void reset() {
    if (hash_eligible_) {
      if (!use_hash_) {
        if (marked_words_.size() > words_.size() / 4) {
          std::fill(words_.begin(), words_.end(), 0);
        } else {
          for (const std::uint32_t w : marked_words_) words_[w] = 0;
        }
        marked_words_.clear();
        use_hash_ = true;
      }
      if (hash_count_ > 0) {
        std::memset(hash_table_.get(), 0xFF, kHashSize * sizeof(std::uint32_t));
        hash_count_ = 0;
      }
      return;
    }
    if (marked_words_.size() > words_.size() / 4) {
      std::fill(words_.begin(), words_.end(), 0);
    } else {
      for (const std::uint32_t w : marked_words_) words_[w] = 0;
    }
    marked_words_.clear();
  }

  // Marks `id` visited; returns true if it had already been visited in this search.
  bool test_and_set(std::uint32_t id) {
    if (use_hash_) {
      std::size_t slot = (id * 2654435761u) & kHashMask;
      std::uint32_t* table = hash_table_.get();
      while (true) {
        const std::uint32_t cur = table[slot];
        if (cur == id) return true;
        if (cur == kEmpty) {
          if (hash_count_ >= kHashMaxLoad) {
            spill_to_bitset();
            break;
          }
          table[slot] = id;
          ++hash_count_;
          return false;
        }
        slot = (slot + 1) & kHashMask;
      }
    }
    return bitset_test_and_set(id);
  }

 private:
  bool bitset_test_and_set(std::uint32_t id) {
    const std::uint32_t w = id >> 6;
    std::uint64_t& word = words_[w];
    const std::uint64_t bit = std::uint64_t{1} << (id & 63);
    if ((word & bit) != 0) return true;
    if (word == 0) marked_words_.push_back(w);
    word |= bit;
    return false;
  }

  void spill_to_bitset() {
    if (words_.empty()) {
      words_.assign((capacity_ + 63) / 64, 0);
      marked_words_.reserve(4096);
    }
    const std::uint32_t* table = hash_table_.get();
    for (std::size_t i = 0; i < kHashSize; ++i) {
      if (table[i] != kEmpty) bitset_test_and_set(table[i]);
    }
    use_hash_ = false;
  }

  std::size_t capacity_;
  bool hash_eligible_;
  bool use_hash_;
  std::size_t hash_count_ = 0;
  std::unique_ptr<std::uint32_t[]> hash_table_;
  std::vector<std::uint64_t> words_;
  std::vector<std::uint32_t> marked_words_;  // non-zero words marked in this search
};

// Recycles VisitedLists across queries so steady-state search does no O(n) allocation.
// Sharded across 8 cache-line-padded buckets to avoid global mutex contention under multi-threaded search.
class VisitedPool {
 public:
  explicit VisitedPool(std::size_t capacity) : capacity_(capacity) {}

  class Handle {
   public:
    Handle(VisitedPool& pool, std::size_t shard, std::unique_ptr<VisitedList> list)
        : pool_(pool), shard_(shard), list_(std::move(list)) {}
    ~Handle() { pool_.release(shard_, std::move(list_)); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    VisitedList* operator->() const noexcept { return list_.get(); }

   private:
    VisitedPool& pool_;
    std::size_t shard_;
    std::unique_ptr<VisitedList> list_;
  };

  Handle acquire() {
    const std::size_t shard = current_shard();
    std::unique_ptr<VisitedList> list;
    {
      std::lock_guard lock(shards_[shard].mutex);
      if (!shards_[shard].free.empty()) {
        list = std::move(shards_[shard].free.back());
        shards_[shard].free.pop_back();
      }
    }
    if (!list) list = std::make_unique<VisitedList>(capacity_);
    list->reset();
    return Handle(*this, shard, std::move(list));
  }

 private:
  static constexpr std::size_t kShards = 8;
  struct alignas(64) Shard {
    std::mutex mutex;
    std::vector<std::unique_ptr<VisitedList>> free;
  };

  static std::size_t current_shard() noexcept {
    thread_local const std::size_t s = [] {
      static std::atomic<std::size_t> next{0};
      return next.fetch_add(1, std::memory_order_relaxed) & (kShards - 1);
    }();
    return s;
  }

  void release(std::size_t shard, std::unique_ptr<VisitedList> list) {
    std::lock_guard lock(shards_[shard].mutex);
    shards_[shard].free.push_back(std::move(list));
  }

  std::size_t capacity_;
  Shard shards_[kShards];
};

}  // namespace epzero::detail
