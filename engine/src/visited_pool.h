#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace epzero::detail {

// Visited set for one search: one bit per node, so it stays small enough to live in the L2 cache
// (1M nodes: 128 KiB). The search then pays no cache miss to ask "seen it?", where the byte-per-
// node version (1 MiB for 1M nodes, 10 MiB for 10M) missed L2 on a large share of its checks
// (measured: ~8% of GloVe-100 search time). Clearing touches only the words of the nodes this
// search marked, a few thousand, unless it marked so many that clearing everything is cheaper.
class VisitedList {
 public:
  explicit VisitedList(std::size_t capacity) : words_((capacity + 63) / 64, 0) { marked_words_.reserve(1024); }

  void reset() {
    if (marked_words_.size() > words_.size() / 4) {
      std::fill(words_.begin(), words_.end(), 0);
    } else {
      for (const std::uint32_t w : marked_words_) words_[w] = 0;
    }
    marked_words_.clear();
  }

  // Marks `id` visited; returns true if it had already been visited in this search.
  // Only records a word index on its first bit set, avoiding duplicate pushes and reset shifts.
  bool test_and_set(std::uint32_t id) {
    const std::uint32_t w = id >> 6;
    std::uint64_t& word = words_[w];
    const std::uint64_t bit = std::uint64_t{1} << (id & 63);
    if ((word & bit) != 0) return true;
    if (word == 0) marked_words_.push_back(w);
    word |= bit;
    return false;
  }

 private:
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
