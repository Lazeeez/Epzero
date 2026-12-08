#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace epzero {

namespace detail {

// Persistent worker pool with guided chunk stealing: avoids per-call OS thread creation/join
// overhead (hundreds of microseconds on small search batches) and eliminates single-element
// atomic cache-line contention on high-core-count multi-socket servers.
class ParallelPool {
 public:
  static ParallelPool& instance() {
#ifdef _WIN32
    // Intentional process-lifetime singleton on Windows: joining std::threads in a static
    // destructor during DLL unload (Python .pyd exit) can deadlock on the Windows loader lock.
    static ParallelPool* pool = new ParallelPool();
    return *pool;
#else
    static ParallelPool pool;
    return pool;
#endif
  }

  static bool& in_worker() noexcept {
    thread_local bool inside = false;
    return inside;
  }

  template <typename Fn>
  void run(std::size_t begin, std::size_t end, std::size_t threads, Fn& fn) {
    // Nested parallel_for inside a pool worker runs inline to guarantee deadlock freedom.
    if (in_worker()) {
      for (std::size_t i = begin; i < end; ++i) fn(i);
      return;
    }

    std::unique_lock dispatch_lock(dispatch_mutex_);
    const std::size_t needed_workers = threads - 1;
    ensure_workers(needed_workers);

    std::atomic<std::size_t> next{begin};
    std::exception_ptr error;
    std::mutex error_lock;

    auto exec_chunks = [&] {
      while (true) {
        const std::size_t cur = next.load(std::memory_order_relaxed);
        if (cur >= end) break;
        const std::size_t rem = end - cur;
        const std::size_t chunk = std::max<std::size_t>(1, rem / (threads * 4));
        const std::size_t start = next.fetch_add(chunk, std::memory_order_relaxed);
        if (start >= end) break;
        const std::size_t stop = std::min(end, start + chunk);
        for (std::size_t i = start; i < stop; ++i) {
          try {
            fn(i);
          } catch (...) {
            std::lock_guard lock(error_lock);
            if (!error) error = std::current_exception();
            next.store(end, std::memory_order_relaxed);
            return;
          }
        }
      }
    };

    {
      std::lock_guard lock(state_mutex_);
      task_ = &exec_chunks;
      invoke_ = [](void* p) { (*static_cast<decltype(&exec_chunks)>(p))(); };
      active_workers_ = needed_workers;
      remaining_workers_.store(needed_workers, std::memory_order_relaxed);
      ++epoch_;
    }
    work_cv_.notify_all();

    // Calling thread participates directly so we never waste a core or wake an extra worker.
    in_worker() = true;
    exec_chunks();
    in_worker() = false;

    // Wait for all active workers to finish this epoch before returning.
    if (remaining_workers_.load(std::memory_order_acquire) != 0) {
      std::unique_lock lock(state_mutex_);
      done_cv_.wait(lock, [&] { return remaining_workers_.load(std::memory_order_acquire) == 0; });
    }
    {
      std::lock_guard lock(state_mutex_);
      task_ = nullptr;
      invoke_ = nullptr;
    }
    if (error) std::rethrow_exception(error);
  }

 private:
  ParallelPool() = default;

  ~ParallelPool() {
    {
      std::lock_guard lock(state_mutex_);
      stop_ = true;
      ++epoch_;
    }
    work_cv_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void ensure_workers(std::size_t count) {
    while (workers_.size() < count) {
      const std::size_t idx = workers_.size();
      workers_.emplace_back([this, idx] { worker_loop(idx); });
    }
  }

  void worker_loop(std::size_t idx) {
    std::uint64_t seen = 0;
    while (true) {
      void* task = nullptr;
      void (*invoke)(void*) = nullptr;
      {
        std::unique_lock lock(state_mutex_);
        work_cv_.wait(lock, [&] { return stop_ || (epoch_ != seen && idx < active_workers_); });
        if (stop_) return;
        seen = epoch_;
        task = task_;
        invoke = invoke_;
      }
      in_worker() = true;
      invoke(task);
      in_worker() = false;
      if (remaining_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard lock(state_mutex_);
        done_cv_.notify_one();
      }
    }
  }

  std::mutex dispatch_mutex_;
  std::mutex state_mutex_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  std::vector<std::thread> workers_;
  void* task_ = nullptr;
  void (*invoke_)(void*) = nullptr;
  std::size_t active_workers_ = 0;
  std::atomic<std::size_t> remaining_workers_{0};
  std::uint64_t epoch_ = 0;
  bool stop_ = false;
};

}  // namespace detail

// Runs fn(i) for every i in [begin, end) on up to `threads` threads (0 = hardware concurrency),
// using a persistent worker pool with guided chunk stealing so small batches avoid OS thread
// spawn latency and large sweeps avoid atomic contention. The first exception thrown by any
// worker stops the remaining work and is rethrown to the caller.
template <typename Fn>
void parallel_for(std::size_t begin, std::size_t end, std::size_t threads, Fn fn) {
  if (begin >= end) return;
  if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
  threads = std::min(threads, end - begin);
  if (threads <= 1) {
    for (std::size_t i = begin; i < end; ++i) fn(i);
    return;
  }
#ifdef __EMSCRIPTEN__
  // Emscripten uses a fixed-size Web Worker pthread pool (-sPTHREAD_POOL_SIZE) and already pools
  // underlying workers internally. Pinning persistent std::threads in a static singleton starves
  // other callers (compute_ground_truth, RecallGuard, concurrent tests) and deadlocks. Spawn and
  // join per call instead, with a thread-local guard so nested calls run inline.
  thread_local bool in_wasm_worker = false;
  if (in_wasm_worker) {
    for (std::size_t i = begin; i < end; ++i) fn(i);
    return;
  }
  std::atomic<std::size_t> next{begin};
  std::exception_ptr error;
  std::mutex error_lock;
  auto worker = [&] {
    in_wasm_worker = true;
    while (true) {
      const std::size_t cur = next.load(std::memory_order_relaxed);
      if (cur >= end) break;
      const std::size_t rem = end - cur;
      const std::size_t chunk = std::max<std::size_t>(1, rem / (threads * 4));
      const std::size_t start = next.fetch_add(chunk, std::memory_order_relaxed);
      if (start >= end) break;
      const std::size_t stop = std::min(end, start + chunk);
      for (std::size_t i = start; i < stop; ++i) {
        try {
          fn(i);
        } catch (...) {
          std::lock_guard lock(error_lock);
          if (!error) error = std::current_exception();
          next.store(end, std::memory_order_relaxed);
          in_wasm_worker = false;
          return;
        }
      }
    }
    in_wasm_worker = false;
  };
  std::vector<std::thread> pool;
  pool.reserve(threads - 1);
  for (std::size_t t = 1; t < threads; ++t) pool.emplace_back(worker);
  worker();
  for (auto& t : pool) t.join();
  if (error) std::rethrow_exception(error);
#else
  detail::ParallelPool::instance().run(begin, end, threads, fn);
#endif
}

}  // namespace epzero
