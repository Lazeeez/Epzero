#include "epzero/recall.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace epzero {

namespace {
std::uint64_t splitmix64(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
}  // namespace

RecallMonitor::RecallMonitor(const HnswIndex& index, Options options)
    : index_(index),
      options_(options),
      // Each query is sampled with probability sample_rate by hashing its arrival number: lock-free like
      // every-n-th sampling, but traffic that repeats with a period (a probe every 100th request) cannot line
      // up with it and be over- or under-sampled.
      threshold_(options.sample_rate <= 0.0   ? 0
                 : options.sample_rate >= 1.0 ? std::numeric_limits<std::uint64_t>::max()
                                              : static_cast<std::uint64_t>(options.sample_rate * 18446744073709551616.0)),
      worker_([this] { run(); }) {}

bool RecallMonitor::sampled() noexcept {
  const std::uint64_t n = seen_.fetch_add(1, std::memory_order_relaxed);
  if (threshold_ == 0) return false;
  return threshold_ == std::numeric_limits<std::uint64_t>::max() || splitmix64(n) < threshold_;
}

RecallMonitor::~RecallMonitor() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  worker_.join();
}

void RecallMonitor::observe(const float* query, std::size_t k, const std::vector<SearchResult>& results,
                            const SearchFilter* filter, const std::string& segment) {
  if (k == 0 || !sampled()) return;
  auto owned = filter != nullptr ? std::make_shared<const SearchFilter>(*filter) : nullptr;
  Pending pending{std::vector<float>(query, query + index_.params().dim), k, {}, std::move(owned), segment};
  pending.returned.reserve(results.size());
  for (const auto& r : results) pending.returned.push_back(r.label);
  {
    std::lock_guard lock(mutex_);
    if (queue_.size() >= options_.queue) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    queue_.push_back(std::move(pending));
  }
  wake_.notify_one();
}

void RecallMonitor::observe(const float* query, std::size_t k, const std::vector<SearchResult>& results,
                            std::shared_ptr<const SearchFilter> filter, const std::string& segment) {
  if (k == 0 || !sampled()) return;
  Pending pending{std::vector<float>(query, query + index_.params().dim), k, {}, std::move(filter), segment};
  pending.returned.reserve(results.size());
  for (const auto& r : results) pending.returned.push_back(r.label);
  {
    std::lock_guard lock(mutex_);
    if (queue_.size() >= options_.queue) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    queue_.push_back(std::move(pending));
  }
  wake_.notify_one();
}

void RecallMonitor::run() {
  for (;;) {
    Pending job;
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [&] { return stop_ || !queue_.empty(); });
      if (stop_) return;
      job = std::move(queue_.front());
      queue_.pop_front();
      busy_ = true;
    }
    const SearchFilter* filter = job.filter.get();
    // Hold the caller's shared index lock (if provided) so concurrent index growth/reserve waits cleanly.
    std::shared_lock<std::shared_mutex> index_guard;
    if (options_.index_lock != nullptr) index_guard = std::shared_lock<std::shared_mutex>(*options_.index_lock);
    // The reference re-scores its whole beam exactly: with a walk on principal directions the default
    // re-rank (2 x k) would leave the "truth" itself approximate.
    const auto exact = options_.reference_ef == 0
                           ? index_.exact_search(job.query.data(), job.k, filter)
                           : index_.search(job.query.data(), job.k,
                                           {.ef = options_.reference_ef, .rerank = options_.reference_ef, .filter = filter});
    if (index_guard.owns_lock()) index_guard.unlock();
    std::size_t hits = 0;
    for (const auto& truth : exact) {
      if (std::find(job.returned.begin(), job.returned.end(), truth.label) != job.returned.end()) ++hits;
    }
    // Fewer than k exact answers (a small filter): recall is over the ones that exist.
    const double recall = exact.empty() ? 1.0 : static_cast<double>(hits) / static_cast<double>(exact.size());
    std::function<void(const std::string&)> callback;
    {
      std::lock_guard lock(mutex_);
      auto& window = windows_[job.segment];
      window.push_back(recall);
      if (window.size() > options_.window) window.pop_front();
      busy_ = false;
      callback = callback_;
    }
    checked_.fetch_add(1, std::memory_order_relaxed);
    if (callback) callback(job.segment);
    idle_.notify_all();
  }
}

RecallEstimate RecallMonitor::estimate_locked(const std::deque<double>& window) const {
  RecallEstimate out;
  out.samples = window.size();
  if (window.empty()) return out;
  double sum = 0.0;
  for (const double r : window) sum += r;
  const double n = static_cast<double>(window.size());
  const double p = sum / n;
  // Empirical-variance interval with Wilson boundary correction: uses the observed per-query
  // variance for continuous recall@k values in [0, 1] instead of inflating to Bernoulli p(1-p),
  // while preserving non-degenerate Wilson bounds when every sample is 0 or 1.
  double var = p * (1.0 - p);
  if (window.size() > 1) {
    double sq = 0.0;
    for (const double r : window) {
      const double diff = r - p;
      sq += diff * diff;
    }
    var = sq / static_cast<double>(window.size() - 1);
  }
  const double z2 = options_.z * options_.z;
  const double center = (p + z2 / (2 * n)) / (1 + z2 / n);
  const double half = options_.z * std::sqrt(var / n + z2 / (4 * n * n)) / (1 + z2 / n);
  out.recall = p;
  out.lower = std::max(0.0, center - half);
  out.upper = std::min(1.0, center + half);
  return out;
}

RecallEstimate RecallMonitor::estimate(const std::string& segment) const {
  std::lock_guard lock(mutex_);
  const auto it = windows_.find(segment);
  return it == windows_.end() ? RecallEstimate{} : estimate_locked(it->second);
}

std::vector<std::pair<std::string, RecallEstimate>> RecallMonitor::segments() const {
  std::lock_guard lock(mutex_);
  std::vector<std::pair<std::string, RecallEstimate>> out;
  for (const auto& [name, window] : windows_) out.emplace_back(name, estimate_locked(window));
  return out;
}

void RecallMonitor::reset(const std::string& segment) {
  std::lock_guard lock(mutex_);
  windows_[segment].clear();
}

void RecallMonitor::drain() {
  std::unique_lock lock(mutex_);
  idle_.wait(lock, [&] { return queue_.empty() && !busy_; });
}

void RecallMonitor::on_sample(std::function<void(const std::string& segment)> callback) {
  std::lock_guard lock(mutex_);
  callback_ = std::move(callback);
}

// ---------------------------------------------------------------------------------------------

RecallGuard::RecallGuard(const HnswIndex& index, Options options)
    : index_(index), options_(options), monitor_(index, options.monitor) {
  for (auto& s : states_) s.ef.store(options_.initial_ef, std::memory_order_relaxed);
  monitor_.on_sample([this](const std::string& segment) { adjust(segment); });
}

std::size_t RecallGuard::segment_index(const SearchFilter* filter) noexcept {
  if (filter == nullptr) return 0;
  // Bands by decade of selectivity: within a band, recall at a given ef behaves alike.
  const double s = filter->selectivity();
  if (s >= 0.5) return 1;
  if (s >= 0.1) return 2;
  if (s >= 0.01) return 3;
  return 4;
}

const char* RecallGuard::segment_name(std::size_t idx) noexcept {
  static constexpr const char* kNames[kNumSegments] = {
      "unfiltered",
      "filtered: over 50%",
      "filtered: 10-50%",
      "filtered: 1-10%",
      "filtered: under 1%",
  };
  return kNames[idx];
}

std::string RecallGuard::segment_of(const SearchFilter* filter) { return segment_name(segment_index(filter)); }

std::vector<SearchResult> RecallGuard::search(const float* query, std::size_t k, const SearchFilter* filter,
                                              SearchStats* stats) {
  const std::size_t idx = segment_index(filter);
  State& s = states_[idx];
  if (!s.active.load(std::memory_order_relaxed)) s.active.store(true, std::memory_order_relaxed);
  const std::size_t ef = s.ef.load(std::memory_order_relaxed);
  // Patience at a third of the cap: the best trade-off measured on GloVe-100 (the cap then only
  // stops the hardest queries).
  const std::size_t patience = options_.per_query && filter == nullptr ? std::max<std::size_t>(1, ef / 3) : 0;
  // The index's own re-rank settings (see IndexProfile): the guard moves only the beam width.
  const IndexProfile& profile = index_.profile();
  auto results = index_.search(query, k, {.ef = ef, .patience = patience, .rerank = profile.rerank,
                                          .rerank_z = profile.rerank_z, .stats = stats, .filter = filter});
  monitor_.observe(query, k, results, filter, segment_name(idx));
  return results;
}

std::vector<SearchResult> RecallGuard::search(const float* query, std::size_t k,
                                              std::shared_ptr<const SearchFilter> filter, SearchStats* stats) {
  const SearchFilter* raw = filter.get();
  const std::size_t idx = segment_index(raw);
  State& s = states_[idx];
  if (!s.active.load(std::memory_order_relaxed)) s.active.store(true, std::memory_order_relaxed);
  const std::size_t ef = s.ef.load(std::memory_order_relaxed);
  const std::size_t patience = options_.per_query && raw == nullptr ? std::max<std::size_t>(1, ef / 3) : 0;
  const IndexProfile& profile = index_.profile();
  auto results = index_.search(query, k, {.ef = ef, .patience = patience, .rerank = profile.rerank,
                                          .rerank_z = profile.rerank_z, .stats = stats, .filter = raw});
  monitor_.observe(query, k, results, std::move(filter), segment_name(idx));
  return results;
}

void RecallGuard::adjust(const std::string& segment) {
  const RecallEstimate e = monitor_.estimate(segment);
  if (e.samples < options_.min_samples) return;
  std::size_t idx = 0;
  for (; idx < kNumSegments; ++idx) {
    if (segment == segment_name(idx)) break;
  }
  if (idx == kNumSegments) return;
  State& s = states_[idx];
  const std::size_t ef = s.ef.load(std::memory_order_relaxed);
  std::size_t next = ef;
  // Widen as soon as measured recall falls short; narrow only when even the interval's lower end
  // clears the target by the margin; otherwise hold. Widening on the lower bound alone would react
  // to uncertainty rather than to recall (a fresh window's interval is wide) and over-provision.
  if (e.recall < options_.target) {
    next = std::min(options_.max_ef, std::max(ef + 1, ef * 3 / 2));  // short of the target: widen fast
  } else if (e.lower >= options_.target + options_.margin) {
    next = std::max(options_.min_ef, ef * 7 / 8);  // comfortably above: narrow gently
  }
  if (next == ef) return;
  s.ef.store(next, std::memory_order_relaxed);
  s.changes.fetch_add(1, std::memory_order_relaxed);
  monitor_.reset(segment);  // the old samples describe the old beam width
}

std::vector<RecallGuard::Segment> RecallGuard::report() const {
  std::vector<Segment> out;
  for (std::size_t idx = 0; idx < kNumSegments; ++idx) {
    if (!states_[idx].active.load(std::memory_order_relaxed)) continue;
    const std::string name = segment_name(idx);
    out.push_back({name, states_[idx].ef.load(std::memory_order_relaxed),
                   states_[idx].changes.load(std::memory_order_relaxed), monitor_.estimate(name)});
  }
  return out;
}

}  // namespace epzero
