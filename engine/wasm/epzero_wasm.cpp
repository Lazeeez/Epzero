// Embind bindings for the in-browser benchmark lab. The whole workload (data generation, exact
// ground truth, parallel index build, ef sweeps) runs inside WebAssembly, so the page measures
// the engine rather than JavaScript. Designed to be driven from a Web Worker: long calls block.

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if EPZERO_WASM_LAB_AUTO
#include "epzero/auto.h"
#endif
#include "epzero/brute_force.h"
#include "epzero/dataset.h"
#include "epzero/hnsw.h"
#include "epzero/parallel.h"
#include "epzero/text.h"

using emscripten::val;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <typename T>
val copy_to_js(const char* type, const std::vector<T>& data) {
  // Constructing a typed array from a view copies it out of the WASM heap; the view itself would
  // be invalidated as soon as the heap grows.
  return val::global(type).new_(emscripten::typed_memory_view(data.size(), data.data()));
}

double percentile(std::vector<double> values, double p) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  return values[static_cast<std::size_t>(p * static_cast<double>(values.size() - 1))];
}

class Lab {
 public:
  // Clustered synthetic vectors, generated inside WASM (no download).
  double generate(std::size_t n, std::size_t num_queries, std::size_t dim, std::size_t clusters, double seed) {
    const auto start = Clock::now();
    auto data = epzero::make_clustered(n, num_queries, dim, clusters, static_cast<std::uint64_t>(seed));
    base_ = std::move(data.base);
    queries_ = std::move(data.queries);
    metric_ = epzero::Metric::L2;
    truth_.clear();
    index_.reset();
    return ms_since(start);
  }

  // The visitor's own vectors. These return views of n x dim floats inside WebAssembly memory for
  // the worker to fill: the base first, then the queries (a view dies when the heap grows, and
  // allocating the queries can grow it). use_metric() then readies them.
  val base_buffer(std::size_t n, std::size_t dim) {
    queries_ = {};
    truth_.clear();
    index_.reset();
    base_ = {n, dim, std::vector<float>(n * dim)};
    return val(emscripten::typed_memory_view(base_.data.size(), base_.data.data()));
  }
  val query_buffer(std::size_t n) {
    require_data();
    queries_ = {n, base_.dim, std::vector<float>(n * base_.dim)};
    return val(emscripten::typed_memory_view(queries_.data.size(), queries_.data.data()));
  }
  // "l2", "ip" (1 - dot) or "cosine": unit-normalizes every vector once, then scores 1 - dot,
  // which ranks exactly as cosine distance does.
  double use_metric(const std::string& metric) {
    const auto start = Clock::now();
    truth_.clear();
    index_.reset();
    if (metric == "cosine") {
      for (std::size_t i = 0; i < base_.n; ++i) epzero::normalize(base_.data.data() + i * base_.dim, base_.dim);
      for (std::size_t i = 0; i < queries_.n; ++i) epzero::normalize(queries_.data.data() + i * queries_.dim, queries_.dim);
      metric_ = epzero::Metric::InnerProduct;
    } else if (metric == "ip") {
      metric_ = epzero::Metric::InnerProduct;
    } else if (metric == "l2") {
      metric_ = epzero::Metric::L2;
    } else {
      throw std::invalid_argument("metric must be l2, ip or cosine");
    }
    return ms_since(start);
  }

  double compute_truth(std::size_t k, std::size_t threads) {
    require_data();
    const auto start = Clock::now();
    truth_ = epzero::compute_ground_truth(base_.data.data(), base_.n, base_.dim, queries_.data.data(), queries_.n, k,
                                        metric_, threads);
    truth_k_ = k;
    return ms_since(start);
  }

  void begin_build(std::size_t M, std::size_t ef_construction) {
    require_data();
    index_ = std::make_unique<epzero::HnswIndex>(epzero::HnswParams{
        .dim = base_.dim, .metric = metric_, .max_elements = base_.n, .M = M,
        .ef_construction = ef_construction});
    built_ = 0;
    build_ms_ = 0.0;
  }

  // Inserts the next `count` vectors on `threads` threads and returns the total inserted, so the
  // worker can report progress between steps.
  std::size_t build_step(std::size_t count, std::size_t threads) {
    require_index();
    const std::size_t end = std::min(base_.n, built_ + count);
    const auto start = Clock::now();
    epzero::parallel_for(built_, end, threads, [&](std::size_t i) { index_->add(i, base_.row(i)); });
    build_ms_ += ms_since(start);
    built_ = end;
    return built_;
  }

#if EPZERO_WASM_LAB_AUTO
  // epzero.build() in the browser: the index configured for this data and this machine, as the Python
  // package does it (8-bit codes, principal directions, build passes, re-rank, calibrated beam width,
  // prefetch timed here). Returns every choice with its reason, and what calibration measured.
  val auto_build(double recall, std::size_t k, std::size_t threads) {
    require_data();
    epzero::AutoOptions options;
    options.metric = metric_;
    options.recall = static_cast<float>(recall);
    options.k = k;
    options.threads = threads;
    const auto start = Clock::now();
    index_ = epzero::build_auto(base_.data.data(), nullptr, base_.n, base_.dim, options);
    build_ms_ = ms_since(start);
    built_ = base_.n;
    const epzero::HnswParams& p = index_->params();
    const epzero::IndexProfile& profile = index_->profile();
    val out = val::object();
    out.set("buildMs", build_ms_);
    out.set("quantization", std::string(p.quantization == epzero::Quantization::SQ8 ? "sq8" : p.quantization == epzero::Quantization::RaBitQ ? "rabitq" : "none"));
    out.set("M", p.M);
    out.set("efConstruction", p.ef_construction);
    out.set("navDim", p.nav_dim);
    out.set("ef", profile.ef);
    out.set("rerank", profile.rerank == 0 ? 2 * profile.k : profile.rerank);
    out.set("recallTarget", profile.recall_target);
    out.set("recallMeasured", profile.recall_measured);
    out.set("refined", profile.refined);
    out.set("machine", profile.machine);
    val notes = val::array();
    for (const auto& [setting, why] : profile.notes) {
      val note = val::object();
      note.set("setting", setting);
      note.set("why", why);
      notes.call<void>("push", note);
    }
    out.set("notes", notes);
    return out;
  }
#endif

  // One ef setting over every query, single-threaded: recall, throughput, latency percentiles. The
  // re-rank is the index's own (an automatic index's calibrated one; 2 x k for one built by hand).
  val sweep(std::size_t ef, std::size_t k) const {
    require_index();
    std::vector<double> latencies(queries_.n);
    std::vector<std::vector<epzero::SearchResult>> results(queries_.n);
    std::size_t distances = 0;
    const std::size_t rerank = index_->profile().rerank;
    const float rerank_z = index_->profile().rerank_z;
    const auto start = Clock::now();
    for (std::size_t q = 0; q < queries_.n; ++q) {
      epzero::SearchStats stats;
      const auto t0 = Clock::now();
      results[q] = index_->search(queries_.row(q), k, {.ef = ef, .rerank = rerank, .rerank_z = rerank_z, .stats = &stats});
      latencies[q] = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
      distances += stats.distance_computations;
    }
    // A tiny workload can finish inside the browser's coarsened clock tick: never divide by zero.
    const double total_ms = std::max(ms_since(start), 0.01);
    val out = val::object();
    out.set("ef", ef);
    out.set("recall", truth_.empty() ? -1.0 : epzero::recall_at_k(results, truth_, std::min(k, truth_k_)));
    out.set("qps", 1000.0 * static_cast<double>(queries_.n) / total_ms);
    out.set("p50Us", percentile(latencies, 0.5));
    out.set("p99Us", percentile(latencies, 0.99));
    out.set("distancesPerQuery", static_cast<double>(distances) / static_cast<double>(queries_.n));
    return out;
  }

  // Exact search throughput on up to `max_queries` queries, single-threaded.
  double brute_force_qps(std::size_t k, std::size_t max_queries) const {
    require_data();
    const std::size_t n = std::min(max_queries, queries_.n);
    const auto start = Clock::now();
    for (std::size_t q = 0; q < n; ++q) {
      (void)epzero::brute_force_search(base_.data.data(), base_.n, base_.dim, queries_.row(q), k, metric_);
    }
    return 1000.0 * static_cast<double>(n) / std::max(ms_since(start), 0.01);
  }

  // Nanoseconds per L2 distance call for the SIMD128 kernel vs the scalar one.
  val kernel_bench(std::size_t dim) const {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    constexpr std::size_t kRows = 16;
    constexpr std::size_t kCalls = 400'000;
    std::vector<float> data(kRows * dim);
    for (float& x : data) x = uniform(rng);
    auto time = [&](epzero::DistanceFn fn) {
      volatile float sink = 0.0f;
      float acc = 0.0f;
      const auto start = Clock::now();
      for (std::size_t i = 0; i < kCalls; ++i) {
        acc += fn(data.data() + (i % kRows) * dim, data.data() + ((i * 7 + 3) % kRows) * dim, dim);
      }
      const double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / kCalls;
      sink = acc;
      (void)sink;
      return ns;
    };
    val out = val::object();
    out.set("dim", dim);
    out.set("scalarNs", time(epzero::get_distance_fn(epzero::Metric::L2, epzero::SimdLevel::Scalar)));
    out.set("simdNs", time(epzero::get_distance_fn(epzero::Metric::L2)));
    return out;
  }

  val info() const {
    val out = val::object();
    out.set("simd", std::string(epzero::to_string(epzero::active_simd_level())));
    out.set("threads", std::thread::hardware_concurrency());
    out.set("n", base_.n);
    out.set("dim", base_.dim);
    out.set("queries", queries_.n);
    out.set("built", built_);
    out.set("buildMs", build_ms_);
    if (index_) {
      out.set("maxLevel", index_->max_level());
      out.set("memoryBytes", static_cast<double>(index_->memory_bytes()));
    }
    return out;
  }

 private:
  void require_data() const {
    if (base_.n == 0) throw std::logic_error("generate() first");
  }
  void require_index() const {
    if (!index_) throw std::logic_error("begin_build() first");
  }

  epzero::Dataset base_;
  epzero::Dataset queries_;
  epzero::Metric metric_ = epzero::Metric::L2;
  std::vector<std::vector<std::uint32_t>> truth_;
  std::size_t truth_k_ = 0;
  std::unique_ptr<epzero::HnswIndex> index_;
  std::size_t built_ = 0;
  double build_ms_ = 0.0;
};

// Converts a search trace into columns (struct of arrays) plus results, for cheap transfer to JS.
val trace_to_js(const epzero::SearchTrace& trace, const std::vector<epzero::SearchResult>& results,
                const epzero::SearchStats& stats, double micros) {
  const std::size_t n = trace.events.size();
  std::vector<std::uint8_t> layer(n), accepted(n);
  std::vector<std::uint32_t> from(n), to(n);
  std::vector<float> distance(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& e = trace.events[i];
    layer[i] = static_cast<std::uint8_t>(e.layer);
    from[i] = static_cast<std::uint32_t>(e.from);
    to[i] = static_cast<std::uint32_t>(e.to);
    distance[i] = e.distance;
    accepted[i] = e.accepted ? 1 : 0;
  }
  std::vector<std::uint32_t> labels;
  std::vector<float> scores;
  for (const auto& r : results) {
    labels.push_back(static_cast<std::uint32_t>(r.label));
    scores.push_back(r.distance);
  }
  val out = val::object();
  out.set("entryLabel", static_cast<std::uint32_t>(trace.entry_label));
  out.set("entryLayer", trace.entry_layer);
  out.set("layer", copy_to_js("Uint8Array", layer));
  out.set("from", copy_to_js("Uint32Array", from));
  out.set("to", copy_to_js("Uint32Array", to));
  out.set("distance", copy_to_js("Float32Array", distance));
  out.set("accepted", copy_to_js("Uint8Array", accepted));
  out.set("results", copy_to_js("Uint32Array", labels));
  out.set("resultDistances", copy_to_js("Float32Array", scores));
  out.set("distanceComputations", stats.distance_computations);
  out.set("micros", micros);
  return out;
}

// Top level of every node (0 = base layer only) and each layer's links as a flat
// [a0, b0, a1, b1, ...] list with every undirected edge once.
val levels_of(const epzero::HnswIndex& index, std::size_t n) {
  std::vector<std::uint8_t> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::uint8_t>(index.level_of(i));
  return copy_to_js("Uint8Array", out);
}

val edges_of(const epzero::HnswIndex& index, std::size_t n, int layer) {
  std::vector<std::uint32_t> pairs;
  for (std::size_t i = 0; i < n; ++i) {
    if (index.level_of(i) < layer) continue;
    for (const std::uint64_t j : index.neighbors_of(i, layer)) {
      // Keep an edge once: from the lower id, or from either end if the link is one-way.
      const auto back = index.neighbors_of(j, layer);
      const bool mutual = std::find(back.begin(), back.end(), i) != back.end();
      if (!mutual || i < j) {
        pairs.push_back(static_cast<std::uint32_t>(i));
        pairs.push_back(static_cast<std::uint32_t>(j));
      }
    }
  }
  return copy_to_js("Uint32Array", pairs);
}

// A real dataset for the visualizer: int8 vectors with per-dimension scales (as exported by
// pipeline/build_dataset.py), indexed with cosine distance. Labels are row numbers. The
// dequantized, normalized vectors are kept so every search can also be checked against an exact
// scan, which the page shows next to the HNSW result.
// Keyword search over the photos' captions (BM25), the keyword half of hybrid search. Kept apart
// from Collection, which is reloaded each time more of the vectors arrive.
class Keywords {
 public:
  // One caption per photo, newline-separated, line i belonging to photo i.
  std::size_t set(const std::string& texts) {
    index_ = epzero::TextIndex();
    std::size_t label = 0, start = 0;
    while (start <= texts.size()) {
      const std::size_t end = std::min(texts.find('\n', start), texts.size());
      if (end > start) index_.add(label, std::string_view(texts).substr(start, end - start));
      ++label;
      start = end + 1;
    }
    return index_.size();
  }
  const epzero::TextIndex& index() const noexcept { return index_; }

 private:
  epzero::TextIndex index_;
};

class Collection {
 public:
  void load(const val& int8_vectors, const val& scales, std::size_t dim) {
    const auto codes = emscripten::convertJSArrayToNumberVector<std::int8_t>(int8_vectors);
    const auto scale = emscripten::convertJSArrayToNumberVector<float>(scales);
    if (dim == 0 || scale.size() != dim || codes.size() % dim != 0) throw std::invalid_argument("bad vector data");
    dim_ = dim;
    n_ = codes.size() / dim;
    floats_.resize(codes.size());
    for (std::size_t i = 0; i < codes.size(); ++i) floats_[i] = codes[i] * (scale[i % dim] / 127.0f);
    for (std::size_t i = 0; i < n_; ++i) epzero::normalize(floats_.data() + i * dim_, dim_);
    index_.reset();
    built_ = 0;
    clear_filter();
  }

  void begin_build(std::size_t M, std::size_t ef_construction) {
    if (n_ == 0) throw std::logic_error("load() first");
    index_ = std::make_unique<epzero::HnswIndex>(epzero::HnswParams{
        .dim = dim_, .metric = epzero::Metric::Cosine, .max_elements = n_, .M = M, .ef_construction = ef_construction});
    built_ = 0;
    clear_filter();
  }

  // Loads a prebuilt graph (HnswIndex::export_graph bytes) for the loaded vectors instead of
  // building one: milliseconds instead of seconds, which matters most on phones.
  void load_graph(const val& bytes, std::size_t M, std::size_t ef_construction) {
    if (n_ == 0) throw std::logic_error("load() first");
    const auto data = emscripten::convertJSArrayToNumberVector<std::uint8_t>(bytes);
    index_ = epzero::HnswIndex::import_graph(
        epzero::HnswParams{.dim = dim_, .metric = epzero::Metric::Cosine, .max_elements = n_, .M = M,
                         .ef_construction = ef_construction},
        floats_.data(), n_, data.data(), data.size());
    built_ = index_->size();
    clear_filter();
  }

  std::size_t build_step(std::size_t count, std::size_t threads) {
    if (!index_) throw std::logic_error("begin_build() first");
    const std::size_t end = std::min(n_, built_ + count);
    epzero::parallel_for(built_, end, threads, [&](std::size_t i) { index_->add(i, vector(i)); });
    built_ = end;
    return built_;
  }

  val levels() const {
    require_index();
    return levels_of(*index_, built_);
  }

  val edges(int layer) const {
    require_index();
    return edges_of(*index_, built_, layer);
  }

  val search(const val& query, std::size_t k, std::size_t ef) const {
    const auto q = emscripten::convertJSArrayToNumberVector<float>(query);
    if (q.size() != dim_) throw std::invalid_argument("query has the wrong dimension");
    return traced(q.data(), k, ef);
  }

  // Restricts every following search to these labels (photo ids); null removes the filter. The
  // engine picks how to honor it per query (exact scan, inline or two-hop graph walk) and reports
  // its choice with each result.
  val set_filter(const val& labels) {
    require_index();
    if (labels.isNull() || labels.isUndefined()) {
      clear_filter();
    } else {
      const auto ids = emscripten::convertJSArrayToNumberVector<std::uint32_t>(labels);
      std::vector<std::uint64_t> wide(ids.begin(), ids.end());
      filter_ = index_->make_filter(wide.data(), wide.size());
      allowed_.assign(ids.begin(), ids.end());
      std::sort(allowed_.begin(), allowed_.end());
      allowed_.erase(std::unique(allowed_.begin(), allowed_.end()), allowed_.end());
    }
    val out = val::object();
    out.set("allowed", filter_ ? filter_->allowed() : built_);
    out.set("selectivity", filter_ ? filter_->selectivity() : 1.0);
    return out;
  }

  // Why `label` is or isn't among a search's results (with the current filter): for "why isn't
  // this photo here?" in the playground.
  val explain(const val& query, std::size_t k, std::size_t label, std::size_t ef) const {
    const auto q = emscripten::convertJSArrayToNumberVector<float>(query);
    if (q.size() != dim_) throw std::invalid_argument("query has the wrong dimension");
    return explained(q.data(), k, label, ef);
  }

  val explain_by_id(std::size_t id, std::size_t k, std::size_t label, std::size_t ef) const {
    if (id >= n_) throw std::out_of_range("id out of range");
    return explained(vector(id), k, label, ef);
  }

  // Hybrid search: the traced vector search, as search() returns it (its walk, timing and exact
  // comparison stay those of the vector search), plus `hybrid`: the vector candidates and the
  // keyword matches for `words` merged by reciprocal rank fusion, with where each result came from.
  val hybrid_search(const val& query, const Keywords& keywords, const std::string& words, std::size_t k, std::size_t ef) const {
    const auto q = emscripten::convertJSArrayToNumberVector<float>(query);
    if (q.size() != dim_) throw std::invalid_argument("query has the wrong dimension");
    val out = traced(q.data(), k, ef);

    const auto start = Clock::now();
    const std::size_t candidates = std::max<std::size_t>(k, 30);
    const epzero::SearchFilter* filter = filter_ ? &*filter_ : nullptr;
    const auto by_vector = index_->search(q.data(), candidates, {.ef = std::max(ef, candidates), .filter = filter});
    // Keyword matches honor the same filter (and only photos already in the index).
    std::vector<epzero::SearchResult> by_words;
    for (const auto& r : keywords.index().search(words, filter ? 4 * candidates : candidates)) {
      if (r.label >= built_) continue;
      if (filter && !std::binary_search(allowed_.begin(), allowed_.end(), static_cast<std::uint32_t>(r.label))) continue;
      by_words.push_back(r);
      if (by_words.size() == candidates) break;
    }
    const auto fused = epzero::fuse_rankings({by_vector, by_words}, k);
    const double micros = std::chrono::duration<double, std::micro>(Clock::now() - start).count();

    static const epzero::DistanceFn dist = epzero::get_distance_fn(epzero::Metric::Cosine);
    const auto in = [](const std::vector<epzero::SearchResult>& list, std::uint64_t label) {
      return std::any_of(list.begin(), list.end(), [&](const epzero::SearchResult& r) { return r.label == label; });
    };
    std::vector<std::uint32_t> labels;
    std::vector<float> distances;
    std::vector<std::uint8_t> from_words, from_vector;
    for (const auto& r : fused) {
      labels.push_back(static_cast<std::uint32_t>(r.label));
      distances.push_back(dist(q.data(), vector(r.label), dim_));  // the photo's own cosine distance
      from_words.push_back(in(by_words, r.label) ? 1 : 0);
      from_vector.push_back(in(by_vector, r.label) ? 1 : 0);
    }
    val hybrid = val::object();
    hybrid.set("results", copy_to_js("Uint32Array", labels));
    hybrid.set("distances", copy_to_js("Float32Array", distances));
    hybrid.set("fromWords", copy_to_js("Uint8Array", from_words));
    hybrid.set("fromVector", copy_to_js("Uint8Array", from_vector));
    hybrid.set("matches", by_words.size());
    hybrid.set("micros", micros);
    out.set("hybrid", hybrid);
    return out;
  }

  // "More like this": search with a stored photo's own vector.
  val search_by_id(std::size_t id, std::size_t k, std::size_t ef) const {
    if (id >= n_) throw std::out_of_range("id out of range");
    return traced(vector(id), k, ef);
  }

  // Recall@k and single-thread throughput of the current graph, for the "tune and rebuild" panel.
  // Queries are midpoints of two random photos (normalized), so they are not in the index and
  // can't trivially find themselves. Exact answers come from a parallel brute-force scan.
  val evaluate(std::size_t samples, std::size_t k, std::size_t ef, std::size_t threads) const {
    require_index();
    std::mt19937_64 rng(1234);
    std::uniform_int_distribution<std::size_t> pick(0, built_ - 1);
    std::vector<float> queries(samples * dim_);
    for (std::size_t s = 0; s < samples; ++s) {
      const float* a = vector(pick(rng));
      const float* b = vector(pick(rng));
      float* q = queries.data() + s * dim_;
      for (std::size_t d = 0; d < dim_; ++d) q[d] = a[d] + b[d];
      epzero::normalize(q, dim_);
    }
    std::vector<std::vector<epzero::SearchResult>> truth(samples);
    epzero::parallel_for(0, samples, threads, [&](std::size_t s) {
      truth[s] = epzero::brute_force_search(floats_.data(), built_, dim_, queries.data() + s * dim_, k, epzero::Metric::Cosine);
    });

    std::size_t hits = 0;
    double distances = 0;
    const auto start = Clock::now();
    for (std::size_t s = 0; s < samples; ++s) {
      epzero::SearchStats stats;
      const auto found = index_->search(queries.data() + s * dim_, k, {.ef = ef, .stats = &stats});
      distances += static_cast<double>(stats.distance_computations);
      for (const auto& r : found) {
        for (const auto& t : truth[s]) {
          if (t.label == r.label) {
            ++hits;
            break;
          }
        }
      }
    }
    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    val out = val::object();
    out.set("recall", static_cast<double>(hits) / static_cast<double>(samples * k));
    out.set("qps", static_cast<double>(samples) / std::max(seconds, 1e-9));
    out.set("distancesPerQuery", distances / static_cast<double>(samples));
    return out;
  }

  val info() const {
    val out = val::object();
    out.set("count", n_);
    out.set("dim", dim_);
    out.set("built", built_);
    if (index_) {
      out.set("maxLevel", index_->max_level());
      out.set("memoryBytes", static_cast<double>(index_->memory_bytes()));
    }
    return out;
  }

 private:
  const float* vector(std::size_t i) const { return floats_.data() + i * dim_; }

  void clear_filter() {
    filter_.reset();
    allowed_.clear();
  }

  val explained(const float* query, std::size_t k, std::size_t label, std::size_t ef) const {
    require_index();
    const auto why = index_->explain(query, k, label, {.ef = ef, .filter = filter_ ? &*filter_ : nullptr});
    val out = val::object();
    out.set("cause", std::string(epzero::to_string(why.cause)));
    out.set("exactRank", why.exact_rank);
    out.set("distance", why.distance);
    out.set("kthDistance", why.kth_distance);
    out.set("scored", why.scored);
    out.set("efNeeded", why.ef_needed);
    return out;
  }

  // The exact answer, over the allowed photos only when a filter is set.
  std::vector<epzero::SearchResult> exact_search(const float* query, std::size_t k) const {
    if (!filter_) return epzero::brute_force_search(floats_.data(), built_, dim_, query, k, epzero::Metric::Cosine);
    static const epzero::DistanceFn dist = epzero::get_distance_fn(epzero::Metric::Cosine);
    const auto farther = [](const epzero::SearchResult& a, const epzero::SearchResult& b) { return a.distance < b.distance; };
    std::priority_queue<epzero::SearchResult, std::vector<epzero::SearchResult>, decltype(farther)> best(farther);
    for (const std::uint32_t label : allowed_) {
      if (label >= built_) continue;
      const float d = dist(query, vector(label), dim_);
      if (best.size() < k) {
        best.push({label, d});
      } else if (d < best.top().distance) {
        best.pop();
        best.push({label, d});
      }
    }
    std::vector<epzero::SearchResult> out(best.size());
    for (std::size_t i = out.size(); i-- > 0;) {
      out[i] = best.top();
      best.pop();
    }
    return out;
  }

  val traced(const float* query, std::size_t k, std::size_t ef) const {
    require_index();
    // Time the search without tracing (recording every hop costs more than the search itself),
    // taking the best of a few runs because a single query is near the timer's resolution.
    const epzero::SearchFilter* filter = filter_ ? &*filter_ : nullptr;
    double micros = 1e18;
    for (int run = 0; run < 5; ++run) {
      const auto start = Clock::now();
      (void)index_->search(query, k, {.ef = ef, .filter = filter});
      micros = std::min(micros, std::chrono::duration<double, std::micro>(Clock::now() - start).count());
    }
    epzero::SearchTrace trace;
    epzero::SearchStats stats;
    const auto results = index_->search(query, k, {.ef = ef, .stats = &stats, .trace = &trace, .filter = filter});
    val out = trace_to_js(trace, results, stats, micros);
    if (filter != nullptr) {
      out.set("strategy", std::string(epzero::to_string(stats.strategy)));
      out.set("allowed", filter->allowed());
    }

    // The same query as an exact scan over every vector, for recall and speedup.
    std::vector<epzero::SearchResult> exact;
    double exact_micros = 1e18;
    for (int run = 0; run < 3; ++run) {  // best of 3, like the HNSW timing above
      const auto exact_start = Clock::now();
      exact = exact_search(query, k);
      exact_micros = std::min(exact_micros, std::chrono::duration<double, std::micro>(Clock::now() - exact_start).count());
    }
    std::vector<std::uint32_t> exact_labels;
    for (const auto& r : exact) exact_labels.push_back(static_cast<std::uint32_t>(r.label));
    out.set("exact", copy_to_js("Uint32Array", exact_labels));
    out.set("exactMicros", exact_micros);
    return out;
  }

  void require_index() const {
    if (!index_) throw std::logic_error("begin_build() first");
  }

  std::vector<float> floats_;  // n x dim, dequantized and normalized
  std::size_t dim_ = 0;
  std::size_t n_ = 0;
  std::unique_ptr<epzero::HnswIndex> index_;
  std::size_t built_ = 0;
  std::optional<epzero::SearchFilter> filter_;
  std::vector<std::uint32_t> allowed_;  // sorted labels the filter allows, for the exact comparison
};

// A small float index for the landing page's "how it works" demo: 2-D points, L2, few links per
// node, so every layer, link and decision of a search is visible on screen.
class Toy {
 public:
  void build(const val& points, std::size_t dim, std::size_t M, std::size_t ef_construction, double seed) {
    data_ = emscripten::convertJSArrayToNumberVector<float>(points);
    if (dim == 0 || data_.size() % dim != 0) throw std::invalid_argument("bad points");
    dim_ = dim;
    n_ = data_.size() / dim;
    index_ = std::make_unique<epzero::HnswIndex>(epzero::HnswParams{.dim = dim, .metric = epzero::Metric::L2, .max_elements = n_,
                                                                .M = M, .ef_construction = ef_construction,
                                                                .seed = static_cast<std::uint64_t>(seed)});
    for (std::size_t i = 0; i < n_; ++i) index_->add(i, data_.data() + i * dim);
  }

  val levels() const { return levels_of(*index_, n_); }
  val edges(int layer) const { return edges_of(*index_, n_, layer); }
  int max_level() const { return index_->max_level(); }

  val trace(const val& query, std::size_t k, std::size_t ef) const {
    const auto q = emscripten::convertJSArrayToNumberVector<float>(query);
    if (q.size() != dim_) throw std::invalid_argument("query has the wrong dimension");
    epzero::SearchTrace trace;
    epzero::SearchStats stats;
    const auto results = index_->search(q.data(), k, {.ef = ef, .stats = &stats, .trace = &trace});
    val out = trace_to_js(trace, results, stats, 0);
    std::vector<std::uint32_t> exact;
    for (const auto& r : epzero::brute_force_search(data_.data(), n_, dim_, q.data(), k, epzero::Metric::L2)) {
      exact.push_back(static_cast<std::uint32_t>(r.label));
    }
    out.set("exact", copy_to_js("Uint32Array", exact));
    out.set("exactMicros", 0);
    return out;
  }

 private:
  std::vector<float> data_;
  std::size_t dim_ = 0;
  std::size_t n_ = 0;
  std::unique_ptr<epzero::HnswIndex> index_;
};

}  // namespace

EMSCRIPTEN_BINDINGS(epzero) {
  emscripten::class_<Keywords>("Keywords").constructor<>().function("set", &Keywords::set);
  emscripten::class_<Toy>("Toy")
      .constructor<>()
      .function("build", &Toy::build)
      .function("levels", &Toy::levels)
      .function("edges", &Toy::edges)
      .function("maxLevel", &Toy::max_level)
      .function("trace", &Toy::trace);
  emscripten::class_<Collection>("Collection")
      .constructor<>()
      .function("load", &Collection::load)
      .function("beginBuild", &Collection::begin_build)
      .function("buildStep", &Collection::build_step)
      .function("loadGraph", &Collection::load_graph)
      .function("levels", &Collection::levels)
      .function("edges", &Collection::edges)
      .function("search", &Collection::search)
      .function("hybridSearch", &Collection::hybrid_search)
      .function("searchById", &Collection::search_by_id)
      .function("setFilter", &Collection::set_filter)
      .function("explain", &Collection::explain)
      .function("explainById", &Collection::explain_by_id)
      .function("evaluate", &Collection::evaluate)
      .function("info", &Collection::info);

  emscripten::class_<Lab>("Lab")
      .constructor<>()
      .function("generate", &Lab::generate)
      .function("baseBuffer", &Lab::base_buffer)
      .function("queryBuffer", &Lab::query_buffer)
      .function("useMetric", &Lab::use_metric)
      .function("computeTruth", &Lab::compute_truth)
      .function("beginBuild", &Lab::begin_build)
      .function("buildStep", &Lab::build_step)
#if EPZERO_WASM_LAB_AUTO
      .function("autoBuild", &Lab::auto_build)
#endif
      .function("sweep", &Lab::sweep)
      .function("bruteForceQps", &Lab::brute_force_qps)
      .function("kernelBench", &Lab::kernel_bench)
      .function("info", &Lab::info);
}
