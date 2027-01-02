// Python bindings. Batch calls release the GIL and fan out across C++ threads, so Python only
// pays call overhead once per batch.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <shared_mutex>

#include "epzero/auto.h"
#include "epzero/binary.h"
#include "epzero/database.h"
#include "epzero/gpu.h"
#include "epzero/hnsw.h"
#include "epzero/metadata.h"
#include "epzero/multivector.h"
#include "epzero/parallel.h"
#include "epzero/recall.h"
#include "epzero/sparse.h"
#include "epzero/text.h"

namespace py = pybind11;
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using LabelArray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Int8Array = py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>;
using Uint8Array = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using Uint32Array = py::array_t<std::uint32_t, py::array::c_style | py::array::forcecast>;

namespace {

// The names other vector libraries use are accepted too, in any case: "euclidean", "dot", "angular" and so on.
epzero::Metric parse_metric(const std::string& given) {
  std::string name;
  for (const char c : given) name += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (name == "l2" || name == "euclidean" || name == "l2sq" || name == "sqeuclidean") return epzero::Metric::L2;
  if (name == "ip" || name == "dot" || name == "inner_product" || name == "innerproduct" || name == "mips") {
    return epzero::Metric::InnerProduct;
  }
  if (name == "cosine" || name == "cos" || name == "angular") return epzero::Metric::Cosine;
  throw std::invalid_argument("metric must be 'l2' (or 'euclidean'), 'ip' (or 'dot') or 'cosine' (or 'angular'), not '" +
                              given + "'");
}

epzero::Quantization parse_quantization(const std::string& name) {
  if (name == "none") return epzero::Quantization::None;
  if (name == "sq8") return epzero::Quantization::SQ8;
  if (name == "rabitq") return epzero::Quantization::RaBitQ;
  throw std::invalid_argument("quantization must be 'none', 'sq8' or 'rabitq', not '" + name + "'");
}

epzero::FilterStrategy parse_strategy(const std::string& name) {
  for (const auto s : {epzero::FilterStrategy::Auto, epzero::FilterStrategy::Exact, epzero::FilterStrategy::Inline,
                       epzero::FilterStrategy::TwoHop}) {
    if (name == epzero::to_string(s)) return s;
  }
  throw std::invalid_argument("strategy must be 'auto', 'exact', 'inline' or 'two-hop'");
}

epzero::SyncMode parse_sync(const std::string& name) {
  if (name == "always") return epzero::SyncMode::Always;
  if (name == "batch") return epzero::SyncMode::Batch;
  if (name == "none") return epzero::SyncMode::None;
  throw std::invalid_argument("sync must be 'always', 'batch' or 'none'");
}

epzero::HnswParams make_params(std::size_t dim, const std::string& metric, std::size_t max_elements, std::size_t M,
                             std::size_t ef_construction, std::uint64_t seed, const std::string& quantization,
                             bool keep_vectors, std::size_t nav_dim = 0, bool fill_links = false, bool fast_build = false,
                             bool half_vectors = false, std::size_t extra_backlinks = 0, std::size_t code_bits = 8,
                             bool nav_rotate = false) {
  return {.dim = dim, .metric = parse_metric(metric), .max_elements = max_elements, .M = M,
          .ef_construction = ef_construction, .seed = seed, .quantization = parse_quantization(quantization),
          .keep_vectors = keep_vectors, .nav_dim = nav_dim, .nav_rotate = nav_rotate, .fill_links = fill_links,
          .fast_build = fast_build, .half_vectors = half_vectors, .code_bits = code_bits, .extra_backlinks = extra_backlinks};
}

const float* rows_of(const FloatArray& data, std::size_t dim, std::size_t& n) {
  if (data.ndim() == 1 && static_cast<std::size_t>(data.shape(0)) == dim) {
    n = 1;
  } else if (data.ndim() == 2 && static_cast<std::size_t>(data.shape(1)) == dim) {
    n = static_cast<std::size_t>(data.shape(0));
  } else {
    std::string got = "(";
    for (py::ssize_t i = 0; i < data.ndim(); ++i) got += (i ? ", " : "") + std::to_string(data.shape(i));
    throw std::invalid_argument("expected an array of shape (n, " + std::to_string(dim) + "), got " + got +
                                (data.ndim() == 1 ? ",)" : ")"));
  }
  // A NaN or an infinity gives every distance to that row (or query) no order, and an index built with one
  // calibrated to its widest beam and still returned noise: refused here, with the row.
  const float* values = data.data();
  // Branch-free over the exponent bits, so it vectorizes: a search pays for it, not just a build. Only a
  // NaN or an infinity has every exponent bit set.
  std::uint32_t any = 0;
  const std::size_t total = n * dim;
  auto scan_finite = [&] {
    for (std::size_t i = 0; i < total; ++i) {
      std::uint32_t bits;
      std::memcpy(&bits, values + i, sizeof bits);
      any |= static_cast<std::uint32_t>((bits & 0x7f800000u) == 0x7f800000u);
    }
  };
  if (total >= 4096) {
    py::gil_scoped_release release;
    scan_finite();
  } else {
    scan_finite();
  }
  if (any == 0) return values;
  for (std::size_t i = 0; i < n * dim; ++i) {
    if (!std::isfinite(values[i])) {
      throw std::invalid_argument("row " + std::to_string(i / dim) + " contains " + (std::isnan(values[i]) ? "NaN" : "an infinity") +
                                  " (column " + std::to_string(i % dim) + "): vectors must be finite");
    }
  }
  return values;
}

// A count argument (k, ef, ...) from Python: a clear error for negative numbers instead of pybind11's cast error.
std::size_t count_arg(const py::object& value, const char* name) {
  const auto v = value.cast<long long>();
  if (v < 0) throw std::invalid_argument(std::string(name) + " must be 0 or more, not " + std::to_string(v));
  return static_cast<std::size_t>(v);
}

// Labels from Python (None = consecutive from `first`), validated against the row count.
std::vector<std::uint64_t> labels_of(const py::object& labels, std::size_t n, std::size_t first) {
  std::vector<std::uint64_t> ids(n);
  if (labels.is_none()) {
    for (std::size_t i = 0; i < n; ++i) ids[i] = first + i;
    return ids;
  }
  const auto arr = labels.cast<LabelArray>();
  if (arr.ndim() != 1 || static_cast<std::size_t>(arr.shape(0)) != n) {
    throw std::invalid_argument("labels must be a 1-D array with one label per row");
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
    ids[i] = static_cast<std::uint64_t>(arr.data()[i]);
  }
  return ids;
}

// Runs `search(row, k)` for every query row on `threads` threads and packs (labels, distances)
// arrays of shape (n, k); missing results are -1 / inf.
template <typename Search>
py::tuple batch_search(const FloatArray& queries, std::size_t dim, std::size_t k, std::size_t threads, Search search) {
  std::size_t n;
  const float* rows = rows_of(queries, dim, n);
  LabelArray labels({n, k});
  FloatArray distances({n, k});
  std::int64_t* out_labels = labels.mutable_data();
  float* out_distances = distances.mutable_data();
  {
    py::gil_scoped_release release;
    epzero::parallel_for(0, n, threads, [&](std::size_t q) {
      const auto results = search(rows + q * dim, k);
      for (std::size_t i = 0; i < k; ++i) {
        const bool found = i < results.size();
        out_labels[q * k + i] = found ? static_cast<std::int64_t>(results[i].label) : -1;
        out_distances[q * k + i] = found ? results[i].distance : std::numeric_limits<float>::infinity();
      }
    });
  }
  return py::make_tuple(labels, distances);
}

// Zero-allocation batch search directly into NumPy output buffers via HnswIndex::search_into.
template <typename SearchInto>
py::tuple batch_search_into(const FloatArray& queries, std::size_t dim, std::size_t k, std::size_t threads,
                            std::shared_mutex* lock, SearchInto search_into) {
  std::size_t n;
  const float* rows = rows_of(queries, dim, n);
  LabelArray labels({n, k});
  FloatArray distances({n, k});
  std::int64_t* out_labels = labels.mutable_data();
  float* out_distances = distances.mutable_data();
  {
    py::gil_scoped_release release;
    std::shared_lock<std::shared_mutex> guard;
    if (lock != nullptr) guard = std::shared_lock<std::shared_mutex>(*lock);
    epzero::parallel_for(0, n, threads, [&](std::size_t q) {
      constexpr std::size_t kStackK = 256;
      std::uint64_t stack_lbl[kStackK];
      thread_local std::vector<std::uint64_t> heap_lbl;
      std::uint64_t* lbl_buf = stack_lbl;
      if (k > kStackK) {
        heap_lbl.resize(k);
        lbl_buf = heap_lbl.data();
      }
      float* dst_dist = out_distances + q * k;
      std::int64_t* dst_lbl = out_labels + q * k;
      const std::size_t found = search_into(rows + q * dim, k, lbl_buf, dst_dist);
      for (std::size_t i = 0; i < found; ++i) dst_lbl[i] = static_cast<std::int64_t>(lbl_buf[i]);
      for (std::size_t i = found; i < k; ++i) {
        dst_lbl[i] = -1;
        dst_dist[i] = std::numeric_limits<float>::infinity();
      }
    });
  }
  return py::make_tuple(labels, distances);
}

// 1234567 -> "1,234,567", for the reprs.
std::string grouped(std::size_t n) {
  std::string digits = std::to_string(n);
  for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<std::size_t>(i), ",");
  return digits;
}

std::string quantization_name(epzero::Quantization q) {
  switch (q) {
    case epzero::Quantization::None: return "none";
    case epzero::Quantization::SQ8: return "sq8";
    case epzero::Quantization::RaBitQ: return "rabitq";
  }
  return "unknown";
}

py::object prefetch_object(std::size_t depth, std::size_t lines) {
  return py::make_tuple(depth == std::numeric_limits<std::size_t>::max() ? py::object(py::none()) : py::int_(depth), lines);
}

py::dict params_dict(const epzero::HnswParams& p) {
  py::dict d;
  d["dim"] = p.dim;
  d["metric"] = std::string(epzero::to_string(p.metric));
  d["max_elements"] = p.max_elements;
  d["M"] = p.M;
  d["ef_construction"] = p.ef_construction;
  d["seed"] = p.seed;
  d["quantization"] = quantization_name(p.quantization);
  d["keep_vectors"] = p.keep_vectors;
  d["nav_dim"] = p.nav_dim;
  d["nav_rotate"] = p.nav_rotate;
  d["fast_build"] = p.fast_build;
  d["half_vectors"] = p.half_vectors;
  d["code_bits"] = p.code_bits;
  d["extra_backlinks"] = p.extra_backlinks;
  return d;
}

epzero::RepairScope parse_repair_scope(const std::string& scope) {
  if (scope == "recent_indeg") return epzero::RepairScope::RecentInDeg;
  if (scope == "recent_tail") return epzero::RepairScope::RecentTail;
  if (scope == "global_indeg") return epzero::RepairScope::GlobalInDeg;
  throw std::invalid_argument("scope must be 'recent_indeg', 'recent_tail', or 'global_indeg'");
}

py::dict indeg_stats_dict(const epzero::InDegreeStats& s) {
  py::dict d;
  d["live"] = s.live;
  d["mean"] = s.mean;
  d["min"] = s.min;
  d["max"] = s.max;
  d["zero_count"] = s.zero_count;
  d["low_count"] = s.low_count;
  d["low_frac"] = s.low_frac;
  d["head_mean"] = s.head_mean;
  d["tail_mean"] = s.tail_mean;
  d["tail_ratio"] = s.tail_ratio;
  return d;
}

py::dict repair_result_dict(const epzero::RepairTailResult& r) {
  py::dict d;
  d["targets_repaired"] = r.targets_repaired;
  d["edges_added_free"] = r.edges_added_free;
  d["edges_replaced"] = r.edges_replaced;
  d["edges_skipped_protected"] = r.edges_skipped_protected;
  d["tail_indeg_before"] = r.tail_indeg_before;
  d["tail_indeg_after"] = r.tail_indeg_after;
  return d;
}

py::dict profile_dict(const epzero::IndexProfile& p) {
  py::dict d;
  d["k"] = p.k;
  d["ef"] = p.ef;
  d["rerank"] = p.rerank;
  d["rerank_z"] = p.rerank_z;
  d["recall_target"] = p.recall_target;
  d["recall_measured"] = p.recall_measured;
  d["calibrated_size"] = p.calibrated_size;
  d["nav_variance"] = p.nav_variance;
  d["fast_build"] = p.built_on_codes;
  d["refine"] = p.refined;
  d["fill_after"] = p.filled;
  d["prefetch"] = prefetch_object(p.prefetch_depth, p.prefetch_lines);
  d["machine"] = p.machine;
  py::dict notes;
  for (const auto& [setting, why] : p.notes) notes[py::str(setting)] = why;
  d["notes"] = notes;
  return d;
}

// AutoOptions from build()'s arguments; `fixed` holds the settings the caller chose.
epzero::AutoOptions auto_options(const std::string& metric, std::size_t M, std::size_t ef_construction, std::size_t k,
                                 float recall, std::size_t threads, std::size_t capacity, std::uint64_t seed,
                                 const py::dict& fixed) {
  epzero::AutoOptions o{.metric = parse_metric(metric), .M = M, .ef_construction = ef_construction, .k = k,
                        .recall = recall, .threads = threads, .capacity = capacity, .seed = seed};
  for (const auto& [key, value] : fixed) {
    const auto name = key.cast<std::string>();
    if (value.is_none()) continue;
    if (name == "quantization") o.fixed.quantization = parse_quantization(value.cast<std::string>());
    else if (name == "nav_dim") o.fixed.nav_dim = value.cast<std::size_t>();
    else if (name == "nav_rotate") o.fixed.nav_rotate = value.cast<bool>();
    else if (name == "fast_build") o.fixed.fast_build = value.cast<bool>();
    else if (name == "refine") o.fixed.refine = value.cast<bool>();
    else if (name == "refine_ef") o.fixed.refine_ef = value.cast<std::size_t>();
    else if (name == "fill_after") o.fixed.fill_after = value.cast<bool>();
    else if (name == "rerank") o.fixed.rerank = value.cast<std::size_t>();
    else if (name == "rerank_z") o.fixed.rerank_z = value.cast<float>();
    else if (name == "ef") o.fixed.ef = value.cast<std::size_t>();
    else if (name == "half_vectors") o.fixed.half_vectors = value.cast<bool>();
    else if (name == "extra_backlinks") o.fixed.extra_backlinks = value.cast<std::size_t>();
    else if (name == "code_bits") o.fixed.code_bits = value.cast<std::size_t>();
    else if (name == "measure_nav") o.measure_nav = value.cast<bool>();
    else if (name == "check_walk") o.check_walk = value.cast<bool>();
    else if (name == "measure_code_bits") o.measure_code_bits = value.cast<bool>();
    else if (name == "prefetch") {
      const auto pair = value.cast<py::tuple>();
      if (pair.size() != 2) throw std::invalid_argument("prefetch must be (depth, lines)");
      const std::size_t depth = pair[0].is_none() ? std::numeric_limits<std::size_t>::max() : pair[0].cast<std::size_t>();
      o.fixed.prefetch = std::make_pair(depth, pair[1].cast<std::size_t>());
    } else {
      throw std::invalid_argument("unknown setting: " + name);
    }
  }
  return o;
}

class Index {
 public:
  Index(std::size_t dim, const std::string& metric, std::size_t max_elements, std::size_t M,
        std::size_t ef_construction, std::uint64_t seed, const std::string& quantization, bool keep_vectors,
        std::size_t nav_dim, bool fill_links, bool fast_build, bool half_vectors, std::size_t extra_backlinks,
        std::size_t code_bits, bool nav_rotate)
      : index_(std::make_unique<epzero::HnswIndex>(make_params(dim, metric, max_elements, M, ef_construction, seed,
                                                               quantization, keep_vectors, nav_dim, fill_links, fast_build,
                                                               half_vectors, extra_backlinks, code_bits, nav_rotate))) {}

  explicit Index(std::unique_ptr<epzero::HnswIndex> index) : index_(std::move(index)) {}

  void train(const FloatArray& data, std::size_t threads) {
    std::size_t n;
    const float* rows = rows_of(data, index_->params().dim, n);
    py::gil_scoped_release release;
    std::unique_lock exclusive(sync_->lock);
    index_->train(rows, n, threads);
  }

  // Grows the capacity when the rows don't fit (at least doubling, so a stream of small adds stays
  // cheap): the nodes are copied, the graph kept.
  void add(const FloatArray& data, const py::object& labels, std::size_t threads, bool recalibrate) {
    const std::size_t dim = index_->params().dim;
    std::size_t n;
    const float* rows = rows_of(data, dim, n);
    const bool automatic = labels.is_none();
    auto ids = automatic ? std::vector<std::uint64_t>(n) : labels_of(labels, n, 0);
    py::gil_scoped_release release;
    const auto guard_ids = allocate_labels(ids, automatic);
    // Growth recalibration (epzero::recalibration_due): a spread of the new rows is held back, the rest added,
    // the beam recalibrated on the held rows (not yet in the graph), then they are added too.
    std::vector<std::size_t> held;
    if (recalibrate) {
      std::shared_lock lock(sync_->lock);
      if (epzero::recalibration_due(*index_, n)) {
        const std::size_t count = epzero::growth_holdout(n);
        for (std::size_t i = 0; i < count; ++i) held.push_back(i * (n / count));
      }
    }
    if (held.empty()) {
      insert(rows, ids, n, threads);
      return;
    }
    std::vector<char> is_held(n, 0);
    for (const std::size_t i : held) is_held[i] = 1;
    std::vector<std::size_t> rest;
    rest.reserve(n - held.size());
    for (std::size_t i = 0; i < n; ++i) {
      if (!is_held[i]) rest.push_back(i);
    }
    insert(rows, ids, n, threads, &rest);
    std::vector<float> queries(held.size() * dim);
    for (std::size_t j = 0; j < held.size(); ++j) std::copy_n(rows + held[j] * dim, dim, queries.data() + j * dim);
    {
      std::unique_lock exclusive(sync_->lock);
      epzero::recalibrate_for_growth(*index_, queries.data(), held.size(), threads);
    }
    insert(rows, ids, n, threads, &held);
  }

  // Adds rows[i] as ids[i] for i in `which` (null: all n), growing the capacity first when they don't fit.
  void insert(const float* rows, const std::vector<std::uint64_t>& ids, std::size_t n, std::size_t threads,
              const std::vector<std::size_t>* which = nullptr) {
    const std::size_t dim = index_->params().dim;
    if (which != nullptr) n = which->size();
    struct InflightGuard {
      std::atomic<std::size_t>& counter;
      std::size_t count;
      ~InflightGuard() { counter.fetch_sub(count, std::memory_order_release); }
    };
    std::shared_lock reading(sync_->lock);
    const std::size_t inflight_after = sync_->inflight.fetch_add(n, std::memory_order_acq_rel) + n;
    InflightGuard guard{sync_->inflight, n};
    if (index_->size() + inflight_after > index_->params().max_elements) {
      reading.unlock();
      {
        std::unique_lock growing(sync_->lock);
        const std::size_t needed = index_->size() + sync_->inflight.load(std::memory_order_acquire);
        const std::size_t capacity = index_->params().max_elements;
        if (needed > capacity) {
          index_->reserve(std::max(needed, 2 * capacity));
        }
      }
      reading.lock();
    }
    epzero::parallel_for(0, n, threads, [&](std::size_t j) {
      const std::size_t i = which != nullptr ? (*which)[j] : j;
      index_->add(ids[i], rows + i * dim);
    });
  }

  void reserve(std::size_t capacity) {
    py::gil_scoped_release release;
    std::unique_lock growing(sync_->lock);
    index_->reserve(capacity);
  }
  std::size_t capacity() const {
    std::shared_lock lock(sync_->lock);
    return index_->params().max_elements;
  }

  // Searches and background RecallGuard checks hold this shared; growing or mutating structure takes it alone.
  std::shared_lock<std::shared_mutex> reading() const { return std::shared_lock(sync_->lock); }
  std::shared_mutex& sync_lock() const { return sync_->lock; }

  bool remove(std::uint64_t label) {
    std::shared_lock lock(sync_->lock);
    return index_->remove(label);
  }

  // `filter` is None, an epzero.Filter from filter(), or a sequence of allowed labels (compiled
  // for this call; build an epzero.Filter once to reuse it across calls).
  std::shared_ptr<const epzero::SearchFilter> resolve_filter(const py::object& filter) const {
    if (filter.is_none()) return nullptr;
    if (py::isinstance<epzero::SearchFilter>(filter)) return filter.cast<std::shared_ptr<epzero::SearchFilter>>();
    return make_filter(filter.cast<LabelArray>());
  }

  // Warns once when the first queries look unlike the rows this index was calibrated on (see
  // epzero::shift_warning). The Python lock guards the two members below.
  void watch_queries(const FloatArray& distances) const {
    constexpr std::size_t kWatched = 64;
    const auto n = static_cast<std::size_t>(distances.shape(0)), k = static_cast<std::size_t>(distances.shape(1));
    if (first_distances_.empty()) {
      const auto lock = reading();
      if (!epzero::calibrated_on_rows(*index_)) {
        watching_ = false;
        return;
      }
    }
    for (std::size_t i = 0; i < n && first_distances_.size() < kWatched; ++i) {
      const float nearest = distances.data()[i * k];
      if (std::isfinite(nearest)) first_distances_.push_back(nearest);
    }
    if (first_distances_.size() < kWatched) return;
    watching_ = false;
    std::vector<double> seen;
    seen.swap(first_distances_);
    std::string warning;
    {
      py::gil_scoped_release release;
      const auto lock = reading();
      warning = epzero::shift_warning(*index_, std::move(seen));
    }
    if (!warning.empty() && PyErr_WarnEx(PyExc_UserWarning, warning.c_str(), 1) != 0) throw py::error_already_set();
  }

  // Settings left as None come from the index's profile (see IndexProfile): a hand-built index has
  // the old defaults (k 10, ef 64, re-rank 2 x k), an automatic one what build() calibrated.
  py::tuple search(const FloatArray& queries, const py::object& k_arg, const py::object& ef_arg,
                   const py::object& rerank_arg, std::size_t threads, const py::object& filter,
                   const std::string& strategy, std::size_t patience, const py::object& rerank_z_arg,
                   bool auto_shift_fallback) const {
    const epzero::IndexProfile p = [this] {
      const auto lock = reading();
      return index_->profile();
    }();
    const std::size_t k = k_arg.is_none() ? p.k : count_arg(k_arg, "k");
    // The profile's beam was calibrated for its k; a larger k needs at least k candidates.
    const std::size_t ef = ef_arg.is_none() ? std::max(p.ef, k) : count_arg(ef_arg, "ef");
    const std::size_t rerank = rerank_arg.is_none() ? p.rerank : count_arg(rerank_arg, "rerank");
    const float rerank_z = rerank_z_arg.is_none() ? p.rerank_z : rerank_z_arg.cast<float>();
    const epzero::FilterStrategy chosen = parse_strategy(strategy);
    const auto active = resolve_filter(filter);
    const epzero::SearchOptions opts{.ef = ef,
                                     .patience = patience,
                                     .rerank = rerank,
                                     .rerank_z = rerank_z,
                                     .filter = active.get(),
                                     .strategy = chosen,
                                     .auto_shift_fallback = auto_shift_fallback};
    py::tuple out = batch_search_into(queries, index_->params().dim, k, threads, &sync_->lock,
                             [&](const float* q, std::size_t kk, std::uint64_t* lbls, float* dists) {
                               return index_->search_into(q, kk, lbls, dists, opts);
                             });
    if (watching_ && active == nullptr && k > 0) watch_queries(out[1].cast<FloatArray>());
    return out;
  }

  // Same as search(), plus aggregate per-batch SearchStats (distance_computations, nodes_expanded,
  // shift_fallbacks, shift_fallback_rate) for telemetry and OOD shift evaluation.
  py::tuple search_stats(const FloatArray& queries, const py::object& k_arg, const py::object& ef_arg,
                         const py::object& rerank_arg, std::size_t threads, const py::object& filter,
                         const std::string& strategy, std::size_t patience, const py::object& rerank_z_arg,
                         bool auto_shift_fallback) const {
    const epzero::IndexProfile p = [this] {
      const auto lock = reading();
      return index_->profile();
    }();
    const std::size_t k = k_arg.is_none() ? p.k : count_arg(k_arg, "k");
    const std::size_t ef = ef_arg.is_none() ? std::max(p.ef, k) : count_arg(ef_arg, "ef");
    const std::size_t rerank = rerank_arg.is_none() ? p.rerank : count_arg(rerank_arg, "rerank");
    const float rerank_z = rerank_z_arg.is_none() ? p.rerank_z : rerank_z_arg.cast<float>();
    const epzero::FilterStrategy chosen = parse_strategy(strategy);
    const auto active = resolve_filter(filter);
    const std::size_t dim = index_->params().dim;
    std::size_t n = 0;
    const float* rows = rows_of(queries, dim, n);
    LabelArray labels({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    FloatArray distances({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    std::int64_t* ol = labels.mutable_data();
    float* od = distances.mutable_data();
    std::atomic<std::size_t> total_dists{0}, total_expanded{0}, total_fallbacks{0};
    {
      py::gil_scoped_release release;
      const auto lock = reading();
      epzero::parallel_for(0, n, threads, [&](std::size_t i) {
        epzero::SearchStats st;
        const epzero::SearchOptions opts{.ef = ef,
                                         .patience = patience,
                                         .rerank = rerank,
                                         .rerank_z = rerank_z,
                                         .stats = &st,
                                         .filter = active.get(),
                                         .strategy = chosen,
                                         .auto_shift_fallback = auto_shift_fallback};
        std::vector<std::uint64_t> ul(k);
        const std::size_t found = index_->search_into(rows + i * dim, k, ul.data(), od + i * k, opts);
        for (std::size_t j = 0; j < found; ++j) ol[i * k + j] = static_cast<std::int64_t>(ul[j]);
        for (std::size_t j = found; j < k; ++j) {
          ol[i * k + j] = -1;
          od[i * k + j] = std::numeric_limits<float>::infinity();
        }
        total_dists.fetch_add(st.distance_computations, std::memory_order_relaxed);
        total_expanded.fetch_add(st.nodes_expanded, std::memory_order_relaxed);
        if (st.shift_fallback) total_fallbacks.fetch_add(1, std::memory_order_relaxed);
      });
    }
    py::dict stats;
    const std::size_t fb = total_fallbacks.load();
    stats["queries"] = n;
    stats["distance_computations"] = total_dists.load();
    stats["nodes_expanded"] = total_expanded.load();
    stats["shift_fallbacks"] = fb;
    stats["shift_fallback_rate"] = n > 0 ? static_cast<double>(fb) / static_cast<double>(n) : 0.0;
    return py::make_tuple(labels, distances, stats);
  }

  // Prefetch settings: depth None means every neighbor up front (the default).
  py::object prefetch() const {
    const auto lock = reading();
    const auto [depth, lines] = index_->prefetch_settings();
    return prefetch_object(depth, lines);
  }
  py::dict profile() const {
    const auto lock = reading();
    return profile_dict(index_->profile());
  }

  py::dict recalibrate(const FloatArray& queries, const py::object& recall, std::size_t threads) {
    std::size_t n;
    const float* rows = rows_of(queries, index_->params().dim, n);
    const float target = recall.is_none() ? 0.0f : recall.cast<float>();
    std::pair<std::size_t, float> result;
    {
      py::gil_scoped_release release;
      std::unique_lock exclusive(sync_->lock);
      result = epzero::recalibrate(*index_, rows, n, target, threads);
    }
    py::dict out;
    out["ef"] = result.first;
    out["recall"] = result.second;
    return out;
  }

  py::dict health(std::size_t threads) const {
    epzero::IndexHealth h;
    {
      py::gil_scoped_release release;
      const auto lock = reading();
      h = epzero::check_health(*index_, threads);
    }
    py::dict out;
    out["live"] = h.live;
    out["deleted"] = h.deleted;
    out["growth"] = h.growth;
    out["nav_variance_built"] = h.nav_variance_built;
    out["nav_variance_now"] = h.nav_variance_now;
    out["code_error"] = h.code_error;
    out["low_indeg_frac"] = h.low_indeg_frac;
    out["tail_indeg_ratio"] = h.tail_indeg_ratio;
    out["advice"] = h.advice;
    return out;
  }

  py::dict in_degree_stats() const {
    epzero::InDegreeStats s;
    {
      py::gil_scoped_release release;
      const auto lock = reading();
      s = index_->in_degree_stats();
    }
    return indeg_stats_dict(s);
  }

  py::dict repair_tail(double budget_frac, const std::string& scope, std::size_t backlinks_per_target,
                       std::size_t ef_repair, std::size_t min_safe_indeg, std::size_t budget_nodes,
                       std::size_t threads) {
    epzero::RepairTailOptions opts;
    opts.budget_frac = budget_frac;
    opts.budget_nodes = budget_nodes;
    opts.scope = parse_repair_scope(scope);
    opts.backlinks_per_target = backlinks_per_target;
    opts.ef_repair = ef_repair;
    opts.min_safe_indeg = min_safe_indeg;
    opts.threads = threads;
    epzero::RepairTailResult r;
    {
      py::gil_scoped_release release;
      std::unique_lock exclusive(sync_->lock);
      r = index_->repair_tail(opts);
    }
    return repair_result_dict(r);
  }

  py::dict check_queries(const FloatArray& queries, std::size_t threads) const {
    std::size_t n;
    const float* rows = rows_of(queries, index_->params().dim, n);
    epzero::QueryCheck c;
    {
      py::gil_scoped_release release;
      const auto lock = reading();
      c = epzero::check_queries(*index_, rows, n, threads);
    }
    py::dict out;
    out["query_distance"] = c.query_distance;
    out["row_distance"] = c.row_distance;
    out["ratio"] = c.ratio;
    out["shifted"] = c.shifted;
    out["advice"] = c.advice;
    return out;
  }

  FloatArray get_vectors(const LabelArray& labels) const {
    if (labels.ndim() != 1) throw std::invalid_argument("expected a 1-D label array");
    const auto ids = labels_of(labels, static_cast<std::size_t>(labels.shape(0)), 0);
    const auto dim = index_->params().dim;
    FloatArray out({labels.shape(0), static_cast<py::ssize_t>(dim)});
    auto* data = out.mutable_data();
    py::gil_scoped_release release;
    const auto lock = reading();
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (!index_->get_vector(ids[i], data + i * dim))
        throw py::key_error("label " + std::to_string(ids[i]) + " is not in the index");
    }
    return out;
  }

  py::array_t<float> get_vector(std::uint64_t label) const {
    const auto lock = reading();
    py::array_t<float> out(static_cast<py::ssize_t>(index_->params().dim));
    if (!index_->get_vector(label, out.mutable_data())) throw py::key_error("label " + std::to_string(label) + " is not in the index");
    return out;
  }
  py::dict params() const {
    const auto lock = reading();
    return params_dict(index_->params());
  }
  void set_prefetch(const py::object& depth, std::size_t lines) {
    const std::size_t d = depth.is_none() ? std::numeric_limits<std::size_t>::max() : depth.cast<std::size_t>();
    py::gil_scoped_release release;
    std::unique_lock exclusive(sync_->lock);
    index_->set_prefetch(d, lines);
  }
  // Refits the 8-bit code ranges on the live vectors; `refine` then reconnects the graph on the new codes.
  py::dict requantize(bool refine, std::size_t threads) {
    py::dict out;
    double before, after;
    {
      py::gil_scoped_release release;  // before locking, as a searching thread holds the lock while it waits for the GIL
      std::unique_lock exclusive(sync_->lock);
      before = index_->code_error(5000, threads);
      index_->requantize(threads);
      if (refine) index_->refine_links(threads);
      after = index_->code_error(5000, threads);
    }
    out["code_error_before"] = before;
    out["code_error_after"] = after;
    return out;
  }

  py::dict retrain_nav(const py::object& nav_dim_arg, bool refine, std::size_t threads) {
    const std::size_t new_nav = nav_dim_arg.is_none() ? 0 : count_arg(nav_dim_arg, "nav_dim");
    double before = 0.0, after = 0.0;
    std::size_t final_nav = 0;
    {
      py::gil_scoped_release release;
      std::unique_lock exclusive(sync_->lock);
      before = epzero::nav_variance(*index_, threads);
      index_->retrain_nav(new_nav, threads);
      if (refine) index_->refine_links(threads);
      after = static_cast<double>(index_->profile().nav_variance);
      final_nav = index_->params().nav_dim;
    }
    py::dict out;
    out["nav_dim"] = final_nav;
    out["nav_variance_before"] = before;
    out["nav_variance_after"] = after;
    return out;
  }

  void set_code_bits(std::size_t bits, std::size_t threads) {
    py::gil_scoped_release release;  // before locking, as a searching thread holds the lock while it waits for the GIL
    std::unique_lock exclusive(sync_->lock);
    index_->set_code_bits(bits, threads);
  }

  std::size_t refine_links(std::size_t threads, std::size_t ef, std::size_t first, bool around) {
    py::gil_scoped_release release;
    std::unique_lock exclusive(sync_->lock);
    return index_->refine_links(threads, ef, false, first, around);
  }

  std::size_t refine_growth(double threshold, std::size_t threads, std::size_t max_nodes) {
    py::gil_scoped_release release;
    std::unique_lock exclusive(sync_->lock);
    return index_->refine_growth(threshold, threads, max_nodes);
  }

  std::size_t growth_tail(double threshold) {
    const auto lock = reading();
    return index_->growth_tail(threshold);
  }

  void set_extra_backlinks(std::size_t count) {
    py::gil_scoped_release release;
    std::unique_lock exclusive(sync_->lock);
    index_->set_extra_backlinks(count);
  }

  std::size_t fill_free_links(std::size_t threads) {
    py::gil_scoped_release release;
    std::unique_lock exclusive(sync_->lock);
    return index_->fill_free_links(threads);
  }

  void add_int8(const Int8Array& data, const py::object& labels, float scale, std::size_t threads) {
    std::size_t dim = 0;
    {
      const auto lock = reading();
      dim = index_->params().dim;
    }
    std::size_t n = 0;
    if (data.ndim() == 1 && static_cast<std::size_t>(data.shape(0)) == dim) {
      n = 1;
    } else if (data.ndim() == 2 && static_cast<std::size_t>(data.shape(1)) == dim) {
      n = static_cast<std::size_t>(data.shape(0));
    } else {
      throw std::invalid_argument("expected int8 array of shape (n, " + std::to_string(dim) + ")");
    }
    const bool automatic = labels.is_none();
    auto ids = automatic ? std::vector<std::uint64_t>(n) : labels_of(labels, n, 0);
    const std::int8_t* ptr = data.data();
    py::gil_scoped_release release;
    const auto guard_ids = allocate_labels(ids, automatic);
    struct InflightGuard {
      std::atomic<std::size_t>& counter;
      std::size_t count;
      ~InflightGuard() { counter.fetch_sub(count, std::memory_order_release); }
    };
    std::shared_lock lock(sync_->lock);
    const std::size_t inflight_after = sync_->inflight.fetch_add(n, std::memory_order_acq_rel) + n;
    InflightGuard guard{sync_->inflight, n};
    if (index_->size() + inflight_after > index_->params().max_elements) {
      lock.unlock();
      {
        std::unique_lock growing(sync_->lock);
        const std::size_t needed = index_->size() + sync_->inflight.load(std::memory_order_acquire);
        const std::size_t capacity = index_->params().max_elements;
        if (needed > capacity) {
          index_->reserve(std::max(needed, 2 * capacity));
        }
      }
      lock.lock();
    }
    epzero::parallel_for(0, n, threads, [&](std::size_t i) { index_->add_int8(ids[i], ptr + i * dim, scale); });
  }

  std::size_t build_payload_links(const std::vector<std::vector<std::uint64_t>>& groups, std::size_t m_per_node,
                                  std::size_t threads) {
    py::gil_scoped_release release;
    std::unique_lock exclusive(sync_->lock);
    return index_->build_payload_links(groups, m_per_node, threads);
  }

  void clear_payload_links() {
    py::gil_scoped_release release;
    std::unique_lock exclusive(sync_->lock);
    index_->clear_payload_links();
  }

  py::tuple tune_prefetch(const FloatArray& queries, std::size_t k, std::size_t ef) {
    std::size_t n;
    const float* rows = rows_of(queries, index_->params().dim, n);
    {
      py::gil_scoped_release release;
      std::unique_lock exclusive(sync_->lock);
      const auto p = index_->profile();
      index_->tune_prefetch(rows, n, k, ef, p.rerank, p.rerank_z);
    }
    return prefetch();
  }

  // Exact answers by a full scan, the ground truth recall is measured against.
  py::tuple exact_search(const FloatArray& queries, std::size_t k, std::size_t threads, const py::object& filter) const {
    const auto active = resolve_filter(filter);
    return batch_search(queries, index_->params().dim, k, threads, [&](const float* q, std::size_t kk) {
      const auto lock = reading();
      return index_->exact_search(q, kk, active.get());
    });
  }

  py::dict explain(const FloatArray& query, std::size_t k, std::uint64_t label, const py::object& ef_arg,
                   const py::object& filter) const {
    std::size_t n;
    const float* row = rows_of(query, index_->params().dim, n);
    if (n != 1) throw std::invalid_argument("explain takes exactly one query");
    const auto active = resolve_filter(filter);
    const epzero::IndexProfile p = [this] {
      const auto lock = reading();
      return index_->profile();
    }();
    const std::size_t ef = ef_arg.is_none() ? std::max(p.ef, k) : ef_arg.cast<std::size_t>();  // needs the GIL
    epzero::MissExplanation why;
    {
      py::gil_scoped_release release;
      const auto lock = reading();
      why = index_->explain(row, k, label, {.ef = ef, .rerank = p.rerank, .rerank_z = p.rerank_z, .filter = active.get()});
    }
    py::dict out;
    out["cause"] = std::string(epzero::to_string(why.cause));
    out["exact_rank"] = why.exact_rank;
    out["distance"] = why.distance;
    out["kth_distance"] = why.kth_distance;
    out["scored"] = why.scored;
    out["ef_needed"] = why.ef_needed;
    return out;
  }

  std::shared_ptr<epzero::SearchFilter> make_filter(const LabelArray& labels) const {
    if (labels.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
    std::vector<std::uint64_t> allowed(static_cast<std::size_t>(labels.shape(0)));
    for (std::size_t i = 0; i < allowed.size(); ++i) {
      if (labels.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
      allowed[i] = static_cast<std::uint64_t>(labels.data()[i]);
    }
    py::gil_scoped_release release;
    const auto lock = reading();
    return std::make_shared<epzero::SearchFilter>(index_->make_filter(allowed.data(), allowed.size()));
  }

  // One query with its full traversal, for the visualizer and debugging.
  py::dict trace(const FloatArray& query, std::size_t k, const py::object& ef_arg, bool auto_shift_fallback) const {
    std::size_t n;
    const float* row = rows_of(query, index_->params().dim, n);
    if (n != 1) throw std::invalid_argument("trace takes exactly one query");
    epzero::SearchTrace trace;
    epzero::SearchStats stats;
    const epzero::IndexProfile p = [this] {
      const auto lock = reading();
      return index_->profile();
    }();
    const std::size_t ef = ef_arg.is_none() ? std::max(p.ef, k) : ef_arg.cast<std::size_t>();
    std::vector<epzero::SearchResult> results;
    {
      py::gil_scoped_release release;
      const auto lock = reading();
      results = index_->search(row, k,
                               {.ef = ef,
                                .rerank = p.rerank,
                                .rerank_z = p.rerank_z,
                                .stats = &stats,
                                .trace = &trace,
                                .auto_shift_fallback = auto_shift_fallback});
    }

    py::list events;
    for (const auto& e : trace.events) {
      events.append(py::make_tuple(e.layer, e.from, e.to, e.distance, e.accepted));
    }
    py::list result_list;
    for (const auto& r : results) result_list.append(py::make_tuple(r.label, r.distance));
    py::dict out;
    out["entry_label"] = trace.entry_label;
    out["entry_layer"] = trace.entry_layer;
    out["events"] = events;
    out["results"] = result_list;
    out["distance_computations"] = stats.distance_computations;
    out["nodes_expanded"] = stats.nodes_expanded;
    out["shift_fallback"] = stats.shift_fallback;
    return out;
  }

  Index compact(std::size_t threads, bool shrink_capacity) const {
    py::gil_scoped_release release;
    const auto lock = reading();
    return Index(index_->compacted(threads, shrink_capacity));
  }

  void save(const std::filesystem::path& path) const {
    py::gil_scoped_release release;
    const auto lock = reading();
    index_->save(path.string());
  }

  static Index load(const std::filesystem::path& path) {
    py::gil_scoped_release release;
    return Index(epzero::HnswIndex::load(path.string()));
  }

  const epzero::HnswIndex& raw() const { return *index_; }

 private:
  std::unique_ptr<epzero::HnswIndex> index_;
  mutable bool watching_ = true;  // until watch_queries() has seen enough queries
  mutable std::vector<double> first_distances_;
  // Behind a pointer, so the wrapper stays movable (it's returned by value).
  struct Sync {
    std::shared_mutex lock;
    std::shared_mutex label_lock;
    std::atomic<std::size_t> inflight{0};
  };
  // Keep explicit batches concurrent. An automatic batch reserves its labels
  // through both insertion passes, including any growth calibration holdout.
  auto allocate_labels(std::vector<std::uint64_t>& ids, bool automatic) const
      -> std::pair<std::unique_lock<std::shared_mutex>, std::shared_lock<std::shared_mutex>> {
    std::unique_lock writer(sync_->label_lock, std::defer_lock);
    std::shared_lock reader(sync_->label_lock, std::defer_lock);
    if (automatic) {
      writer.lock();
      const auto lock = reading();
      std::uint64_t next = index_->size();
      for (auto& id : ids) {
        while (index_->contains(next)) ++next;
        id = next++;
      }
    } else {
      reader.lock();
    }
    return {std::move(writer), std::move(reader)};
  }
  std::unique_ptr<Sync> sync_ = std::make_unique<Sync>();
};

py::dict estimate_to_dict(const epzero::RecallEstimate& e) {
  py::dict out;
  out["samples"] = e.samples;
  out["recall"] = e.recall;
  out["lower"] = e.lower;
  out["upper"] = e.upper;
  return out;
}

// Searches through a RecallGuard: the beam width per segment follows measured recall.
class Guard {
 public:
  // target and initial_ef default to the index's profile: the recall it was calibrated for (else 0.95)
  // and the beam width that reached it.
  Guard(const Index& index, const py::object& target_arg, const py::object& initial_ef_arg, std::size_t min_ef,
        std::size_t max_ef, std::size_t min_samples, double margin, double sample_rate, std::size_t window,
        std::size_t reference_ef, bool per_query)
      : index_(index),
        guard_(index.raw(), {.target = target_arg.is_none() ? (index.raw().profile().recall_target > 0.0f
                                                                    ? static_cast<double>(index.raw().profile().recall_target)
                                                                    : 0.95)
                                                              : target_arg.cast<double>(),
                             .initial_ef = initial_ef_arg.is_none() ? index.raw().profile().ef : initial_ef_arg.cast<std::size_t>(),
                             .min_ef = min_ef, .max_ef = max_ef,
                             .min_samples = min_samples, .margin = margin, .per_query = per_query,
                             .monitor = {.sample_rate = sample_rate, .window = window, .reference_ef = reference_ef,
                                         .index_lock = &index.sync_lock()}}) {}
  ~Guard() = default;
  Guard(const Guard&) = delete;
  Guard& operator=(const Guard&) = delete;

  py::tuple search(const FloatArray& queries, std::size_t k, std::size_t threads, const py::object& filter) {
    const auto active = index_.resolve_filter(filter);
    return batch_search(queries, index_.raw().params().dim, k, threads,
                        [&](const float* q, std::size_t kk) {
                          const auto lock = index_.reading();
                          return guard_.search(q, kk, active);
                        });
  }

  py::list report() const {
    py::list out;
    for (const auto& s : guard_.report()) {
      py::dict row = estimate_to_dict(s.estimate);
      row["segment"] = s.name;
      row["ef"] = s.ef;
      row["changes"] = s.changes;
      out.append(row);
    }
    return out;
  }

  void drain() {
    py::gil_scoped_release release;
    guard_.monitor().drain();
  }

  py::dict coverage() {
    auto& monitor = guard_.monitor();
    py::dict out;
    out["observed"] = monitor.observed();
    out["checked"] = monitor.checked();
    out["dropped"] = monitor.dropped();
    return out;
  }

 private:
  const Index& index_;
  epzero::RecallGuard guard_;
};

// Ranked results as (labels, scores) arrays, scores larger-is-better (the negated distances).
py::tuple ranked(const std::vector<epzero::SearchResult>& results) {
  py::array_t<std::int64_t> labels(static_cast<py::ssize_t>(results.size()));
  py::array_t<float> scores(static_cast<py::ssize_t>(results.size()));
  for (std::size_t i = 0; i < results.size(); ++i) {
    labels.mutable_data()[i] = static_cast<std::int64_t>(results[i].label);
    scores.mutable_data()[i] = -results[i].distance;
  }
  return py::make_tuple(labels, scores);
}

// Python values <-> metadata values. bool is checked before int (in Python a bool is an int).
std::optional<epzero::MetaValue> meta_value(const py::handle& v) {
  if (py::isinstance<py::bool_>(v)) return epzero::MetaValue(v.cast<bool>());
  if (py::isinstance<py::int_>(v)) return epzero::MetaValue(v.cast<std::int64_t>());
  if (py::isinstance<py::float_>(v)) return epzero::MetaValue(v.cast<double>());
  if (py::isinstance<py::str>(v)) return epzero::MetaValue(v.cast<std::string>());
  if (py::isinstance<py::dict>(v)) {
    const auto d = v.cast<py::dict>();
    if (d.size() == 2 && d.contains("lat") && d.contains("lon")) {
      return epzero::MetaValue(epzero::GeoPoint{d["lat"].cast<double>(), d["lon"].cast<double>()});
    }
    return std::nullopt;
  }
  if (py::isinstance<py::list>(v) || py::isinstance<py::tuple>(v)) {
    const auto seq = py::reinterpret_borrow<py::sequence>(v);
    if (py::len(seq) == 0) return epzero::MetaValue(std::vector<std::string>{});
    if (py::isinstance<py::str>(seq[0])) {
      std::vector<std::string> arr;
      arr.reserve(py::len(seq));
      for (const auto& item : seq) {
        if (!py::isinstance<py::str>(item)) return std::nullopt;
        arr.push_back(item.cast<std::string>());
      }
      return epzero::MetaValue(std::move(arr));
    }
    if (!py::isinstance<py::bool_>(seq[0]) && py::isinstance<py::int_>(seq[0])) {
      std::vector<std::int64_t> arr;
      arr.reserve(py::len(seq));
      for (const auto& item : seq) {
        if (py::isinstance<py::bool_>(item) || !py::isinstance<py::int_>(item)) return std::nullopt;
        arr.push_back(item.cast<std::int64_t>());
      }
      return epzero::MetaValue(std::move(arr));
    }
  }
  return std::nullopt;
}

py::object meta_object(const epzero::MetaValue& v) {
  if (const auto* i = std::get_if<std::int64_t>(&v)) return py::int_(*i);
  if (const auto* d = std::get_if<double>(&v)) return py::float_(*d);
  if (const auto* t = std::get_if<std::string>(&v)) return py::str(*t);
  if (const auto* b = std::get_if<bool>(&v)) return py::bool_(*b);
  if (const auto* sarr = std::get_if<std::vector<std::string>>(&v)) return py::cast(*sarr);
  if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&v)) return py::cast(*iarr);
  const auto& gp = std::get<epzero::GeoPoint>(v);
  py::dict out;
  out["lat"] = gp.lat;
  out["lon"] = gp.lon;
  return out;
}

epzero::MetadataIndex::Fields meta_fields(const py::dict& fields) {
  epzero::MetadataIndex::Fields out;
  for (const auto& [key, value] : fields) {
    const auto v = meta_value(value);
    if (!v) {
      throw std::invalid_argument("metadata values must be str, int, float or bool (field '" + key.cast<std::string>() + "')");
    }
    out.emplace_back(key.cast<std::string>(), *v);
  }
  return out;
}

std::vector<epzero::MetaValue> meta_list(const py::handle& values, const std::string& field) {
  std::vector<epzero::MetaValue> out;
  for (const auto& item : values) {
    const auto v = meta_value(item);
    if (!v) throw std::invalid_argument("filter values must be str, int, float or bool (field '" + field + "')");
    out.push_back(*v);
  }
  return out;
}

// A `where` dict: {field: value} for equality, {field: [values]} for any of them, {field: {op: x}}
// with $eq, $ne, $in, $nin, $gt, $gte, $lt, $lte, $exists, $prefix, $contains, $icase, or compound
// boolean keys $and (list of dicts), $or (list of dicts), $not (dict).
epzero::MetaExpr meta_expr(const py::dict& where) {
  std::vector<epzero::MetaExpr> clauses;
  for (const auto& [key, spec] : where) {
    const auto field = key.cast<std::string>();
    if (field == "$and" || field == "$or") {
      if (!py::isinstance<py::list>(spec) && !py::isinstance<py::tuple>(spec)) {
        throw std::invalid_argument(field + " needs a list of filter dicts");
      }
      std::vector<epzero::MetaExpr> sub;
      for (const auto& item : spec) {
        if (!py::isinstance<py::dict>(item)) throw std::invalid_argument(field + " entries must be dicts");
        sub.push_back(meta_expr(item.cast<py::dict>()));
      }
      clauses.push_back(field == "$and" ? epzero::MetaExpr::all(std::move(sub)) : epzero::MetaExpr::any(std::move(sub)));
    } else if (field == "$not") {
      if (!py::isinstance<py::dict>(spec)) throw std::invalid_argument("$not needs a filter dict");
      clauses.push_back(epzero::MetaExpr::invert(meta_expr(spec.cast<py::dict>())));
    } else if (py::isinstance<py::dict>(spec)) {
      const auto ops = spec.cast<py::dict>();
      bool icase = false;
      if (ops.contains("$icase")) {
        if (!py::isinstance<py::bool_>(ops["$icase"])) throw std::invalid_argument("$icase needs a bool");
        icase = ops["$icase"].cast<bool>();
      }
      for (const auto& [op_key, arg] : ops) {
        const auto op = op_key.cast<std::string>();
        if (op == "$icase") continue;
        epzero::MetaCondition c{.field = field};
        c.case_insensitive = icase;
        const auto one = [&] {
          const auto v = meta_value(arg);
          if (!v) throw std::invalid_argument(op + " needs a str, int, float or bool (field '" + field + "')");
          return *v;
        };
        const auto number = [&] {
          if (py::isinstance<py::bool_>(arg) || !(py::isinstance<py::int_>(arg) || py::isinstance<py::float_>(arg))) {
            throw std::invalid_argument(op + " needs a number (field '" + field + "')");
          }
          return arg.cast<double>();
        };
        const auto text = [&] {
          if (!py::isinstance<py::str>(arg)) throw std::invalid_argument(op + " needs a str (field '" + field + "')");
          return arg.cast<std::string>();
        };
        if (op == "$eq") c.any_of = {one()};
        else if (op == "$ne") { c.any_of = {one()}; c.negate = true; }
        else if (op == "$in") c.any_of = meta_list(arg, field);
        else if (op == "$nin") { c.any_of = meta_list(arg, field); c.negate = true; }
        else if (op == "$gt") { c.min = number(); c.min_exclusive = true; }
        else if (op == "$gte") c.min = number();
        else if (op == "$lt") { c.max = number(); c.max_exclusive = true; }
        else if (op == "$lte") c.max = number();
        else if (op == "$prefix") c.prefix = text();
        else if (op == "$contains") c.contains = text();
        else if (op == "$contains_any") c.contains_any = meta_list(arg, field);
        else if (op == "$contains_all") c.contains_all = meta_list(arg, field);
        else if (op == "$geo_radius") {
          if (!py::isinstance<py::dict>(arg)) throw std::invalid_argument("$geo_radius needs a dict {lat, lon, radius_m}");
          const auto gd = arg.cast<py::dict>();
          if (!gd.contains("lat") || !gd.contains("lon") || !gd.contains("radius_m")) {
            throw std::invalid_argument("$geo_radius requires 'lat', 'lon', and 'radius_m'");
          }
          c.geo_center = epzero::GeoPoint{gd["lat"].cast<double>(), gd["lon"].cast<double>()};
          c.geo_radius_m = gd["radius_m"].cast<double>();
        } else if (op == "$exists") {
          if (!py::isinstance<py::bool_>(arg)) throw std::invalid_argument("$exists needs a bool (field '" + field + "')");
          if (!arg.cast<bool>()) c.missing = true;
        } else {
          throw std::invalid_argument("unknown filter operator " + op);
        }
        clauses.push_back(epzero::MetaExpr::leaf(std::move(c)));
      }
    } else if (py::isinstance<py::list>(spec) || py::isinstance<py::tuple>(spec) || py::isinstance<py::set>(spec)) {
      clauses.push_back(epzero::MetaExpr::leaf({.field = field, .any_of = meta_list(spec, field)}));
    } else {
      const auto v = meta_value(spec);
      if (!v) throw std::invalid_argument("filter values must be str, int, float or bool (field '" + field + "')");
      clauses.push_back(epzero::MetaExpr::leaf({.field = field, .any_of = {*v}}));
    }
  }
  return epzero::MetaExpr::all(std::move(clauses));
}

class Metadata {
 public:
  Metadata() = default;
  explicit Metadata(epzero::MetadataIndex index) : index_(std::move(index)) {}

  void set(std::uint64_t label, const py::dict& fields) { index_.set(label, meta_fields(fields)); }
  void patch(std::uint64_t label, const py::dict& updates, const std::vector<std::string>& unset) {
    index_.patch(label, meta_fields(updates), unset);
  }
  void set_many(const py::object& labels, const py::list& rows) {
    const auto ids = labels_of(labels, rows.size(), 0);
    std::vector<epzero::MetadataIndex::Fields> parsed;
    parsed.reserve(rows.size());
    for (const auto& row : rows) parsed.push_back(meta_fields(row.cast<py::dict>()));
    py::gil_scoped_release release;
    for (std::size_t i = 0; i < ids.size(); ++i) index_.set(ids[i], parsed[i]);
  }
  void enable_trigram_index(const std::string& field) {
    py::gil_scoped_release release;
    index_.enable_trigram_index(field);
  }
  bool has_trigram_index(const std::string& field) const { return index_.has_trigram_index(field); }
  bool remove(std::uint64_t label) { return index_.remove(label); }
  py::array_t<std::int64_t> select(const py::dict& where) const {
    const auto expr = meta_expr(where);
    std::vector<std::uint64_t> labels;
    {
      py::gil_scoped_release release;
      labels = index_.select_expr(expr);
    }
    py::array_t<std::int64_t> out(static_cast<py::ssize_t>(labels.size()));
    for (std::size_t i = 0; i < labels.size(); ++i) out.mutable_data()[i] = static_cast<std::int64_t>(labels[i]);
    return out;
  }
  std::size_t count(const py::dict& where) const {
    const auto expr = meta_expr(where);
    py::gil_scoped_release release;
    return index_.count_expr(expr);
  }
  py::list facets(const std::string& field, const py::dict& where, std::size_t limit) const {
    const auto expr = meta_expr(where);
    std::vector<std::pair<epzero::MetaValue, std::size_t>> rows;
    {
      py::gil_scoped_release release;
      rows = index_.facets_expr(field, expr, limit);
    }
    py::list out;
    for (const auto& [val, cnt] : rows) out.append(py::make_tuple(meta_object(val), cnt));
    return out;
  }
  py::dict stats(const std::string& field, const py::dict& where) const {
    const auto expr = meta_expr(where);
    epzero::MetaNumericStats s;
    {
      py::gil_scoped_release release;
      s = index_.stats_expr(field, expr);
    }
    py::dict out;
    out["count"] = s.count;
    out["min"] = s.count > 0 ? py::cast(s.min) : py::none();
    out["max"] = s.count > 0 ? py::cast(s.max) : py::none();
    out["sum"] = s.sum;
    out["avg"] = s.count > 0 ? py::cast(s.avg) : py::none();
    return out;
  }
  py::dict get(std::uint64_t label) const {
    py::dict out;
    for (const auto& [name, value] : index_.get(label)) out[py::str(name)] = meta_object(value);
    return out;
  }
  std::size_t size() const { return index_.size(); }
  bool contains(std::uint64_t label) const { return index_.contains(label); }
  void save(const std::filesystem::path& path) const {
    py::gil_scoped_release release;
    index_.save(path.string());
  }
  static Metadata load(const std::filesystem::path& path) {
    py::gil_scoped_release release;
    return Metadata(epzero::MetadataIndex::load(path.string()));
  }

 private:
  epzero::MetadataIndex index_;
};

class TextIndex {
 public:
  TextIndex(float k1, float b, const std::string& stemmer) : index_({.k1 = k1, .b = b, .stemmer = parse_stemmer(stemmer)}) {}
  explicit TextIndex(epzero::TextIndex index) : index_(std::move(index)) {}

  void add(const py::object& labels, const std::vector<std::string>& texts) {
    const auto ids = labels_of(labels, texts.size(), 0);
    py::gil_scoped_release release;
    for (std::size_t i = 0; i < texts.size(); ++i) index_.add(ids[i], texts[i]);
  }
  bool remove(std::uint64_t label) { return index_.remove(label); }
  py::tuple search(const std::string& query, std::size_t k, const py::object& filter,
                   std::size_t max_edits, std::size_t prefix_len) const {
    const epzero::TextSearchOptions opts{.max_edits = max_edits, .prefix_len = prefix_len};
    if (!filter.is_none()) {
      const auto arr = filter.cast<LabelArray>();
      if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
      std::vector<std::uint64_t> allowed(static_cast<std::size_t>(arr.shape(0)));
      for (std::size_t i = 0; i < allowed.size(); ++i) {
        if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
        allowed[i] = static_cast<std::uint64_t>(arr.data()[i]);
      }
      if (allowed.empty()) return ranked({});
      std::vector<epzero::SearchResult> results;
      {
        py::gil_scoped_release release;
        results = index_.search_filtered(query, k, allowed.data(), allowed.size(), opts);
      }
      return ranked(results);
    }
    std::vector<epzero::SearchResult> results;
    {
      py::gil_scoped_release release;
      results = index_.search(query, k, opts);
    }
    return ranked(results);
  }
  void save(const std::filesystem::path& path) const {
    py::gil_scoped_release release;
    index_.save(path.string());
  }
  static TextIndex load(const std::filesystem::path& path) {
    py::gil_scoped_release release;
    return TextIndex(epzero::TextIndex::load(path.string()));
  }
  TextIndex compact() const {
    py::gil_scoped_release release;
    return TextIndex(index_.compacted());
  }
  py::dict storage_stats() const {
    const auto s = index_.storage_stats();
    py::dict out;
    out["documents"] = s.documents;
    out["document_slots"] = s.document_slots;
    out["terms"] = s.terms;
    out["live_terms"] = s.live_terms;
    out["postings"] = s.postings;
    return out;
  }
  const epzero::TextIndex& raw() const noexcept { return index_; }
  std::string stemmer() const { return index_.options().stemmer == epzero::TextIndex::Stemmer::Porter ? "porter" : "none"; }

 private:
  static epzero::TextIndex::Stemmer parse_stemmer(const std::string& name) {
    if (name == "porter") return epzero::TextIndex::Stemmer::Porter;
    if (name == "none") return epzero::TextIndex::Stemmer::None;
    throw std::invalid_argument("stemmer must be 'porter' or 'none', not '" + name + "'");
  }
  epzero::TextIndex index_;
};

class Database {
 public:
  explicit Database(std::unique_ptr<epzero::Database> db) : db_(std::move(db)) {}

  static Database open(const std::filesystem::path& path, std::size_t dim, const std::string& metric, std::size_t max_elements,
                       std::size_t M, std::size_t ef_construction, const std::string& quantization, bool keep_vectors,
                       const std::string& sync, double checkpoint_mb, std::size_t nav_dim, bool nav_rotate,
                       bool fast_build, bool half_vectors, std::size_t code_bits, std::size_t extra_backlinks,
                       bool auto_grow) {
    epzero::DatabaseOptions options;
    options.sync = parse_sync(sync);
    if (!std::isfinite(checkpoint_mb) || checkpoint_mb < 0.0) {
      throw std::invalid_argument("checkpoint_mb must be finite and >= 0");
    }
    const double max_mb = static_cast<double>(std::numeric_limits<std::size_t>::max() >> 20);
    if (checkpoint_mb > max_mb) {
      throw std::invalid_argument("checkpoint_mb is too large");
    }
    options.checkpoint_bytes = static_cast<std::size_t>(checkpoint_mb * 1024.0 * 1024.0);
    options.auto_grow = auto_grow;
    const auto params = make_params(dim, metric, max_elements, M, ef_construction, 42, quantization, keep_vectors,
                                    nav_dim, false, fast_build, half_vectors, extra_backlinks, code_bits, nav_rotate);
    py::gil_scoped_release release;
    return Database(epzero::Database::open(path.string(), params, options));
  }

  void train(const FloatArray& data, std::size_t threads) {
    std::size_t n;
    const float* rows = rows_of(data, db_->dim(), n);
    py::gil_scoped_release release;
    db_->train(rows, n, threads);
  }

  void retrain_nav(const py::object& nav_dim_arg, std::size_t threads) {
    const std::size_t new_nav = nav_dim_arg.is_none() ? 0 : count_arg(nav_dim_arg, "nav_dim");
    py::gil_scoped_release release;
    db_->retrain_nav(new_nav, threads);
  }

  py::dict requantize(bool refine, std::size_t threads) {
    std::pair<double, double> errs;
    {
      py::gil_scoped_release release;
      errs = db_->requantize(refine, threads);
    }
    py::dict out;
    out["code_error_before"] = errs.first;
    out["code_error_after"] = errs.second;
    return out;
  }

  // Inserts or replaces rows; a batch is one log write and one fsync.
  void upsert(const FloatArray& data, const py::object& labels, std::size_t threads) {
    const std::size_t dim = db_->dim();
    std::size_t n;
    const float* rows = rows_of(data, dim, n);
    const auto ids = labels.is_none() ? std::vector<std::uint64_t>{} : labels_of(labels, n, 0);
    py::gil_scoped_release release;
    if (n == 1 && !ids.empty()) {
      db_->upsert(ids[0], rows);
    } else {
      db_->upsert_batch(ids.empty() ? nullptr : ids.data(), rows, n, threads);
    }
  }

  bool remove(std::uint64_t label) {
    py::gil_scoped_release release;
    return db_->remove(label).has_value();
  }

  py::tuple search(const FloatArray& queries, std::size_t k, std::size_t ef, std::size_t rerank, float rerank_z,
                   std::size_t patience, std::size_t threads, const py::object& filter,
                   const std::string& strategy) const {
    const std::size_t dim = db_->dim();
    std::size_t n;
    const float* rows = rows_of(queries, dim, n);
    std::vector<std::uint64_t> allowed;
    const bool has_filter = !filter.is_none();
    if (has_filter) {
      const auto arr = filter.cast<LabelArray>();
      if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
      allowed.resize(static_cast<std::size_t>(arr.shape(0)));
      for (std::size_t i = 0; i < allowed.size(); ++i) {
        if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
        allowed[i] = static_cast<std::uint64_t>(arr.data()[i]);
      }
    }
    const epzero::FilterStrategy chosen = parse_strategy(strategy);
    LabelArray labels({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    FloatArray distances({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    std::int64_t* out_labels = labels.mutable_data();
    float* out_distances = distances.mutable_data();
    {
      py::gil_scoped_release release;
      const epzero::SearchOptions opts{.ef = ef, .patience = patience, .rerank = rerank, .rerank_z = rerank_z, .strategy = chosen};
      if (has_filter && allowed.empty()) {
        for (std::size_t i = 0; i < n * k; ++i) {
          out_labels[i] = -1;
          out_distances[i] = std::numeric_limits<float>::infinity();
        }
      } else {
        db_->search_batch_into(rows, n, k, out_labels, out_distances, opts,
                               has_filter ? allowed.data() : nullptr, allowed.size(), threads);
      }
    }
    return py::make_tuple(labels, distances);
  }

  std::size_t compact(std::size_t threads, bool shrink_capacity) {
    py::gil_scoped_release release;
    return db_->compact(threads, shrink_capacity);
  }

  py::dict health(std::size_t threads) const {
    epzero::IndexHealth h;
    {
      py::gil_scoped_release release;
      h = db_->health(threads);
    }
    py::dict out;
    out["live"] = h.live;
    out["deleted"] = h.deleted;
    out["growth"] = h.growth;
    out["nav_variance_built"] = h.nav_variance_built;
    out["nav_variance_now"] = h.nav_variance_now;
    out["code_error"] = h.code_error;
    out["low_indeg_frac"] = h.low_indeg_frac;
    out["tail_indeg_ratio"] = h.tail_indeg_ratio;
    out["advice"] = h.advice;
    return out;
  }

  py::dict in_degree_stats() const {
    epzero::InDegreeStats s;
    {
      py::gil_scoped_release release;
      s = db_->in_degree_stats();
    }
    return indeg_stats_dict(s);
  }

  py::dict repair_tail(double budget_frac, const std::string& scope, std::size_t backlinks_per_target,
                       std::size_t ef_repair, std::size_t min_safe_indeg, std::size_t budget_nodes,
                       std::size_t threads) {
    epzero::RepairTailOptions opts;
    opts.budget_frac = budget_frac;
    opts.budget_nodes = budget_nodes;
    opts.scope = parse_repair_scope(scope);
    opts.backlinks_per_target = backlinks_per_target;
    opts.ef_repair = ef_repair;
    opts.min_safe_indeg = min_safe_indeg;
    opts.threads = threads;
    epzero::RepairTailResult r;
    {
      py::gil_scoped_release release;
      r = db_->repair_tail(opts);
    }
    return repair_result_dict(r);
  }

  std::size_t refine_links(std::size_t threads, std::size_t ef, std::size_t first, bool around) {
    py::gil_scoped_release release;
    return db_->refine_links(threads, ef, first, around);
  }

  std::size_t refine_growth(double threshold, std::size_t threads, std::size_t max_nodes) {
    py::gil_scoped_release release;
    return db_->refine_growth(threshold, threads, max_nodes);
  }

  std::size_t growth_tail(double threshold) { return db_->growth_tail(threshold); }

  void set_extra_backlinks(std::size_t count) {
    py::gil_scoped_release release;
    db_->set_extra_backlinks(count);
  }

  py::object get_vector(std::uint64_t label) const {
    const std::size_t dim = db_->dim();
    FloatArray out(static_cast<py::ssize_t>(dim));
    bool found = false;
    {
      py::gil_scoped_release release;
      found = db_->get_vector(label, out.mutable_data());
    }
    return found ? py::object(out) : py::none();
  }

  void flush() {
    py::gil_scoped_release release;
    db_->flush();
  }

  void checkpoint() {
    py::gil_scoped_release release;
    db_->checkpoint();
  }

  py::dict recovery() const {
    const auto& r = db_->recovery();
    py::dict out;
    out["loaded_snapshot"] = r.loaded_snapshot;
    out["snapshot_lsn"] = r.snapshot_lsn;
    out["replayed"] = r.replayed;
    out["truncated_bytes"] = r.truncated_bytes;
    out["skipped"] = r.skipped;
    return out;
  }

  const epzero::Database& raw() const { return *db_; }

 private:
  std::unique_ptr<epzero::Database> db_;
};

class PySparseIndex {
 public:
  PySparseIndex() = default;
  explicit PySparseIndex(epzero::SparseIndex idx) : index_(std::move(idx)) {}

  void add(std::uint64_t label, const Uint32Array& indices, const FloatArray& values) {
    if (indices.ndim() != 1 || values.ndim() != 1 || indices.shape(0) != values.shape(0)) {
      throw std::invalid_argument("indices and values must be 1-D arrays of equal length");
    }
    const std::size_t n = static_cast<std::size_t>(indices.shape(0));
    const std::uint32_t* idx = indices.data();
    const float* vals = values.data();
    py::gil_scoped_release release;
    index_.add(label, idx, vals, n);
  }

  bool remove(std::uint64_t label) { return index_.remove(label); }

  py::tuple search(const Uint32Array& indices, const FloatArray& values, std::size_t k,
                   const py::object& filter) const {
    if (indices.ndim() != 1 || values.ndim() != 1 || indices.shape(0) != values.shape(0)) {
      throw std::invalid_argument("indices and values must be 1-D arrays of equal length");
    }
    const std::size_t n = static_cast<std::size_t>(indices.shape(0));
    const std::uint32_t* idx = indices.data();
    const float* vals = values.data();
    if (!filter.is_none()) {
      const auto arr = filter.cast<LabelArray>();
      if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be 1-D");
      std::vector<std::uint64_t> allowed(static_cast<std::size_t>(arr.shape(0)));
      for (std::size_t i = 0; i < allowed.size(); ++i) {
        if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
        allowed[i] = static_cast<std::uint64_t>(arr.data()[i]);
      }
      std::vector<epzero::SearchResult> res;
      {
        py::gil_scoped_release release;
        res = index_.search_filtered(idx, vals, n, k, allowed.data(), allowed.size());
      }
      return ranked(res);
    }
    std::vector<epzero::SearchResult> res;
    {
      py::gil_scoped_release release;
      res = index_.search(idx, vals, n, k);
    }
    return ranked(res);
  }

  PySparseIndex compact() const {
    py::gil_scoped_release release;
    return PySparseIndex(index_.compacted());
  }

  py::dict storage_stats() const {
    const auto s = index_.storage_stats();
    py::dict d;
    d["documents"] = s.documents;
    d["document_slots"] = s.document_slots;
    d["dimensions"] = s.dimensions;
    d["postings"] = s.postings;
    d["blocks"] = s.blocks;
    return d;
  }

  void save(const std::filesystem::path& path) const {
    py::gil_scoped_release release;
    index_.save(path.string());
  }
  static PySparseIndex load(const std::filesystem::path& path) {
    py::gil_scoped_release release;
    return PySparseIndex(epzero::SparseIndex::load(path.string()));
  }
  std::size_t size() const { return index_.size(); }
  bool contains(std::uint64_t label) const { return index_.contains(label); }
  std::vector<std::uint64_t> live_labels() const { return index_.live_labels(); }

 private:
  epzero::SparseIndex index_;
};

class PyMultiVectorIndex {
 public:
  PyMultiVectorIndex(std::size_t dim, const std::string& metric, bool quantize_sq8)
      : index_({.dim = dim, .metric = parse_metric(metric), .quantize_sq8 = quantize_sq8}) {}
  explicit PyMultiVectorIndex(epzero::MultiVectorIndex idx) : index_(std::move(idx)) {}

  void add(std::uint64_t label, const FloatArray& tokens) {
    std::size_t n = 0;
    const float* rows = rows_of(tokens, index_.dim(), n);
    py::gil_scoped_release release;
    index_.add(label, rows, n);
  }

  bool remove(std::uint64_t label) { return index_.remove(label); }

  float score(std::uint64_t label, const FloatArray& query_tokens) const {
    std::size_t n = 0;
    const float* rows = rows_of(query_tokens, index_.dim(), n);
    py::gil_scoped_release release;
    return index_.score(label, rows, n);
  }

  py::tuple search(const FloatArray& query_tokens, std::size_t k, std::size_t candidate_docs,
                   const py::object& filter) const {
    std::size_t n = 0;
    const float* rows = rows_of(query_tokens, index_.dim(), n);
    if (!filter.is_none()) {
      const auto arr = filter.cast<LabelArray>();
      if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be 1-D");
      std::vector<std::uint64_t> allowed(static_cast<std::size_t>(arr.shape(0)));
      for (std::size_t i = 0; i < allowed.size(); ++i) {
        if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
        allowed[i] = static_cast<std::uint64_t>(arr.data()[i]);
      }
      std::vector<epzero::SearchResult> res;
      {
        py::gil_scoped_release release;
        res = index_.search_filtered(rows, n, k, allowed.data(), allowed.size());
      }
      return ranked(res);
    }
    std::vector<epzero::SearchResult> res;
    {
      py::gil_scoped_release release;
      res = index_.search(rows, n, k, candidate_docs);
    }
    return ranked(res);
  }

  PyMultiVectorIndex compact() const {
    py::gil_scoped_release release;
    return PyMultiVectorIndex(index_.compacted());
  }
  void save(const std::filesystem::path& path) const {
    py::gil_scoped_release release;
    index_.save(path.string());
  }
  static PyMultiVectorIndex load(const std::filesystem::path& path) {
    py::gil_scoped_release release;
    return PyMultiVectorIndex(epzero::MultiVectorIndex::load(path.string()));
  }
  const epzero::MultiVectorIndex& raw() const noexcept { return index_; }

 private:
  epzero::MultiVectorIndex index_;
};

class PyBinaryIndex {
 public:
  PyBinaryIndex(std::size_t dim_bits, std::size_t M, std::size_t ef_construction, std::uint64_t seed)
      : index_({.dim_bits = dim_bits, .M = M, .ef_construction = ef_construction, .seed = seed}) {}
  explicit PyBinaryIndex(epzero::BinaryIndex idx) : index_(std::move(idx)) {}

  void add_bits(const Uint8Array& data, const py::object& labels, std::size_t threads) {
    const std::size_t bs = index_.byte_size();
    std::size_t n = 0;
    if (data.ndim() == 1 && static_cast<std::size_t>(data.shape(0)) == bs) {
      n = 1;
    } else if (data.ndim() == 2 && static_cast<std::size_t>(data.shape(1)) == bs) {
      n = static_cast<std::size_t>(data.shape(0));
    } else {
      throw std::invalid_argument("expected uint8 array of shape (n, " + std::to_string(bs) + ")");
    }
    const auto ids = labels.is_none() ? std::vector<std::uint64_t>{} : labels_of(labels, n, 0);
    const std::uint8_t* ptr = data.data();
    py::gil_scoped_release release;
    index_.add_batch_bits(ids.empty() ? nullptr : ids.data(), ptr, n, threads);
  }

  void add_float(const FloatArray& data, const py::object& labels, std::size_t threads) {
    std::size_t n = 0;
    const float* rows = rows_of(data, index_.dim_bits(), n);
    const auto ids = labels.is_none() ? std::vector<std::uint64_t>{} : labels_of(labels, n, 0);
    py::gil_scoped_release release;
    index_.add_batch_float(ids.empty() ? nullptr : ids.data(), rows, n, threads);
  }

  void add_int8(const Int8Array& data, const py::object& labels, std::size_t threads) {
    const std::size_t d = index_.dim_bits();
    std::size_t n = 0;
    if (data.ndim() == 1 && static_cast<std::size_t>(data.shape(0)) == d) {
      n = 1;
    } else if (data.ndim() == 2 && static_cast<std::size_t>(data.shape(1)) == d) {
      n = static_cast<std::size_t>(data.shape(0));
    } else {
      throw std::invalid_argument("expected int8 array of shape (n, " + std::to_string(d) + ")");
    }
    const auto ids = labels.is_none() ? std::vector<std::uint64_t>{} : labels_of(labels, n, 0);
    const std::int8_t* ptr = data.data();
    py::gil_scoped_release release;
    index_.add_batch_int8(ids.empty() ? nullptr : ids.data(), ptr, n, threads);
  }

  bool remove(std::uint64_t label) { return index_.remove(label); }

  PyBinaryIndex compact() const {
    py::gil_scoped_release release;
    return PyBinaryIndex(index_.compacted());
  }

  py::tuple search_bits(const Uint8Array& queries, std::size_t k, std::size_t ef, const py::object& filter,
                        std::size_t threads) const {
    const std::size_t bs = index_.byte_size();
    std::size_t n = 0;
    if (queries.ndim() == 1 && static_cast<std::size_t>(queries.shape(0)) == bs) {
      n = 1;
    } else if (queries.ndim() == 2 && static_cast<std::size_t>(queries.shape(1)) == bs) {
      n = static_cast<std::size_t>(queries.shape(0));
    } else {
      throw std::invalid_argument("expected uint8 query array of shape (n, " + std::to_string(bs) + ")");
    }
    const auto selection = compile_filter(filter);
    LabelArray labels({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    FloatArray distances({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    std::int64_t* ol = labels.mutable_data();
    float* od = distances.mutable_data();
    const std::uint8_t* qptr = queries.data();
    {
      py::gil_scoped_release release;
      epzero::parallel_for(0, n, threads, [&](std::size_t q) {
        const auto res = index_.search_bits(qptr + q * bs, bs, k, ef, selection.get());
        for (std::size_t i = 0; i < k; ++i) {
          ol[q * k + i] = i < res.size() ? static_cast<std::int64_t>(res[i].label) : -1;
          od[q * k + i] = i < res.size() ? res[i].distance : std::numeric_limits<float>::infinity();
        }
      });
    }
    return py::make_tuple(labels, distances);
  }

  py::tuple search_float(const FloatArray& queries, std::size_t k, std::size_t ef, const py::object& filter,
                         std::size_t threads) const {
    const auto selection = compile_filter(filter);
    return batch_search(queries, index_.dim_bits(), k, threads, [&](const float* q, std::size_t kk) {
      return index_.search_float(q, index_.dim_bits(), kk, ef, selection.get());
    });
  }

  void save(const std::filesystem::path& path) const {
    py::gil_scoped_release release;
    index_.save(path.string());
  }
  static PyBinaryIndex load(const std::filesystem::path& path) {
    py::gil_scoped_release release;
    return PyBinaryIndex(epzero::BinaryIndex::load(path.string()));
  }
  const epzero::BinaryIndex& raw() const noexcept { return index_; }

 private:
  std::unique_ptr<epzero::BinaryIndex::Filter> compile_filter(const py::object& filter) const {
    if (filter.is_none()) return nullptr;
    const auto arr = filter.cast<LabelArray>();
    if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
    const auto allowed = labels_of(arr, static_cast<std::size_t>(arr.shape(0)), 0);
    py::gil_scoped_release release;
    return std::make_unique<epzero::BinaryIndex::Filter>(index_.make_filter(allowed.data(), allowed.size()));
  }

  epzero::BinaryIndex index_;
};

class PyGpuIndex {
 public:
  PyGpuIndex(std::size_t dim, const std::string& metric, bool use_fp16, int device_id)
      : index_(dim, parse_metric(metric), use_fp16, device_id) {}

  void add(const FloatArray& data, const py::object& labels) {
    std::size_t n = 0;
    const float* rows = rows_of(data, index_.dim(), n);
    std::vector<std::uint64_t> ids;
    const std::uint64_t* lbl_ptr = nullptr;
    if (!labels.is_none()) {
      ids = labels_of(labels, n, index_.slot_count());
      lbl_ptr = ids.data();
    }
    py::gil_scoped_release release;
    index_.add_batch(lbl_ptr, rows, n);
  }

  bool remove(std::uint64_t label) {
    py::gil_scoped_release release;
    return index_.remove(label);
  }

  std::size_t compact() {
    py::gil_scoped_release release;
    return index_.compact();
  }

  py::tuple search(const FloatArray& queries, std::size_t k, const py::object& allowed_mask,
                   const py::object& filter) const {
    if (!allowed_mask.is_none() && !filter.is_none()) {
      throw std::invalid_argument("pass either allowed_mask or filter, not both");
    }
    std::size_t n = 0;
    const float* rows = rows_of(queries, index_.dim(), n);
    const std::uint8_t* mask_ptr = nullptr;
    Uint8Array mask_arr;
    std::vector<std::uint64_t> allowed_labels;
    const bool has_label_filter = !filter.is_none();
    if (!allowed_mask.is_none()) {
      mask_arr = allowed_mask.cast<Uint8Array>();
      if (mask_arr.ndim() != 1 || static_cast<std::size_t>(mask_arr.shape(0)) != index_.slot_count()) {
        throw std::invalid_argument("allowed_mask must be 1-D uint8 array of length index.slot_count");
      }
      mask_ptr = mask_arr.data();
    } else if (has_label_filter) {
      const auto arr = filter.cast<LabelArray>();
      if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
      allowed_labels.resize(static_cast<std::size_t>(arr.shape(0)));
      for (std::size_t i = 0; i < allowed_labels.size(); ++i) {
        if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
        allowed_labels[i] = static_cast<std::uint64_t>(arr.data()[i]);
      }
    }
    LabelArray labels({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    FloatArray distances({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    std::vector<std::uint64_t> ulabels(n * k);
    {
      py::gil_scoped_release release;
      if (has_label_filter) {
        index_.search_filtered(rows, n, k, ulabels.data(), distances.mutable_data(), allowed_labels.data(),
                               allowed_labels.size());
      } else {
        index_.search_batch(rows, n, k, ulabels.data(), distances.mutable_data(), mask_ptr);
      }
    }
    std::int64_t* ol = labels.mutable_data();
    for (std::size_t i = 0; i < n * k; ++i) {
      ol[i] = ulabels[i] == std::numeric_limits<std::uint64_t>::max() ? -1 : static_cast<std::int64_t>(ulabels[i]);
    }
    return py::make_tuple(labels, distances);
  }

  const epzero::GpuIndex& raw() const noexcept { return index_; }

 private:
  epzero::GpuIndex index_;
};

class PyGpuHnswIndex {
 public:
  explicit PyGpuHnswIndex(std::unique_ptr<epzero::GpuHnswIndex> idx) : index_(std::move(idx)) {}

  static PyGpuHnswIndex from_index(const Index& cpu_index, bool use_fp16, int device_id, bool use_sq8,
                                   bool rerank_on_gpu) {
    py::gil_scoped_release release;
    const auto lock = cpu_index.reading();
    return PyGpuHnswIndex(
        epzero::GpuHnswIndex::from_index(cpu_index.raw(), use_fp16, device_id, use_sq8, rerank_on_gpu));
  }

  void add(const FloatArray& data, const py::object& labels, std::size_t ef_construction) {
    std::size_t n = 0;
    const float* rows = rows_of(data, index_->dim(), n);
    std::vector<std::uint64_t> ids;
    const std::uint64_t* id_ptr = nullptr;
    if (!labels.is_none()) {
      ids = labels_of(labels, n, 0);
      id_ptr = ids.data();
    }
    py::gil_scoped_release release;
    index_->add_batch(id_ptr, rows, n, ef_construction);
  }

  bool remove(std::uint64_t label) {
    py::gil_scoped_release release;
    return index_->remove(label);
  }

  std::size_t compact() {
    py::gil_scoped_release release;
    return index_->compact();
  }

  py::tuple search(const FloatArray& queries, std::size_t k, std::size_t ef, const py::object& allowed_mask,
                   const py::object& filter, std::size_t rerank) const {
    if (!allowed_mask.is_none() && !filter.is_none()) {
      throw std::invalid_argument("pass either allowed_mask or filter, not both");
    }
    std::size_t n = 0;
    const float* rows = rows_of(queries, index_->dim(), n);
    const std::uint8_t* mask_ptr = nullptr;
    Uint8Array mask_arr;
    std::vector<std::uint64_t> allowed_labels;
    const bool has_label_filter = !filter.is_none();
    if (!allowed_mask.is_none()) {
      mask_arr = allowed_mask.cast<Uint8Array>();
      if (mask_arr.ndim() != 1 || static_cast<std::size_t>(mask_arr.shape(0)) != index_->slot_count()) {
        throw std::invalid_argument("allowed_mask must be 1-D uint8 array of length index.slot_count");
      }
      mask_ptr = mask_arr.data();
    } else if (has_label_filter) {
      const auto arr = filter.cast<LabelArray>();
      if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
      allowed_labels.resize(static_cast<std::size_t>(arr.shape(0)));
      for (std::size_t i = 0; i < allowed_labels.size(); ++i) {
        if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
        allowed_labels[i] = static_cast<std::uint64_t>(arr.data()[i]);
      }
    }
    LabelArray labels({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    FloatArray distances({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    std::vector<std::uint64_t> ulabels(n * k);
    {
      py::gil_scoped_release release;
      if (has_label_filter) {
        index_->search_filtered(rows, n, k, ef, ulabels.data(), distances.mutable_data(), allowed_labels.data(),
                                allowed_labels.size(), rerank);
      } else {
        index_->search_batch(rows, n, k, ef, ulabels.data(), distances.mutable_data(), mask_ptr, rerank);
      }
    }
    std::int64_t* ol = labels.mutable_data();
    for (std::size_t i = 0; i < n * k; ++i) {
      ol[i] = ulabels[i] == std::numeric_limits<std::uint64_t>::max() ? -1 : static_cast<std::int64_t>(ulabels[i]);
    }
    return py::make_tuple(labels, distances);
  }

  const epzero::GpuHnswIndex& raw() const noexcept { return *index_; }

 private:
  std::unique_ptr<epzero::GpuHnswIndex> index_;
};

class PyMultiGpuIndex {
 public:
  PyMultiGpuIndex(std::size_t dim, const std::string& metric, bool use_fp16, std::vector<int> device_ids)
      : index_(dim, parse_metric(metric), use_fp16, std::move(device_ids)) {}

  void add(const FloatArray& data, const py::object& labels) {
    std::size_t n = 0;
    const float* rows = rows_of(data, index_.dim(), n);
    std::vector<std::uint64_t> ids;
    const std::uint64_t* id_ptr = nullptr;
    if (!labels.is_none()) {
      ids = labels_of(labels, n, 0);
      id_ptr = ids.data();
    }
    py::gil_scoped_release release;
    index_.add_batch(id_ptr, rows, n);
  }

  bool remove(std::uint64_t label) {
    py::gil_scoped_release release;
    return index_.remove(label);
  }

  std::size_t compact() {
    py::gil_scoped_release release;
    return index_.compact();
  }

  py::tuple search(const FloatArray& queries, std::size_t k, const py::object& filter) const {
    std::size_t n = 0;
    const float* rows = rows_of(queries, index_.dim(), n);
    std::vector<std::uint64_t> allowed_labels;
    const bool has_filter = !filter.is_none();
    if (has_filter) {
      const auto arr = filter.cast<LabelArray>();
      if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
      allowed_labels.resize(static_cast<std::size_t>(arr.shape(0)));
      for (std::size_t i = 0; i < allowed_labels.size(); ++i) {
        if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
        allowed_labels[i] = static_cast<std::uint64_t>(arr.data()[i]);
      }
    }
    LabelArray labels({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    FloatArray distances({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    std::vector<std::uint64_t> ulabels(n * k);
    {
      py::gil_scoped_release release;
      if (has_filter) {
        index_.search_filtered(rows, n, k, ulabels.data(), distances.mutable_data(), allowed_labels.data(),
                               allowed_labels.size());
      } else {
        index_.search_batch(rows, n, k, ulabels.data(), distances.mutable_data());
      }
    }
    std::int64_t* ol = labels.mutable_data();
    for (std::size_t i = 0; i < n * k; ++i) {
      ol[i] = ulabels[i] == std::numeric_limits<std::uint64_t>::max() ? -1 : static_cast<std::int64_t>(ulabels[i]);
    }
    return py::make_tuple(labels, distances);
  }

  const epzero::MultiGpuIndex& raw() const noexcept { return index_; }

 private:
  epzero::MultiGpuIndex index_;
};

class PyMultiGpuHnswIndex {
 public:
  explicit PyMultiGpuHnswIndex(std::unique_ptr<epzero::MultiGpuHnswIndex> idx) : index_(std::move(idx)) {}

  static PyMultiGpuHnswIndex from_index(const Index& cpu_index, bool use_fp16, std::vector<int> device_ids,
                                        bool use_sq8, bool rerank_on_gpu) {
    py::gil_scoped_release release;
    const auto lock = cpu_index.reading();
    return PyMultiGpuHnswIndex(epzero::MultiGpuHnswIndex::from_index(cpu_index.raw(), use_fp16, std::move(device_ids),
                                                                     use_sq8, rerank_on_gpu));
  }

  void add(const FloatArray& data, const py::object& labels, std::size_t ef_construction) {
    std::size_t n = 0;
    const float* rows = rows_of(data, index_->dim(), n);
    std::vector<std::uint64_t> ids;
    const std::uint64_t* id_ptr = nullptr;
    if (!labels.is_none()) {
      ids = labels_of(labels, n, 0);
      id_ptr = ids.data();
    }
    py::gil_scoped_release release;
    index_->add_batch(id_ptr, rows, n, ef_construction);
  }

  bool remove(std::uint64_t label) {
    py::gil_scoped_release release;
    return index_->remove(label);
  }

  std::size_t compact() {
    py::gil_scoped_release release;
    return index_->compact();
  }

  py::tuple search(const FloatArray& queries, std::size_t k, std::size_t ef, const py::object& filter,
                   std::size_t rerank) const {
    std::size_t n = 0;
    const float* rows = rows_of(queries, index_->dim(), n);
    std::vector<std::uint64_t> allowed_labels;
    const bool has_filter = !filter.is_none();
    if (has_filter) {
      const auto arr = filter.cast<LabelArray>();
      if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
      allowed_labels.resize(static_cast<std::size_t>(arr.shape(0)));
      for (std::size_t i = 0; i < allowed_labels.size(); ++i) {
        if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
        allowed_labels[i] = static_cast<std::uint64_t>(arr.data()[i]);
      }
    }
    LabelArray labels({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    FloatArray distances({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(k)});
    std::vector<std::uint64_t> ulabels(n * k);
    {
      py::gil_scoped_release release;
      if (has_filter) {
        index_->search_filtered(rows, n, k, ef, ulabels.data(), distances.mutable_data(), allowed_labels.data(),
                                allowed_labels.size(), rerank);
      } else {
        index_->search_batch(rows, n, k, ef, ulabels.data(), distances.mutable_data(), rerank);
      }
    }
    std::int64_t* ol = labels.mutable_data();
    for (std::size_t i = 0; i < n * k; ++i) {
      ol[i] = ulabels[i] == std::numeric_limits<std::uint64_t>::max() ? -1 : static_cast<std::int64_t>(ulabels[i]);
    }
    return py::make_tuple(labels, distances);
  }

  const epzero::MultiGpuHnswIndex& raw() const noexcept { return *index_; }

 private:
  std::unique_ptr<epzero::MultiGpuHnswIndex> index_;
};

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Epzero: HNSW vector search engine";
  m.def("simd_level", [] { return std::string(epzero::to_string(epzero::active_simd_level())); },
        "SIMD instruction set used by the distance kernels on this CPU");
  m.def("machine", &epzero::machine_name,
        "This CPU's model and SIMD level: what machine-specific settings (prefetching) are measured on.");
  m.def("gpu_available", &epzero::gpu_available,
        "True if Epzero was compiled with CUDA support and a CUDA-capable GPU is usable.");
  m.def("gpu_device_count", &epzero::gpu_device_count, "Number of available CUDA GPU devices.");
  m.def(
      "gpu_device_info",
      [](int device_id) {
        const auto info = epzero::gpu_device_info(device_id);
        py::dict d;
        d["device_id"] = info.device_id;
        d["name"] = info.name;
        d["total_vram_bytes"] = info.total_vram_bytes;
        d["free_vram_bytes"] = info.free_vram_bytes;
        d["sm_major"] = info.sm_major;
        d["sm_minor"] = info.sm_minor;
        d["multiprocessors"] = info.multiprocessors;
        return d;
      },
      py::arg("device_id") = 0, "Hardware properties and VRAM availability for a CUDA GPU.");

  m.def(
      "_plan_auto",
      [](const FloatArray& data, const std::string& metric, std::size_t M, std::size_t ef_construction, std::size_t k,
         float recall, std::size_t threads, std::size_t capacity, std::uint64_t seed, bool with_queries,
         const py::dict& fixed) {
        if (data.ndim() != 2 || data.shape(0) == 0 || data.shape(1) == 0) {
          throw std::invalid_argument("data must be a non-empty 2-D array (rows of vectors)");
        }
        std::size_t rows_n = 0;
        const float* rows = rows_of(data, static_cast<std::size_t>(data.shape(1)), rows_n);  // finite, or a clear error
        auto options = auto_options(metric, M, ef_construction, k, recall, threads, capacity, seed, fixed);
        static const float marker = 0.0f;  // only whether queries were given changes the plan
        if (with_queries) {
          options.queries = &marker;
          options.query_count = 1;
        }
        epzero::AutoPlan plan;
        {
          py::gil_scoped_release release;
          plan = epzero::plan_auto(rows, rows_n, static_cast<std::size_t>(data.shape(1)), options);
        }
        py::dict out;
        out["params"] = params_dict(plan.params);
        out["profile"] = profile_dict(plan.profile);
        out["calibrate"] = plan.calibrate;
        out["tune"] = plan.tune;
        return out;
      },
      py::arg("data"), py::arg("metric"), py::arg("M"), py::arg("ef_construction"), py::arg("k"), py::arg("recall"),
      py::arg("threads"), py::arg("capacity"), py::arg("seed"), py::arg("with_queries"), py::arg("fixed"));
  m.def(
      "_build_auto",
      [](const FloatArray& data, const py::object& labels, const std::string& metric, std::size_t M,
         std::size_t ef_construction, std::size_t k, float recall, std::size_t threads, std::size_t capacity,
         std::uint64_t seed, const py::object& queries, const py::dict& fixed) {
        if (data.ndim() != 2 || data.shape(0) == 0 || data.shape(1) == 0) {
          throw std::invalid_argument("data must be a non-empty 2-D array (rows of vectors)");
        }
        const auto n = static_cast<std::size_t>(data.shape(0));
        const auto dim = static_cast<std::size_t>(data.shape(1));
        std::size_t rows_n = 0;
        const float* rows = rows_of(data, dim, rows_n);  // finite, or a clear error naming the row
        const auto ids = labels_of(labels, n, 0);
        auto options = auto_options(metric, M, ef_construction, k, recall, threads, capacity, seed, fixed);
        FloatArray query_rows;
        if (!queries.is_none()) {
          query_rows = queries.cast<FloatArray>();
          options.queries = rows_of(query_rows, dim, options.query_count);
        }
        std::unique_ptr<epzero::HnswIndex> built;
        {
          py::gil_scoped_release release;
          built = epzero::build_auto(rows, ids.data(), n, dim, options);
        }
        return Index(std::move(built));
      },
      py::arg("data"), py::arg("labels"), py::arg("metric"), py::arg("M"), py::arg("ef_construction"), py::arg("k"),
      py::arg("recall"), py::arg("threads"), py::arg("capacity"), py::arg("seed"), py::arg("queries"),
      py::arg("fixed"));

  py::class_<epzero::SearchFilter, std::shared_ptr<epzero::SearchFilter>>(
      m, "Filter", "The labels a search may return, compiled by Index.filter() for reuse across queries.")
      .def_property_readonly("allowed", &epzero::SearchFilter::allowed, "How many live vectors pass.")
      .def_property_readonly("selectivity", &epzero::SearchFilter::selectivity, "The share of live vectors that pass.")
      .def("__repr__", [](const epzero::SearchFilter& f) {
        return "<epzero.Filter allowing " + std::to_string(f.allowed()) + " vectors (" +
               std::to_string(f.selectivity() * 100.0).substr(0, 5) + "%)>";
      });

  py::class_<Index>(m, "Index")
      .def(py::init<std::size_t, const std::string&, std::size_t, std::size_t, std::size_t, std::uint64_t,
                    const std::string&, bool, std::size_t, bool, bool, bool, std::size_t, std::size_t, bool>(),
           py::arg("dim"), py::arg("metric") = "l2", py::arg("max_elements") = 1'000'000, py::arg("M") = 16,
           py::arg("ef_construction") = 200, py::arg("seed") = 42, py::arg("quantization") = "none",
           py::arg("keep_vectors") = true, py::arg("nav_dim") = 0, py::arg("fill_links") = false,
           py::arg("fast_build") = false, py::arg("half_vectors") = false, py::arg("extra_backlinks") = 0,
           py::arg("code_bits") = 8, py::arg("nav_rotate") = false)
      .def("train", &Index::train, py::arg("data"), py::arg("threads") = 0,
           "SQ8: learn per-dimension ranges before the first add().")
      .def("add", &Index::add, py::arg("data"), py::arg("labels") = py::none(), py::arg("threads") = 0,
           py::arg("recalibrate") = true,
           "Insert rows of `data`; labels default to consecutive ids starting at the number of slots used. With "
           "recalibrate (the default), a batch that takes an automatically calibrated index past twice its "
           "calibrated size recalibrates the beam width on a few hundred of its rows before adding them.")
      .def("remove", &Index::remove, py::arg("label"), "Tombstone a label; returns False if it is absent.")
      .def("reserve", &Index::reserve, py::arg("capacity"),
           "Grows the capacity to `capacity` vectors, copying the nodes and keeping the graph. add() does this\n"
           "by itself when rows don't fit.")
      .def_property_readonly("capacity", &Index::capacity, "How many vectors fit before the index grows.")
      .def("search", &Index::search, py::arg("queries"), py::arg("k") = py::none(), py::arg("ef") = py::none(),
           py::arg("rerank") = py::none(), py::arg("threads") = 1, py::arg("filter") = py::none(),
           py::arg("strategy") = "auto", py::arg("patience") = 0, py::arg("rerank_z") = py::none(),
           py::arg("auto_shift_fallback") = true,
           "Returns (labels, distances), each of shape (n, k). `k`, `ef`, `rerank` and `rerank_z` default to\n"
           "the index's profile: k 10, ef 64 and a re-rank of 2 x k for an index built by hand, the\n"
           "calibrated settings for one from epzero.build(). With `filter` (an epzero.Filter or a list of\n"
           "allowed labels), only those labels are returned; `strategy` forces 'exact', 'inline' or\n"
           "'two-hop' instead of choosing by selectivity. With `patience`, each unfiltered query stops once\n"
           "its best k have gone that many steps unchanged (`ef` then caps the beam): easy queries finish\n"
           "early, hard ones search further. Where fewer than k labels can be returned (a small index, a\n"
           "narrow filter), the remaining places hold label -1 and distance inf.")
      .def("search_stats", &Index::search_stats, py::arg("queries"), py::arg("k") = py::none(),
           py::arg("ef") = py::none(), py::arg("rerank") = py::none(), py::arg("threads") = 1,
           py::arg("filter") = py::none(), py::arg("strategy") = "auto", py::arg("patience") = 0,
           py::arg("rerank_z") = py::none(), py::arg("auto_shift_fallback") = true,
           "Like search(), returning (labels, distances, stats) including distance_computations, nodes_expanded, "
           "shift_fallbacks, and shift_fallback_rate.")
      .def_property_readonly("prefetch", &Index::prefetch, "(depth, lines): how far ahead the search prefetches.")
      .def_property_readonly("profile", &Index::profile,
                             "The search settings this index uses by default, how it was built, and why\n"
                             "(saved with it). Set by epzero.build().")
      .def_property_readonly("params", &Index::params, "The settings the index was created with.")
      .def("recalibrate", &Index::recalibrate, py::arg("queries"), py::arg("recall") = py::none(), py::arg("threads") = 0,
           "Re-measures the beam width that reaches `recall` (default: the profile's target) on `queries`\n"
           "and saves it in the profile, which search() then uses. Pass a few hundred real queries: rows\n"
           "already in the index make the search look easier than it is. Returns {'ef', 'recall'}.")
      .def("health", &Index::health, py::arg("threads") = 0,
           "What the index needs since it was built: its size and tombstones, growth since calibration,\n"
           "how much of the data its principal directions still capture, layer-0 in-degree health, and 'advice'\n"
           "in plain words (empty when nothing needs doing).")
      .def("in_degree_stats", &Index::in_degree_stats,
           "Zero-query layer-0 in-degree summary: mean, min/max, zero/low counts, head/tail means, and tail_ratio.")
      .def("repair_tail", &Index::repair_tail, py::arg("budget_frac") = 0.10, py::arg("scope") = "recent_indeg",
           py::arg("backlinks_per_target") = 4, py::arg("ef_repair") = 100, py::arg("min_safe_indeg") = 4,
           py::arg("budget_nodes") = 0, py::arg("threads") = 0,
           "Zero-memory degree-aware bounded layer-0 tail repair: adds reverse edges to arrival-starved nodes\n"
           "while protecting neighbors with in-degree <= min_safe_indeg from eviction.")
      .def("set_code_bits", &Index::set_code_bits, py::arg("bits"), py::arg("threads") = 0,
           "SQ8 with full vectors: re-encodes every node's codes at `bits` (8 or 4), keeping the graph, so an index\n"
           "built on 8-bit codes can be walked on 4-bit ones (half the bytes per scored node; the re-rank with\n"
           "full vectors then does more of the work, so search with rerank_z, as epzero.build does).")
      .def("requantize", &Index::requantize, py::arg("refine") = true, py::arg("threads") = 0,
           "Refits the 8-bit code ranges on the vectors in the index and re-encodes them, for when vectors\n"
           "added since the build lie outside the ranges (health() says so). `refine` then reconnects every\n"
           "node on the new codes, about half the cost of a rebuild: the links chosen on clipped codes are most\n"
           "of the damage. Returns the code error (the share of the variance the codes miss) before and after.")
      .def("retrain_nav", &Index::retrain_nav, py::arg("nav_dim") = py::none(), py::arg("refine") = false,
           py::arg("threads") = 0,
           "SQ8 with full vectors: refits the principal-direction basis (and code ranges) on live vectors and\n"
           "re-encodes every node in place with zero graph rebuild. Optionally pass a new `nav_dim` or `refine=True`.")
      .def("check_queries", &Index::check_queries, py::arg("queries"), py::arg("threads") = 0,
           "Whether `queries` look like the data: the median distance from a query to its nearest neighbour,\n"
           "against the same for rows of the data. Text queries against image vectors sit far farther, and then\n"
           "recall calibrated on the data overestimates theirs: 'advice' says to recalibrate(queries).")
      .def("get_vectors", &Index::get_vectors, py::arg("labels"),
           "Read a batch of stored vectors in label order. A missing label raises KeyError.")
      .def("get_vector", &Index::get_vector, py::arg("label"),
           "The stored vector of `label` (normalized for cosine). KeyError if it isn't in the index.")
      .def("set_prefetch", &Index::set_prefetch, py::arg("depth") = py::none(), py::arg("lines") = 1,
           "Prefetch `lines` cache lines of `depth` neighbors ahead (None: every neighbor up front).")
      .def("_refine_growth", &Index::refine_growth, py::arg("threshold"), py::arg("threads") = 0,
           py::arg("max_nodes") = 0)
      .def("_growth_tail", &Index::growth_tail, py::arg("threshold"))
      .def("refine_links", &Index::refine_links, py::arg("threads") = 0, py::arg("ef") = 0, py::arg("first") = 0,
           py::arg("around") = false,
           "Once built: every node searches the finished graph and reconnects (ef 0: ef_construction).\n"
           "`first`: only the nodes inserted from that position on, counted over every vector ever added\n"
           "(len(index) before a batch of adds, if nothing was removed). `around`: also the older nodes\n"
           "those link to, so that they can link to the new ones. Returns the number of nodes refined.")
      .def("set_extra_backlinks", &Index::set_extra_backlinks, py::arg("count"),
           "Each later insertion is also linked from this many nearby nodes it did not choose (0: off).\n"
           "Not saved with the index: set it again after load() if the index keeps growing.")
      .def("fill_free_links", &Index::fill_free_links, py::arg("threads") = 0,
           "Once built: gives each node's free layer-0 link slots to its closest two-hop neighbours.\n"
           "Returns the number of links added.")
      .def("tune_prefetch", &Index::tune_prefetch, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64,
           "Times searches of `queries` (a few hundred rows, e.g. sampled from the data) at a grid of\n"
           "prefetch settings and keeps the fastest if it beats the default by 3%. Returns the setting.")
      .def("filter", &Index::make_filter, py::arg("labels"),
           "Compiles the allowed labels into an epzero.Filter, reusable across searches.")
      .def("exact_search", &Index::exact_search, py::arg("queries"), py::arg("k") = 10, py::arg("threads") = 1,
           py::arg("filter") = py::none(), "Exact (labels, distances) by scanning every live vector: the ground truth.")
      .def("explain", &Index::explain, py::arg("query"), py::arg("k"), py::arg("label"), py::arg("ef") = py::none(),
           py::arg("filter") = py::none(),
           "Why `label` is or isn't among search(query, k, ef)'s results. 'cause' is one of returned,\n"
           "not-in-index, filtered-out, not-near-enough (the search was right) or search-missed, with\n"
           "the label's exact rank, whether the walk scored it, and the beam width that finds it.")
      .def("trace", &Index::trace, py::arg("query"), py::arg("k") = 10, py::arg("ef") = py::none(),
           py::arg("auto_shift_fallback") = true)
      .def("compact", &Index::compact, py::arg("threads") = 0, py::arg("shrink_capacity") = false,
           "A new index without deleted vectors; optionally release reserved capacity.")
      .def("save", &Index::save, py::arg("path"))
      .def_static("load", &Index::load, py::arg("path"))
      .def("level", [](const Index& self, std::uint64_t label) { const auto lock = self.reading(); return self.raw().level_of(label); })
      .def("neighbors", [](const Index& self, std::uint64_t label, int layer) { const auto lock = self.reading(); return self.raw().neighbors_of(label, layer); },
           py::arg("label"), py::arg("layer") = 0)
      .def("add_int8", &Index::add_int8, py::arg("data"), py::arg("labels") = py::none(),
           py::arg("scale") = 1.0f / 127.0f, py::arg("threads") = 0,
           "Directly ingests int8 quantized embeddings (scaled by `scale`).")
      .def("build_payload_links", &Index::build_payload_links, py::arg("groups"), py::arg("m_per_node") = 8,
           py::arg("threads") = 0,
           "Builds Qdrant-style intra-group shortcut edges across label groups for fast 0.5-10% filtered search.")
      .def("clear_payload_links", &Index::clear_payload_links, "Removes payload-aware shortcut edges.")
      .def_property_readonly("payload_link_count",
                             [](const Index& self) { const auto lock = self.reading(); return self.raw().payload_link_count(); })
      .def("to_gpu",
           [](const Index& self, bool use_fp16, int device_id, bool use_sq8, bool rerank_on_gpu) {
             return PyGpuHnswIndex::from_index(self, use_fp16, device_id, use_sq8, rerank_on_gpu);
           },
           py::arg("use_fp16") = true, py::arg("device_id") = 0, py::arg("use_sq8") = false,
           py::arg("rerank_on_gpu") = false,
           "Uploads this HNSW index to VRAM for CAGRA-style warp-cooperative GPU batch search (FP32, FP16, or 4x SQ8 with optional on-GPU exact rerank).")
      .def("__contains__", [](const Index& self, std::uint64_t label) { const auto lock = self.reading(); return self.raw().contains(label); })
      .def("__len__", [](const Index& self) { const auto lock = self.reading(); return self.raw().live_count(); })
      .def("__repr__", [](const Index& self) {
        const auto lock = self.reading();
        const auto& index = self.raw();
        const auto& p = index.params();
        const auto& profile = index.profile();
        std::string out = "<epzero.Index: " + grouped(index.live_count()) + " vectors of " + std::to_string(p.dim) + " dimensions, " +
                          std::string(epzero::to_string(p.metric)) + ", " + quantization_name(p.quantization);
        if (p.nav_dim != 0) out += ", walk on " + std::to_string(p.nav_dim) + " directions";
        if (p.code_bits == 4) out += ", 4-bit codes";
        if (p.half_vectors) out += ", 16-bit vectors";
        out += ", ef " + std::to_string(profile.ef);
        if (profile.recall_target > 0.0f) out += " (calibrated for recall " + std::to_string(profile.recall_target).substr(0, 4) + ")";
        return out + ", capacity " + grouped(p.max_elements) + ">";
      })
      .def_property_readonly("dim", [](const Index& self) { return self.raw().params().dim; })
      .def_property_readonly("max_level", [](const Index& self) { const auto lock = self.reading(); return self.raw().max_level(); })
      .def_property_readonly("deleted_count", [](const Index& self) { const auto lock = self.reading(); return self.raw().deleted_count(); })
      .def_property_readonly("memory_bytes", [](const Index& self) { const auto lock = self.reading(); return self.raw().memory_bytes(); })
      .def_property_readonly("simd", [](const Index& self) { return std::string(epzero::to_string(self.raw().simd_level())); });

  py::class_<Guard>(m, "RecallGuard",
                    "Searches an Index at the smallest beam width that keeps live, measured recall above a\n"
                    "target. A sample of queries is re-answered exactly in the background.")
      .def(py::init<const Index&, const py::object&, const py::object&, std::size_t, std::size_t, std::size_t, double,
                    double, std::size_t, std::size_t, bool>(),
           py::arg("index"), py::arg("target") = py::none(), py::arg("initial_ef") = py::none(), py::arg("min_ef") = 16,
           py::arg("max_ef") = 2048, py::arg("min_samples") = 200, py::arg("margin") = 0.01,
           py::arg("sample_rate") = 0.01, py::arg("window") = 1000, py::arg("reference_ef") = 0,
           py::arg("per_query") = false,
           py::keep_alive<1, 2>())  // the guard holds the index
      .def("search", &Guard::search, py::arg("queries"), py::arg("k") = 10, py::arg("threads") = 1,
           py::arg("filter") = py::none(), "Returns (labels, distances), like Index.search.")
      .def("report", &Guard::report,
           "Per segment: its beam width, how often it moved, and the recall estimate with its interval.")
      .def("drain", &Guard::drain, "Waits for the queued exact checks to finish.")
      .def("coverage", &Guard::coverage,
           "Queries observed, re-answered exactly (checked) and skipped because the check queue was full (dropped):\n"
           "a high dropped share means the estimate covers less traffic than sample_rate asks for.");

  py::class_<Metadata>(m, "Metadata",
                       "Fields per label (str, int, float, bool) for filtered search: select(where) returns the\n"
                       "labels that pass, to hand to Index.search(filter=...) or Index.filter().")
      .def(py::init<>())
      .def("set", &Metadata::set, py::arg("label"), py::arg("fields"),
           "Sets `label`'s fields from a dict, replacing any it had.")
      .def("patch", &Metadata::patch, py::arg("label"), py::arg("updates") = py::dict(),
           py::arg("unset") = std::vector<std::string>{},
           "Partially updates `label`'s fields without erasing untouched fields; `unset` removes named fields.")
      .def("set_many", &Metadata::set_many, py::arg("labels"), py::arg("rows"),
           "Sets many labels' fields: rows is a list of dicts, one per label (labels None: 0..n-1).")
      .def("remove", &Metadata::remove, py::arg("label"), "Forgets `label`; returns False if it had no fields.")
      .def("enable_trigram_index", &Metadata::enable_trigram_index, py::arg("field"),
           "Enables a 3-gram inverted index on `field` for sublinear $contains substring queries.")
      .def("has_trigram_index", &Metadata::has_trigram_index, py::arg("field"),
           "True if `field` has an active trigram index.")
      .def("select", &Metadata::select, py::arg("where") = py::dict(),
           "Labels matching `where`, sorted: {field: value}, {field: [values]}, {field: {op: x}} with\n"
           "$eq, $ne, $in, $nin, $gt, $gte, $lt, $lte, $exists (True/False), $prefix, $contains, $icase,\n"
           "or compound boolean keys $and, $or, $not.")
      .def("count", &Metadata::count, py::arg("where") = py::dict(), "Number of labels matching `where`.")
      .def("facets", &Metadata::facets, py::arg("field"), py::arg("where") = py::dict(), py::arg("limit") = 0,
           "Value frequency counts [(value, count), ...] for `field` across labels matching `where`.")
      .def("stats", &Metadata::stats, py::arg("field"), py::arg("where") = py::dict(),
           "Numeric summary {count, min, max, sum, avg} for `field` across labels matching `where`.")
      .def("get", &Metadata::get, py::arg("label"), "`label`'s fields as a dict ({} if none).")
      .def("save", &Metadata::save, py::arg("path"))
      .def_static("load", &Metadata::load, py::arg("path"))
      .def("__len__", &Metadata::size)
      .def("__repr__", [](const Metadata& self) { return "<epzero.Metadata: " + grouped(self.size()) + " labels>"; })
      .def("__contains__", &Metadata::contains);

  py::class_<TextIndex>(m, "TextIndex",
                        "Keyword search (Okapi BM25) over short texts, keyed by the same labels as an Index:\n"
                        "the keyword half of hybrid_search().")
      .def(py::init<float, float, const std::string&>(), py::arg("k1") = 1.2f, py::arg("b") = 0.75f, py::arg("stemmer") = "porter",
           "BM25 with saturation k1 and length normalization b. stemmer 'porter' reduces English words to their\n"
           "stems ('connected' matches 'connections'; +0.017-0.027 nDCG@10 on SciFact and NFCorpus); 'none'\n"
           "matches words as written, for other languages or exact codes.")
      .def("add", &TextIndex::add, py::arg("labels"), py::arg("texts"),
           "Index `texts` under `labels` (None: 0..n-1), replacing any text a label had.")
      .def("remove", &TextIndex::remove, py::arg("label"), "Forget a label; returns False if it is absent.")
      .def("search", &TextIndex::search, py::arg("query"), py::arg("k") = 10, py::arg("filter") = py::none(),
           py::arg("max_edits") = 0, py::arg("prefix_len") = 1,
           "Returns (labels, scores), best first, by BM25 score. Supports CJK bigrams, \"quoted phrases\",\n"
           "prefix wildcards (term*), and fuzzy matching (term~ / term~2 or max_edits=1..2).")
      .def("save", &TextIndex::save, py::arg("path"))
      .def_static("load", &TextIndex::load, py::arg("path"))
      .def("compact", &TextIndex::compact, "A new text index with only live documents, terms and postings.")
      .def_property_readonly("storage_stats", &TextIndex::storage_stats)
      .def_static("tokenize", &epzero::TextIndex::tokenize, py::arg("text"), "The words of a text, before stemming.")
      .def("terms", [](const TextIndex& self, const std::string& text) { return self.raw().terms(text); }, py::arg("text"),
           "The terms a text is indexed and searched by: its words, stemmed if the index stems.")
      .def_property_readonly("stemmer", &TextIndex::stemmer, "'porter' or 'none' (files saved before 0.5 load with 'none').")
      .def("__len__", [](const TextIndex& self) { return self.raw().size(); })
      .def("__repr__", [](const TextIndex& self) { return "<epzero.TextIndex: " + grouped(self.raw().size()) + " documents>"; })
      .def("__contains__", [](const TextIndex& self, std::uint64_t label) { return self.raw().contains(label); });

  m.def(
      "hybrid_search",
      [](const Index& index, const TextIndex& text, const FloatArray& vector, const std::string& query, std::size_t k,
         std::size_t ef, std::size_t candidates, double rrf_k, double vector_weight, double text_weight,
         const py::object& filter) {
        std::size_t n;
        const float* row = rows_of(vector, index.raw().params().dim, n);
        if (n != 1) throw std::invalid_argument("hybrid_search takes one query vector");
        std::vector<std::uint64_t> allowed;
        const bool has_filter = !filter.is_none();
        if (has_filter) {
          if (py::isinstance<epzero::SearchFilter>(filter)) {
            throw std::invalid_argument("hybrid_search filter must be a 1-D sequence of allowed labels");
          }
          const auto arr = filter.cast<LabelArray>();
          if (arr.ndim() != 1) throw std::invalid_argument("filter labels must be a 1-D sequence");
          allowed.resize(static_cast<std::size_t>(arr.shape(0)));
          for (std::size_t i = 0; i < allowed.size(); ++i) {
            if (arr.data()[i] < 0) throw std::invalid_argument("labels must be non-negative");
            allowed[i] = static_cast<std::uint64_t>(arr.data()[i]);
          }
          if (allowed.empty()) return ranked({});
        }
        std::vector<epzero::SearchResult> results;
        {
          py::gil_scoped_release release;
          const auto lock = index.reading();
          epzero::SearchFilter compiled;
          epzero::HybridOptions opts{.ef = ef, .candidates = candidates, .rrf_k = rrf_k,
                                     .vector_weight = vector_weight, .text_weight = text_weight};
          if (has_filter) {
            compiled = index.raw().make_filter(allowed.data(), allowed.size());
            opts.filter = &compiled;
            opts.allowed_labels = allowed.data();
            opts.allowed_count = allowed.size();
          }
          results = epzero::hybrid_search(index.raw(), text.raw(), row, query, k, opts);
        }
        return ranked(results);
      },
      py::arg("index"), py::arg("text_index"), py::arg("vector"), py::arg("text"), py::arg("k") = 10, py::arg("ef") = 0,
      py::arg("candidates") = 50, py::arg("rrf_k") = 60.0, py::arg("vector_weight") = 1.0, py::arg("text_weight") = 1.0,
      py::arg("filter") = py::none(),
      "The k best labels for a query given as a vector and as text: a vector search and a keyword search,\n"
      "each contributing `candidates` results, merged by reciprocal rank fusion. With `filter` (a 1-D sequence\n"
      "of allowed labels), both retrievers restrict to those labels natively. Returns (labels, scores).");
  m.def(
      "fuse_rankings",
      [](const std::vector<std::vector<std::int64_t>>& rankings, std::size_t k, double rrf_k,
         const std::vector<double>& weights) {
        std::vector<std::vector<epzero::SearchResult>> lists;
        for (const auto& ranking : rankings) {
          auto& list = lists.emplace_back();
          for (const auto label : ranking) {
            if (label < 0) throw std::invalid_argument("labels must be non-negative");
            list.push_back({static_cast<std::uint64_t>(label), 0.0f});
          }
        }
        return ranked(epzero::fuse_rankings(lists, k, rrf_k, weights));
      },
      py::arg("rankings"), py::arg("k") = 10, py::arg("rrf_k") = 60.0, py::arg("weights") = std::vector<double>{},
      "Reciprocal rank fusion of ranked label lists (each best first), e.g. from another search engine.\n"
      "Returns (labels, scores) of the k best.");

  py::class_<Database>(m, "Database", "A durable collection: HNSW index + write-ahead log with crash recovery.")
      .def_static("open", &Database::open, py::arg("path"), py::arg("dim"), py::arg("metric") = "l2",
                  py::arg("max_elements") = 1'000'000, py::arg("M") = 16, py::arg("ef_construction") = 200,
                  py::arg("quantization") = "none", py::arg("keep_vectors") = true, py::arg("sync") = "always",
                  py::arg("checkpoint_mb") = 256.0, py::arg("nav_dim") = 0, py::arg("nav_rotate") = false,
                  py::arg("fast_build") = false, py::arg("half_vectors") = false, py::arg("code_bits") = 8,
                  py::arg("extra_backlinks") = 0, py::arg("auto_grow") = true,
                  "Open (or create) a database directory; an existing snapshot's parameters take precedence. "
                  "With auto_grow=True (default), capacity doubles automatically when full.")
      .def("train", &Database::train, py::arg("data"), py::arg("threads") = 0)
      .def("retrain_nav", &Database::retrain_nav, py::arg("nav_dim") = py::none(), py::arg("threads") = 0,
           "Refit SQ8 principal directions and code ranges in place and checkpoint durably.")
      .def("requantize", &Database::requantize, py::arg("refine") = false, py::arg("threads") = 0,
           "Refit SQ8 8-bit code ranges on live vectors (optionally reconnecting links) and checkpoint durably.")
      .def("upsert", &Database::upsert, py::arg("data"), py::arg("labels") = py::none(), py::arg("threads") = 0)
      .def("remove", &Database::remove, py::arg("label"))
      .def("search", &Database::search, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64,
           py::arg("rerank") = 0, py::arg("rerank_z") = 0.0f, py::arg("patience") = 0, py::arg("threads") = 1,
           py::arg("filter") = py::none(), py::arg("strategy") = "auto",
           "Zero-allocation batch search (optionally filtered by a 1-D sequence of allowed labels).")
      .def("compact", &Database::compact, py::arg("threads") = 0, py::arg("shrink_capacity") = false,
           "Online compaction: rebuilds without tombstones off the read lock, swaps atomically, and checkpoints.")
      .def("health", &Database::health, py::arg("threads") = 0,
           "Index health diagnostics: live/deleted counts, growth, nav variance, code error, in-degree health, and advice.")
      .def("in_degree_stats", &Database::in_degree_stats,
           "Zero-query layer-0 in-degree summary across live nodes.")
      .def("repair_tail", &Database::repair_tail, py::arg("budget_frac") = 0.10, py::arg("scope") = "recent_indeg",
           py::arg("backlinks_per_target") = 4, py::arg("ef_repair") = 100, py::arg("min_safe_indeg") = 4,
           py::arg("budget_nodes") = 0, py::arg("threads") = 0,
           "Zero-memory degree-aware bounded layer-0 tail repair, followed by a durable checkpoint.")
      .def("_refine_growth", &Database::refine_growth, py::arg("threshold"), py::arg("threads") = 0,
           py::arg("max_nodes") = 0)
      .def("_growth_tail", &Database::growth_tail, py::arg("threshold"))
      .def("refine_links", &Database::refine_links, py::arg("threads") = 0, py::arg("ef") = 0,
           py::arg("first") = 0, py::arg("around") = false,
           "Reconnect graph links (optionally from `first` onward / `around` them) to repair arrival bias, then checkpoint.")
      .def("set_extra_backlinks", &Database::set_extra_backlinks, py::arg("count"),
           "Link each future insertion from `count` nearby nodes it did not choose (arrival-bias mitigation).")
      .def("get_vector", &Database::get_vector, py::arg("label"),
           "Stored vector for `label` as a float32 array, or None if absent.")
      .def("flush", &Database::flush, "Make every write so far durable (group commit).")
      .def("checkpoint", &Database::checkpoint, "Snapshot the index and truncate the log.")
      .def("recovery", &Database::recovery, "What the last open() recovered.")
      .def_property_readonly("dim", [](const Database& self) { return self.raw().dim(); })
      .def_property_readonly("deleted_count", [](const Database& self) { return self.raw().deleted_count(); })
      .def_property_readonly("memory_bytes", [](const Database& self) { return self.raw().memory_bytes(); })
      .def_property_readonly("capacity", [](const Database& self) { return self.raw().capacity(); })
      .def_property_readonly("params", [](const Database& self) { return params_dict(self.raw().params()); })
      .def("__contains__", [](const Database& self, std::uint64_t label) { return self.raw().contains(label); })
      .def("live_labels", [](const Database& self) { return self.raw().live_labels(); }, py::call_guard<py::gil_scoped_release>())
      .def("__len__", [](const Database& self) { return self.raw().size(); })
      .def("__repr__", [](const Database& self) {
        return "<epzero.Database: " + grouped(self.raw().size()) + " vectors, last log record " + std::to_string(self.raw().last_lsn()) + ">";
      })
      .def_property_readonly("last_lsn", [](const Database& self) { return self.raw().last_lsn(); });

  py::class_<PySparseIndex>(m, "SparseIndex",
                            "Native learned sparse vector index (SPLADE / BGE-M3 / BM42) with Block-Max WAND pruning.")
      .def(py::init<>())
      .def("add", &PySparseIndex::add, py::arg("label"), py::arg("indices"), py::arg("values"),
           "Indexes sparse vector (indices, values) under `label`.")
      .def("remove", &PySparseIndex::remove, py::arg("label"))
      .def("search", &PySparseIndex::search, py::arg("indices"), py::arg("values"), py::arg("k") = 10,
           py::arg("filter") = py::none(), "Returns (labels, scores) maximizing sparse dot product.")
      .def("compact", &PySparseIndex::compact)
      .def_property_readonly("storage_stats", &PySparseIndex::storage_stats)
      .def("save", &PySparseIndex::save, py::arg("path"))
      .def_static("load", &PySparseIndex::load, py::arg("path"))
      .def("__len__", &PySparseIndex::size)
      .def("__contains__", &PySparseIndex::contains)
      .def("live_labels", &PySparseIndex::live_labels, py::call_guard<py::gil_scoped_release>())
      .def("__repr__", [](const PySparseIndex& self) {
        return "<epzero.SparseIndex: " + grouped(self.size()) + " documents>";
      });

  py::class_<PyMultiVectorIndex>(m, "MultiVectorIndex",
                                 "Native multi-vector late-interaction (ColBERT / ColPali MaxSim) index.")
      .def(py::init<std::size_t, const std::string&, bool>(), py::arg("dim"), py::arg("metric") = "cosine",
           py::arg("quantize_sq8") = false)
      .def("add", &PyMultiVectorIndex::add, py::arg("label"), py::arg("tokens"),
           "Stores token embeddings (n_tokens, dim) for `label`.")
      .def("remove", &PyMultiVectorIndex::remove, py::arg("label"))
      .def("score", &PyMultiVectorIndex::score, py::arg("label"), py::arg("query_tokens"))
      .def("search", &PyMultiVectorIndex::search, py::arg("query_tokens"), py::arg("k") = 10,
           py::arg("candidate_docs") = 0, py::arg("filter") = py::none(),
           "MaxSim search returning (labels, scores). Pass filter=labels for 2nd-stage ColBERT reranking.")
      .def("compact", &PyMultiVectorIndex::compact, "Returns a fresh compacted copy with a clean centroid HNSW index.")
      .def("save", &PyMultiVectorIndex::save, py::arg("path"))
      .def_static("load", &PyMultiVectorIndex::load, py::arg("path"))
      .def_property_readonly("dim", [](const PyMultiVectorIndex& self) { return self.raw().dim(); })
      .def_property_readonly("metric", [](const PyMultiVectorIndex& self) { return std::string(epzero::to_string(self.raw().metric())); })
      .def_property_readonly("quantize_sq8", [](const PyMultiVectorIndex& self) { return self.raw().quantize_sq8(); })
      .def_property_readonly("total_tokens", [](const PyMultiVectorIndex& self) { return self.raw().total_tokens(); })
      .def_property_readonly("has_centroid_index", [](const PyMultiVectorIndex& self) { return self.raw().has_centroid_index(); })
      .def("__len__", [](const PyMultiVectorIndex& self) { return self.raw().size(); })
      .def("__contains__", [](const PyMultiVectorIndex& self, std::uint64_t label) { return self.raw().contains(label); })
      .def("live_labels", [](const PyMultiVectorIndex& self) { return self.raw().live_labels(); }, py::call_guard<py::gil_scoped_release>())
      .def("__repr__", [](const PyMultiVectorIndex& self) {
        return "<epzero.MultiVectorIndex: " + grouped(self.raw().size()) + " docs, " +
               grouped(self.raw().total_tokens()) + " tokens>";
      });

  py::class_<PyBinaryIndex>(m, "BinaryIndex",
                            "Native bit-packed binary HNSW index (32x compression, hardware POPCNT Hamming distance).")
      .def(py::init<std::size_t, std::size_t, std::size_t, std::uint64_t>(), py::arg("dim_bits"), py::arg("M") = 16,
           py::arg("ef_construction") = 128, py::arg("seed") = 42)
      .def("add_bits", &PyBinaryIndex::add_bits, py::arg("data"), py::arg("labels") = py::none(), py::arg("threads") = 0)
      .def("add_float", &PyBinaryIndex::add_float, py::arg("data"), py::arg("labels") = py::none(), py::arg("threads") = 0)
      .def("add_int8", &PyBinaryIndex::add_int8, py::arg("data"), py::arg("labels") = py::none(), py::arg("threads") = 0)
      .def("remove", &PyBinaryIndex::remove, py::arg("label"))
      .def("compact", &PyBinaryIndex::compact, "Returns a fresh tombstone-free copy.")
      .def("search_bits", &PyBinaryIndex::search_bits, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64,
           py::arg("filter") = py::none(), py::arg("threads") = 1)
      .def("search_float", &PyBinaryIndex::search_float, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64,
           py::arg("filter") = py::none(), py::arg("threads") = 1)
      .def("save", &PyBinaryIndex::save, py::arg("path"))
      .def_static("load", &PyBinaryIndex::load, py::arg("path"))
      .def_property_readonly("dim_bits", [](const PyBinaryIndex& self) { return self.raw().dim_bits(); })
      .def_property_readonly("byte_size", [](const PyBinaryIndex& self) { return self.raw().byte_size(); })
      .def_property_readonly("deleted_count", [](const PyBinaryIndex& self) { return self.raw().deleted_count(); })
      .def("__len__", [](const PyBinaryIndex& self) { return self.raw().size(); })
      .def("__contains__", [](const PyBinaryIndex& self, std::uint64_t label) { return self.raw().contains(label); })
      .def("__repr__", [](const PyBinaryIndex& self) {
        return "<epzero.BinaryIndex: " + grouped(self.raw().size()) + " vectors of " +
               std::to_string(self.raw().dim_bits()) + " bits>";
      });

  py::class_<PyGpuIndex>(m, "GpuIndex",
                         "CUDA VRAM-resident FP32/FP16 Tensor-Core exact batch search index.")
      .def(py::init<std::size_t, const std::string&, bool, int>(), py::arg("dim"), py::arg("metric") = "l2",
           py::arg("use_fp16") = false, py::arg("device_id") = 0)
      .def("add", &PyGpuIndex::add, py::arg("data"), py::arg("labels") = py::none(),
           "Appends or upserts rows (re-adding an existing label replaces its previous vector).")
      .def("remove", &PyGpuIndex::remove, py::arg("label"),
           "Tombstones `label` on the GPU; returns False if absent.")
      .def("compact", &PyGpuIndex::compact,
           "Compacts deleted slots directly on GPU VRAM, returning the number of tombstones reclaimed.")
      .def("search", &PyGpuIndex::search, py::arg("queries"), py::arg("k") = 10, py::arg("allowed_mask") = py::none(),
           py::arg("filter") = py::none(),
           "Exact batch search; pass either `filter` (1-D allowed labels) or `allowed_mask` (slot uint8 mask).")
      .def_property_readonly("dim", [](const PyGpuIndex& self) { return self.raw().dim(); })
      .def_property_readonly("metric", [](const PyGpuIndex& self) { return std::string(epzero::to_string(self.raw().metric())); })
      .def_property_readonly("use_fp16", [](const PyGpuIndex& self) { return self.raw().use_fp16(); })
      .def_property_readonly("vram_bytes", [](const PyGpuIndex& self) { return self.raw().vram_bytes(); })
      .def_property_readonly("slot_count", [](const PyGpuIndex& self) { return self.raw().slot_count(); })
      .def_property_readonly("deleted_count", [](const PyGpuIndex& self) { return self.raw().deleted_count(); })
      .def("__contains__", [](const PyGpuIndex& self, std::uint64_t label) { return self.raw().contains(label); })
      .def("__len__", [](const PyGpuIndex& self) { return self.raw().size(); });

  py::class_<PyGpuHnswIndex>(m, "GpuHnswIndex",
                             "CUDA VRAM-resident CAGRA-style warp-cooperative GPU HNSW graph index.")
      .def_static("from_index", &PyGpuHnswIndex::from_index, py::arg("index"), py::arg("use_fp16") = true,
                  py::arg("device_id") = 0, py::arg("use_sq8") = false, py::arg("rerank_on_gpu") = false)
      .def("add", &PyGpuHnswIndex::add, py::arg("data"), py::arg("labels") = py::none(),
           py::arg("ef_construction") = 64,
           "Incrementally inserts or upserts vectors directly into the GPU graph.")
      .def("remove", &PyGpuHnswIndex::remove, py::arg("label"),
           "Tombstones `label` on the GPU so searches skip it while preserving graph routing.")
      .def("compact", &PyGpuHnswIndex::compact,
           "Compacts deleted slots out of GPU VRAM and remaps live adjacency lists.")
      .def("search", &PyGpuHnswIndex::search, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64,
           py::arg("allowed_mask") = py::none(), py::arg("filter") = py::none(), py::arg("rerank") = 0,
           "Batched GPU HNSW search (supports ef up to 1024, optional `filter`/`allowed_mask`, and `rerank` for SQ8).")
      .def_property_readonly("dim", [](const PyGpuHnswIndex& self) { return self.raw().dim(); })
      .def_property_readonly("use_fp16", [](const PyGpuHnswIndex& self) { return self.raw().use_fp16(); })
      .def_property_readonly("use_sq8", [](const PyGpuHnswIndex& self) { return self.raw().use_sq8(); })
      .def_property_readonly("rerank_on_gpu", [](const PyGpuHnswIndex& self) { return self.raw().rerank_on_gpu(); })
      .def_property_readonly("vram_bytes", [](const PyGpuHnswIndex& self) { return self.raw().vram_bytes(); })
      .def_property_readonly("slot_count", [](const PyGpuHnswIndex& self) { return self.raw().slot_count(); })
      .def_property_readonly("deleted_count", [](const PyGpuHnswIndex& self) { return self.raw().deleted_count(); })
      .def("__contains__", [](const PyGpuHnswIndex& self, std::uint64_t label) { return self.raw().contains(label); })
      .def("__len__", [](const PyGpuHnswIndex& self) { return self.raw().size(); });

  py::class_<PyMultiGpuIndex>(m, "MultiGpuIndex",
                              "Multi-GPU sharded exact search index with parallel device fan-out and k-way merge.")
      .def(py::init<std::size_t, const std::string&, bool, std::vector<int>>(), py::arg("dim"),
           py::arg("metric") = "l2", py::arg("use_fp16") = false, py::arg("device_ids") = std::vector<int>{})
      .def("add", &PyMultiGpuIndex::add, py::arg("data"), py::arg("labels") = py::none())
      .def("remove", &PyMultiGpuIndex::remove, py::arg("label"))
      .def("compact", &PyMultiGpuIndex::compact)
      .def("search", &PyMultiGpuIndex::search, py::arg("queries"), py::arg("k") = 10, py::arg("filter") = py::none())
      .def_property_readonly("dim", [](const PyMultiGpuIndex& self) { return self.raw().dim(); })
      .def_property_readonly("metric", [](const PyMultiGpuIndex& self) { return std::string(epzero::to_string(self.raw().metric())); })
      .def_property_readonly("use_fp16", [](const PyMultiGpuIndex& self) { return self.raw().use_fp16(); })
      .def_property_readonly("device_ids", [](const PyMultiGpuIndex& self) { return self.raw().device_ids(); })
      .def_property_readonly("vram_bytes", [](const PyMultiGpuIndex& self) { return self.raw().vram_bytes(); })
      .def_property_readonly("deleted_count", [](const PyMultiGpuIndex& self) { return self.raw().deleted_count(); })
      .def("__contains__", [](const PyMultiGpuIndex& self, std::uint64_t label) { return self.raw().contains(label); })
      .def("__len__", [](const PyMultiGpuIndex& self) { return self.raw().size(); });

  py::class_<PyMultiGpuHnswIndex>(
      m, "MultiGpuHnswIndex",
      "Multi-GPU sharded HNSW graph index with FP16/SQ8 VRAM compression, parallel fan-out, and k-way merge.")
      .def_static("from_index", &PyMultiGpuHnswIndex::from_index, py::arg("index"), py::arg("use_fp16") = true,
                  py::arg("device_ids") = std::vector<int>{}, py::arg("use_sq8") = false,
                  py::arg("rerank_on_gpu") = false)
      .def("add", &PyMultiGpuHnswIndex::add, py::arg("data"), py::arg("labels") = py::none(),
           py::arg("ef_construction") = 64)
      .def("remove", &PyMultiGpuHnswIndex::remove, py::arg("label"))
      .def("compact", &PyMultiGpuHnswIndex::compact)
      .def("search", &PyMultiGpuHnswIndex::search, py::arg("queries"), py::arg("k") = 10, py::arg("ef") = 64,
           py::arg("filter") = py::none(), py::arg("rerank") = 0)
      .def_property_readonly("dim", [](const PyMultiGpuHnswIndex& self) { return self.raw().dim(); })
      .def_property_readonly("metric", [](const PyMultiGpuHnswIndex& self) { return std::string(epzero::to_string(self.raw().metric())); })
      .def_property_readonly("use_fp16", [](const PyMultiGpuHnswIndex& self) { return self.raw().use_fp16(); })
      .def_property_readonly("use_sq8", [](const PyMultiGpuHnswIndex& self) { return self.raw().use_sq8(); })
      .def_property_readonly("rerank_on_gpu", [](const PyMultiGpuHnswIndex& self) { return self.raw().rerank_on_gpu(); })
      .def_property_readonly("device_ids", [](const PyMultiGpuHnswIndex& self) { return self.raw().device_ids(); })
      .def_property_readonly("vram_bytes", [](const PyMultiGpuHnswIndex& self) { return self.raw().vram_bytes(); })
      .def_property_readonly("deleted_count", [](const PyMultiGpuHnswIndex& self) { return self.raw().deleted_count(); })
      .def("__contains__", [](const PyMultiGpuHnswIndex& self, std::uint64_t label) { return self.raw().contains(label); })
      .def("__len__", [](const PyMultiGpuHnswIndex& self) { return self.raw().size(); });
}
