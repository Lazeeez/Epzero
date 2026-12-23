#include "epzero/auto.h"
#include "epzero/gpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "epzero/parallel.h"
#include "pca.h"

namespace epzero {
namespace {

// Walking on principal directions paid off at 960 and 1536 dimensions (GIST1M, DBpedia OpenAI) and
// lost at 96-128 (DEEP, GloVe, SIFT), where an 8-bit record is already one or two cache lines.
// Nothing between was measured, so this threshold is provisional.
constexpr std::size_t kNavMinDim = 256;
// The directions kept: enough for this share of the variance. The winners kept about 80% (GIST at
// 96 directions: 0.83; DBpedia at 256: 0.80), as the re-rank repairs what the walk gets wrong.
constexpr double kNavVariance = 0.80;
// Below a 4x smaller record, the walk saves too little to pay for projecting the query and re-ranking.
constexpr std::size_t kNavMinSaving = 4;
// 4-bit walks often want more directions: each code carries less, and their records are half as long, so walking
// on half the dimensions still saves as much. Tuned on arXiv-1M and AG News (private system, recall 0.95): 352 and 416
// directions searched 1.9x and 1.6x as fast at k = 100 as the 8-bit rule's 160 and 192, and 1.3x and 1.0x at
// k = 10. On datasets held out of the tuning, GIST and COCO's text queries reached recall 0.95 at k = 100,
// which 4-bit walks on the 8-bit rule's directions never did. GooAQ needs 388 of its 768 for 95%, so it walks
// on every dimension, as with 8 bits (at 384 directions it was 1.25x as fast at k = 100, 0.93x at k = 10).
// It failed on fresh data at 3072 dimensions (Simple Wikipedia, see build_auto), so its count is a candidate
// that a trial times against the 8-bit rule's.
constexpr double kNav4Variance = 0.95;
constexpr std::size_t kNav4MinSaving = 2;
constexpr std::size_t kNavRound = 32;  // whole SIMD blocks
constexpr std::size_t kNavRerank = 300;
constexpr float kNavRerankZ = 3.0f;
constexpr std::size_t kCalibrationQueries = 500;
// Prefetch settings are timed on 300 queries at ef 96 or below, and proportionally fewer at wider beams
// (at least 50), so each timed pass stays about as long: GloVe-100 calibrates to ef 600, where 300
// queries made the timing 9 s of a 60 s build on a Xeon Gold 6226.
constexpr std::size_t kTuneQueries = 300;
constexpr std::size_t kTuneEf = 96;
constexpr std::size_t kMinTuneQueries = 50;
constexpr std::size_t kMaxEf = 4096;
// The fewest rows 8-bit code ranges are fitted on when the planner chooses them (see plan_auto).
constexpr std::size_t kMinCodeRows = 1000;
// 4-bit codes are tried only from this many codes per node: below it a record's codes are one or two
// cache lines either way (100 dimensions: 236 bytes with links at 8 bits, 200 at 4, four lines each).
constexpr std::size_t kCodeBitsMinCodes = 128;
// 4-bit codes are kept only if their search at the recall target is this much faster than 8-bit's
// (smaller differences are within the timing's noise, as for prefetch settings).
constexpr double kCodeBitsMinGain = 0.03;
constexpr double kTimingSeconds = 0.25;  // each timed setting runs at least this long, and three passes
// The direction-count trial (AutoOptions::measure_nav): the counts tried besides none and the variance
// rule's, at most half the dimensions; the sample each is built on, and the rows held out of it to calibrate
// and time on when no queries are given. Below kTrialMinRows the trial's builds would be the whole build.
constexpr std::size_t kTrialCounts[] = {128, 192, 256, 384, 512};
constexpr std::size_t kTrialRows = 100'000;
constexpr std::size_t kTrialHeld = 1000;
constexpr std::size_t kTrialMinRows = 20'000;
// check_walk decides between a walk and none, a far coarser choice (3-28x apart on COCO), so a smaller sample.
constexpr std::size_t kWalkTrialRows = 50'000;
// check_walk's trial runs only for queries unlike the data, judged as check_queries judges them, on this many
// rows sampled before the build (a brute-force pass of well under a second).
constexpr std::size_t kShiftSampleRows = 20'000;
// Advice thresholds: tombstones still cost search time; growth makes a calibrated beam stale; a fall in
// the variance the directions hold means the data moved away from what the walk was built for.
constexpr double kCompactShare = 0.2;
constexpr double kRecalibrateGrowth = 0.25;
constexpr double kNavVarianceDrop = 0.05;
constexpr std::size_t kHealthSample = 5000;
constexpr double kCodeErrorLimit = 0.01;
constexpr std::size_t kQueryCheckSample = 200;
constexpr double kShiftRatio = 1.5;  // between 1.09 (queries like the data) and 2.26 (text against images)

std::string percent(double share) { return std::to_string(static_cast<int>(share * 100.0 + 0.5)) + "%"; }

void note(IndexProfile& profile, std::string setting, std::string why) {
  profile.notes.emplace_back(std::move(setting), std::move(why));
}

// Rows `rows` of `data`, copied into one block.
std::vector<float> gather(const float* data, std::size_t dim, const std::vector<std::size_t>& rows) {
  std::vector<float> out(rows.size() * dim);
  for (std::size_t i = 0; i < rows.size(); ++i) std::copy_n(data + rows[i] * dim, dim, out.data() + i * dim);
  return out;
}

// `count` distinct rows of [0, n), in increasing order.
std::vector<std::size_t> sample_rows(std::size_t n, std::size_t count, std::uint64_t seed) {
  count = std::min(count, n);
  std::vector<std::size_t> rows;
  if (count * 2 > n) {  // most of them: take every row and drop at random
    rows.resize(n);
    for (std::size_t i = 0; i < n; ++i) rows[i] = i;
    std::shuffle(rows.begin(), rows.end(), std::mt19937_64(seed));
    rows.resize(count);
  } else {
    std::unordered_set<std::size_t> picked;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, n - 1);
    while (picked.size() < count) picked.insert(pick(rng));
    rows.assign(picked.begin(), picked.end());
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

// The smallest beam width reaching the recall target on `queries`, which must not be in the graph:
// a row already in it is linked to its own nearest neighbours, which makes its search far easier
// than a real query's (GloVe: 0.95 that way, 0.87 on rows held out). Returns (ef, recall reached).
using Truth = std::vector<std::vector<std::uint64_t>>;

// Each query's exact top k (sorted labels): a scan of every vector, so a build that calibrates twice on the
// same queries (8-bit and 4-bit codes) computes it once.
Truth exact_truth(const HnswIndex& index, const float* queries, std::size_t count, std::size_t k, std::size_t threads) {
  const std::size_t dim = index.params().dim;
  Truth truth(count);
  const std::size_t live = index.live_count();
  if (count > 0 && k > 0 && k <= 256 && live * dim >= 2'000'000 && gpu_available()) {
    const std::vector<std::uint64_t> labels = index.live_labels();
    if (labels.size() == live) {
      std::vector<float> base(live * dim);
      parallel_for(0, live, threads, [&](std::size_t i) { (void)index.get_vector(labels[i], base.data() + i * dim); });
      std::vector<std::uint32_t> idxs(count * k);
      std::vector<float> dists(count * k);
      if (gpu_exact_knn(base.data(), live, queries, count, dim, index.params().metric, k, idxs.data(), dists.data(),
                        /*use_fp16=*/false)) {
        for (std::size_t q = 0; q < count; ++q) {
          truth[q].reserve(k);
          for (std::size_t j = 0; j < k; ++j) {
            const std::uint32_t slot = idxs[q * k + j];
            if (slot < live) truth[q].push_back(labels[slot]);
          }
          std::sort(truth[q].begin(), truth[q].end());
        }
        return truth;
      }
    }
  }
  parallel_for(0, count, threads, [&](std::size_t q) {
    for (const auto& r : index.exact_search(queries + q * dim, k)) truth[q].push_back(r.label);
    std::sort(truth[q].begin(), truth[q].end());
  });
  return truth;
}

std::pair<std::size_t, float> calibrate(const HnswIndex& index, const float* queries, std::size_t count,
                                        const IndexProfile& profile, float target, std::size_t threads,
                                        const Truth* known = nullptr) {
  const std::size_t dim = index.params().dim;
  const std::size_t k = profile.k;
  const Truth truth = known != nullptr ? *known : exact_truth(index, queries, count, k, threads);
  const auto recall = [&](std::size_t ef) {
    std::atomic<std::size_t> hits{0};
    std::size_t expected = 0;
    for (const auto& t : truth) expected += t.size();
    parallel_for(0, count, threads, [&](std::size_t q) {
      const auto found = index.search(queries + q * dim, k,
                                      {.ef = std::max(ef, k), .rerank = profile.rerank, .rerank_z = profile.rerank_z});
      std::size_t h = 0;
      for (const auto& r : found) h += std::binary_search(truth[q].begin(), truth[q].end(), r.label) ? 1 : 0;
      hits += h;
    });
    return expected == 0 ? 1.0f : static_cast<float>(hits.load()) / static_cast<float>(expected);
  };

  // A beam below k measures as k (the search widens it), so the answer is at least k: a lower one would
  // run unmeasured at a smaller k (a beam of 2 for k = 1 missed rows added since).
  std::size_t low = k - 1;
  std::size_t ef = std::max<std::size_t>(16, k);
  float reached = recall(ef);
  while (reached < target && ef < kMaxEf) {
    low = ef;
    ef *= 2;
    reached = recall(ef);
  }
  if (reached < target) return {ef, reached};  // out of reach at these graph settings: the widest beam
  while (ef - low > std::max<std::size_t>(2, ef / 16)) {  // narrow to within about 6%
    const std::size_t middle = (low + ef) / 2;
    const float r = recall(middle);
    if (r >= target) {
      ef = middle;
      reached = r;
    } else {
      low = middle;
    }
  }
  return {ef, reached};
}

// Seconds per query of searching `queries` on one thread with `options` (the fastest of at least three
// passes and kTimingSeconds), for comparing two settings of the same index.
double time_search(const HnswIndex& index, const float* queries, std::size_t count, std::size_t k,
                   const SearchOptions& options) {
  const std::size_t dim = index.params().dim;
  using clock = std::chrono::steady_clock;
  double best = std::numeric_limits<double>::max();
  double total = 0.0;
  for (int pass = 0; (pass < 3 || total < kTimingSeconds) && pass < 50; ++pass) {
    const auto start = clock::now();
    for (std::size_t q = 0; q < count; ++q) (void)index.search(queries + q * dim, k, options);
    const double seconds = std::chrono::duration<double>(clock::now() - start).count();
    best = std::min(best, seconds);
    total += seconds;
  }
  return best / static_cast<double>(std::max<std::size_t>(count, 1));
}

// check_queries's ratio before any index exists: the median distance from a query to its nearest row of a sample,
// over the median distance from a sampled row to its nearest other row of it, by brute force.
double query_shift(const float* data, std::size_t n, std::size_t dim, Metric metric, const float* queries, std::size_t count,
                   std::uint64_t seed, std::size_t threads) {
  const std::vector<std::size_t> picked = sample_rows(n, std::min(n, kShiftSampleRows), seed + 5);
  std::vector<float> sample = gather(data, dim, picked);
  const std::size_t q = std::min(count, kQueryCheckSample);
  std::vector<float> probes(queries, queries + q * dim);
  if (metric == Metric::Cosine) {
    for (std::size_t i = 0; i < picked.size(); ++i) normalize(sample.data() + i * dim, dim);
    for (std::size_t i = 0; i < q; ++i) normalize(probes.data() + i * dim, dim);
  }
  const DistanceFn distance = get_distance_fn(metric, active_simd_level());
  const auto nearest = [&](const float* v, std::size_t skip) {
    double best = std::numeric_limits<double>::max();
    for (std::size_t r = 0; r < picked.size(); ++r) {
      if (r != skip) best = std::min(best, static_cast<double>(distance(v, sample.data() + r * dim, dim)));
    }
    return best;
  };
  const std::size_t rows = std::min(picked.size(), kQueryCheckSample);
  std::vector<double> query_distance(q), row_distance(rows);
  parallel_for(0, q, threads, [&](std::size_t i) { query_distance[i] = nearest(probes.data() + i * dim, picked.size()); });
  const std::size_t stride = std::max<std::size_t>(1, picked.size() / rows);
  parallel_for(0, rows, threads, [&](std::size_t i) { row_distance[i] = nearest(sample.data() + i * stride * dim, i * stride); });
  const auto median = [](std::vector<double>& v) {
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
  };
  const double rd = median(row_distance), qd = median(query_distance);
  return rd > 0.0 ? qd / rd : (qd > 0.0 ? 1e9 : 1.0);
}

struct NavTrial {
  std::size_t nav = 0;
  std::string why;
};

// One candidate of a trial: a direction count and the code width walked on it.
struct TrialArm {
  std::size_t nav = 0;
  std::size_t bits = 8;
};

struct TrialResult {
  std::size_t best = 0;  // index into the arms; arms.size() when none reached the target
  std::string tried;     // each arm's timing or recall, for the reason
  std::vector<double> seconds;  // per arm; 0 where it missed the target
  std::size_t rows = 0;
  bool own = false;
};

// Builds a trial index on a sample of the data for each arm (build_auto with that count and width fixed,
// tuning prefetch per arm unless the caller fixed it), calibrated on the timing queries' first half (or all
// of them, if they are the caller's), then timed on all of them on one thread: the fastest arm that reaches
// the recall target.
TrialResult run_trial(const float* data, std::size_t n, std::size_t dim, const AutoOptions& options,
                      const std::vector<TrialArm>& arms, std::size_t sample_rows_wanted,
                      const std::function<std::string(const TrialArm&)>& name) {
  const bool own = options.queries != nullptr && options.query_count > 0;
  const std::size_t held_count = own ? 0 : std::min(kTrialHeld, n / 5);
  const std::size_t rows = std::min(sample_rows_wanted, n - held_count);
  std::vector<std::size_t> picked = sample_rows(n, rows + held_count, options.seed + 3);
  std::shuffle(picked.begin(), picked.end(), std::mt19937_64(options.seed + 4));
  std::vector<std::size_t> held(picked.begin(), picked.begin() + static_cast<std::ptrdiff_t>(held_count));
  std::vector<std::size_t> kept(picked.begin() + static_cast<std::ptrdiff_t>(held_count), picked.end());
  std::sort(kept.begin(), kept.end());
  const std::vector<float> sample = gather(data, dim, kept);
  const std::vector<float> held_rows = gather(data, dim, held);
  const float* timing = own ? options.queries : held_rows.data();
  const std::size_t timing_count = own ? std::min<std::size_t>(options.query_count, kTrialHeld) : held.size();
  const std::size_t calibration_count = own ? timing_count : std::max<std::size_t>(1, timing_count / 2);

  TrialResult result{arms.size(), "", std::vector<double>(arms.size(), 0.0), kept.size(), own};
  double best_seconds = std::numeric_limits<double>::max();
  for (std::size_t a = 0; a < arms.size(); ++a) {
    AutoOptions o = options;
    o.measure_nav = false;
    o.check_walk = false;
    o.measure_code_bits = false;
    o.capacity = 0;
    o.fixed.nav_dim = arms[a].nav;
    o.fixed.code_bits = arms[a].bits;
    o.queries = timing;
    o.query_count = calibration_count;
    const auto index = build_auto(sample.data(), nullptr, kept.size(), dim, o);
    const IndexProfile& p = index->profile();
    if (!result.tried.empty()) result.tried += ", ";
    if (p.recall_measured < options.recall) {
      result.tried += name(arms[a]) + ": recall " + std::to_string(p.recall_measured).substr(0, 5);
      continue;
    }
    const double seconds = time_search(*index, timing, timing_count, p.k, {.ef = p.ef, .rerank = p.rerank, .rerank_z = p.rerank_z});
    result.tried += name(arms[a]) + ": " + std::to_string(static_cast<int>(seconds * 1e6 + 0.5)) + " us";
    result.seconds[a] = seconds;
    if (seconds < best_seconds) {
      best_seconds = seconds;
      result.best = a;
    }
  }
  return result;
}

std::string trial_place(const TrialResult& r) {
  return std::to_string(r.rows) + " rows, timed on " + (r.own ? "your queries" : "rows held out");
}

// The direction count whose trial index on a sample searches fastest at the recall target (see
// AutoOptions::measure_nav), walked at the width fixed (8 bits otherwise).
NavTrial nav_by_trial(const float* data, std::size_t n, std::size_t dim, const AutoOptions& options, std::size_t rule,
                      std::vector<std::size_t> counts, std::size_t sample_rows_wanted) {
  std::sort(counts.begin(), counts.end());
  counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
  std::vector<TrialArm> arms;
  for (const std::size_t c : counts) arms.push_back({c, options.fixed.code_bits.value_or(8)});
  const TrialResult r = run_trial(data, n, dim, options, arms, sample_rows_wanted,
                                  [](const TrialArm& arm) { return std::to_string(arm.nav); });
  NavTrial best{r.best < arms.size() ? arms[r.best].nav : rule, ""};
  best.why = (r.best == arms.size() ? std::string("no count reached the target on the trial; the rule's ")
                                    : std::string("the fastest at the recall target on ")) +
             trial_place(r) + " (" + r.tried + "; 0 is no walk)";
  return best;
}

}  // namespace

AutoPlan plan_auto(const float* data, std::size_t n, std::size_t dim, const AutoOptions& options) {
  if (data == nullptr || n == 0 || dim == 0) throw std::invalid_argument("build_auto needs at least one vector");
  if (!(options.recall > 0.0f && options.recall <= 1.0f)) throw std::invalid_argument("recall must be in (0, 1]");
  if (options.k == 0) throw std::invalid_argument("k must be at least 1");
  const AutoFixed& fixed = options.fixed;
  AutoPlan plan;
  HnswParams& params = plan.params;
  IndexProfile& profile = plan.profile;
  params.dim = dim;
  params.metric = options.metric;
  params.max_elements = std::max(options.capacity, n);
  params.M = options.M;
  params.ef_construction = options.ef_construction;
  params.seed = options.seed;
  params.keep_vectors = true;
  const std::string yours = "set by you";

  // Code ranges fitted on a handful of rows clamp the rows added later: built from one vector and grown to 2,000,
  // a vector's own top hit was found 28% of the time (dim 8). Below kMinCodeRows the vectors stay full precision.
  const bool few_rows = !fixed.quantization && n < kMinCodeRows;
  params.quantization = few_rows ? Quantization::None : fixed.quantization.value_or(Quantization::SQ8);
  note(profile, "quantization",
       fixed.quantization ? yours
       : few_rows ? "off: " + std::to_string(n) + " rows are too few to fit 8-bit code ranges (" +
                        std::to_string(kMinCodeRows) + " needed); vectors stay full precision"
                  : "8-bit codes: a quarter of the memory traffic, re-ranked with the full vectors");

  std::size_t nav = 0;
  if (fixed.nav_dim) {
    nav = *fixed.nav_dim;
    note(profile, "nav_dim", yours);
  } else if (params.quantization != Quantization::SQ8) {
    note(profile, "nav_dim", "off: principal directions need 8-bit codes");
  } else if (dim < kNavMinDim) {
    note(profile, "nav_dim", "off: below " + std::to_string(kNavMinDim) + " dimensions an 8-bit record is already short");
  } else {
    const auto row = [&](std::size_t i, float* out) {
      std::copy_n(data + i * dim, dim, out);
      if (options.metric == Metric::Cosine) normalize(out, dim);
    };
    const bool four_bit = fixed.code_bits == 4;
    const double share = four_bit ? kNav4Variance : kNavVariance;
    const std::size_t saving = four_bit ? kNav4MinSaving : kNavMinSaving;
    const std::size_t most = dim / saving;  // the most directions worth walking on
    const auto held = pca::variance_held(row, n, dim, most, options.seed, options.threads);
    const auto enough = std::find_if(held.begin(), held.end(), [&](double h) { return h >= share; });
    if (enough == held.end()) {
      note(profile, "nav_dim", "off: " + std::to_string(most) + " principal directions hold only " +
                                   percent(held.empty() ? 0.0 : held.back()) + " of the variance");
    } else {
      const std::size_t needed = static_cast<std::size_t>(enough - held.begin()) + 1;
      nav = std::min(dim, (needed + kNavRound - 1) / kNavRound * kNavRound);
      if (nav * saving > dim) nav = std::max<std::size_t>(kNavRound, dim / saving / kNavRound * kNavRound);
      note(profile, "nav_dim", std::to_string(needed) + " principal directions hold " + percent(share) +
                                   " of the variance" + (four_bit ? " (4-bit codes need more of it)" : ""));
    }
  }
  params.nav_dim = nav;
  if (nav != 0 && (params.quantization != Quantization::SQ8 || nav > dim)) {
    throw std::invalid_argument("nav_dim needs 8-bit quantization and at most dim directions");
  }
  if (options.M == 0 || options.preset == BuildPreset::HighRecall) {
    const bool high_target = options.recall >= 0.97f || options.preset == BuildPreset::HighRecall;
    if (high_target && nav == 0 && dim >= 64) {
      params.M = 32;
      params.ef_construction = std::max<std::size_t>(params.ef_construction, 300);
      note(profile, "M", "32: flat/isotropic spectrum at high recall (avoids GloVe-style recall plateau)");
    } else if (high_target) {
      params.M = 24;
      params.ef_construction = std::max<std::size_t>(params.ef_construction, 240);
      note(profile, "M", "24: high-recall preset / adaptive M");
    } else {
      params.M = 16;
    }
  }
  // 16-bit full vectors halve the largest part of the index, but were 5-17% slower on GIST1M and lost
  // 0.003-0.004 recall on OpenAI embeddings (private system), so they are only ever the caller's choice.
  params.half_vectors = fixed.half_vectors.value_or(false);
  note(profile, "half_vectors", fixed.half_vectors ? yours
                                : "off: 16-bit vectors halve their memory but cost speed and some recall; set it to save memory");
  if (params.half_vectors && params.quantization != Quantization::SQ8) {
    throw std::invalid_argument("half_vectors needs 8-bit quantization");
  }
  // 4-bit codes: the graph is built on 8-bit ones either way, then walked on 4-bit codes if they are
  // faster at the recall target (measured when built), so a dataset where 16 levels lose too much (Glass's
  // 4-bit walk never reached recall 0.90 on LAION, in VIBE) keeps 8 bits.
  if (fixed.code_bits) {
    if (*fixed.code_bits != 8 && *fixed.code_bits != 4) throw std::invalid_argument("code_bits must be 8 or 4");
    if (*fixed.code_bits == 4 && params.quantization != Quantization::SQ8) {
      throw std::invalid_argument("4-bit codes need 8-bit quantization (their ranges)");
    }
    plan.code_bits = *fixed.code_bits;
    note(profile, "code_bits", yours);
  } else if (params.quantization != Quantization::SQ8) {
    note(profile, "code_bits", "off: only for 8-bit quantization");
  } else if ((nav != 0 ? nav : dim) < kCodeBitsMinCodes) {
    note(profile, "code_bits", "8: below " + std::to_string(kCodeBitsMinCodes) +
                                   " codes a node's record takes as many cache lines at 4 bits");
  } else if (!options.measure_code_bits) {
    if (options.preset == BuildPreset::Fast && dim >= 256 && options.recall <= 0.96f && !fixed.ef) {
      plan.code_bits = 4;
      note(profile, "code_bits", "4: fast preset at moderate recall (halves code traffic; set code_bits=8 for 8-bit)");
    } else if (nav == 0 && dim >= 256 && options.recall <= 0.96f && !fixed.ef) {
      // Walking every dimension, one graph serves both widths, so both are calibrated and timed on it (seconds,
      // no trial builds) and 4 bits are kept only where faster: 1.06-1.42x on ImageNet-CLIP, Yahoo and GooAQ
      // (round 17), but a 4-bit walk may not reach the target at all (Glass's never reached 0.90 on LAION).
      plan.measure_code_bits = true;
      note(profile, "code_bits", "8 or 4, whichever searches faster at the recall target on this graph (timed when built)");
    } else {
      note(profile, "code_bits", "8: set code_bits=4 to walk on 4-bit codes, or measure_code_bits to time both");
    }
  } else if (fixed.ef) {
    note(profile, "code_bits", "8: choosing 4 bits needs the beam width calibrated");
  } else {
    plan.measure_code_bits = true;
    note(profile, "code_bits", "8 or 4, whichever searches faster at the recall target (timed when built)");
  }
  // Rotating the directions (train() folds it into them) equalizes their variances, which cuts the 4-bit codes'
  // error. Round 17 (Gold 6226, the 4 datasets that walk on directions, recall 0.95): 4-bit walks 1.03-1.17x as
  // fast, and GIST reached the target only rotated; 8-bit walks gained nothing (GIST 0.93x). So it is on when the
  // walk is fixed to 4 bits. The measured choice is made after the build, and rotating for it is unmeasured.
  if (fixed.nav_rotate) {
    params.nav_rotate = nav != 0 && *fixed.nav_rotate;
    note(profile, "nav_rotate", nav != 0 ? yours : "off: only with principal directions");
  } else if (nav != 0) {
    params.nav_rotate = plan.code_bits == 4;
    note(profile, "nav_rotate", params.nav_rotate
                                    ? "on: 4-bit walks were up to 1.17x faster on rotated directions, and reached recall 0.95 on GIST only rotated"
                                : plan.measure_code_bits
                                    ? "off: the code width is chosen after the build; set it when 4-bit walks are expected"
                                    : "off: 8-bit walks were no faster on rotated directions");
  }
  params.fast_build = fixed.fast_build.value_or(params.quantization == Quantization::SQ8);
  note(profile, "fast_build", fixed.fast_build ? yours
                              : params.fast_build ? "built on the codes: faster, and as good a graph in our measurements"
                                                  : "off: only for 8-bit codes");
  profile.built_on_codes = params.fast_build;
  const std::size_t default_backlinks = (options.preset == BuildPreset::Streaming) ? 2 : 0;
  params.extra_backlinks = fixed.extra_backlinks.value_or(default_backlinks);
  note(profile, "extra_backlinks",
       fixed.extra_backlinks ? yours
       : default_backlinks > 0 ? "2: streaming preset (arrival-bias guardrail for incrementally grown graphs)"
                               : "off: the standard insertion");
  const bool default_refine = (options.preset != BuildPreset::Fast);
  profile.refined = fixed.refine.value_or(default_refine);
  note(profile, "refine",
       fixed.refine ? yours
       : !default_refine ? "off: fast preset skips the second pass for faster builds"
                         : "a second pass gave higher recall at equal speed on every dataset measured");
  // 4-bit walks on directions build lighter: no fill, and the refine pass on half the beam (build_auto). On
  // arXiv-1M, AG News and COCO (private system, recall 0.90-0.98, k = 10 and 100) they searched as fast and built
  // 21-27% faster; GIST's 4-bit walk was up to 11% slower at k = 10 (8 bits are faster there anyway).
  const bool light = (nav != 0 && plan.code_bits == 4) || options.preset == BuildPreset::Fast;
  profile.filled = fixed.fill_after.value_or(nav != 0 && !light);
  note(profile, "fill_after", fixed.fill_after ? yours
                              : light    ? "off: 4-bit walks on directions searched as fast without it, and built faster"
                              : nav != 0 ? "free link slots filled after the build (measured with principal directions)"
                                         : "off: not measured to help without principal directions");
  profile.rerank = fixed.rerank.value_or(nav != 0 ? kNavRerank : 0);
  note(profile, "rerank", fixed.rerank ? yours
                          : nav != 0 ? "up to " + std::to_string(kNavRerank) + " or ef, whichever is larger: the walk on directions is approximate"
                                     : "twice k: enough when the walk uses every dimension");
  profile.rerank_z = fixed.rerank_z.value_or(nav != 0 ? kNavRerankZ : 0.0f);
  note(profile, "rerank_z", fixed.rerank_z ? yours
                            : nav != 0 ? "stops the re-rank once the rest are 3 standard deviations past the k-th best"
                                       : "off: the re-rank is short");
  profile.k = options.k;
  plan.calibrate = !fixed.ef.has_value();
  profile.ef = fixed.ef.value_or(0);
  profile.recall_target = plan.calibrate ? options.recall : 0.0f;
  note(profile, "ef", fixed.ef ? yours
                      : "calibrated for recall " + std::to_string(options.recall).substr(0, 4) + " at k = " +
                            std::to_string(options.k) +
                            (options.queries != nullptr ? " on your queries" : " on rows held out of the graph"));
  plan.tune = !fixed.prefetch.has_value();
  if (fixed.prefetch) {
    profile.prefetch_depth = fixed.prefetch->first;
    profile.prefetch_lines = std::max<std::size_t>(1, fixed.prefetch->second);
  }
  note(profile, "prefetch", fixed.prefetch ? yours : "timed on this machine");
  return plan;
}

std::unique_ptr<HnswIndex> build_auto(const float* data, const std::uint64_t* labels, std::size_t n, std::size_t dim,
                                      const AutoOptions& options) {
  const bool own_queries_given = options.queries != nullptr && options.query_count > 0;
  // Trials calibrate each arm to the recall target, so they only run when ef is not fixed by the caller.
  const bool trial_allowed = !options.fixed.nav_dim && !options.fixed.ef && dim >= kNavMinDim && n >= kTrialMinRows &&
                             options.fixed.quantization.value_or(Quantization::SQ8) == Quantization::SQ8;
  // Compute both variance-rule direction counts from a single PCA covariance pass whenever a trial needs them.
  const bool mcb_trial = trial_allowed && options.measure_code_bits && !options.fixed.code_bits && !options.measure_nav;
  const bool four_fixed = options.fixed.code_bits == 4 && !options.measure_nav;
  const bool need_counts = trial_allowed && (mcb_trial || four_fixed || options.measure_nav || (options.check_walk && own_queries_given));
  std::size_t nav8 = 0, nav4 = 0;
  if (need_counts) {
    const auto row = [&](std::size_t i, float* out) {
      std::copy_n(data + i * dim, dim, out);
      if (options.metric == Metric::Cosine) normalize(out, dim);
    };
    const std::size_t max_k = (mcb_trial || four_fixed) ? (dim / kNav4MinSaving) : (dim / kNavMinSaving);
    const auto held = pca::variance_held(row, n, dim, max_k, options.seed, options.threads);
    const auto nav_from_held = [&](bool four_bit) -> std::size_t {
      const double share = four_bit ? kNav4Variance : kNavVariance;
      const std::size_t saving = four_bit ? kNav4MinSaving : kNavMinSaving;
      const std::size_t most = std::min(held.size(), dim / saving);
      const auto enough = std::find_if(held.begin(), held.begin() + static_cast<std::ptrdiff_t>(most),
                                       [&](double h) { return h >= share; });
      if (enough == held.begin() + static_cast<std::ptrdiff_t>(most)) return 0;
      const std::size_t needed = static_cast<std::size_t>(enough - held.begin()) + 1;
      std::size_t nav = std::min(dim, (needed + kNavRound - 1) / kNavRound * kNavRound);
      if (nav * saving > dim) nav = std::max<std::size_t>(kNavRound, dim / saving / kNavRound * kNavRound);
      return nav;
    };
    nav8 = nav_from_held(false);
    nav4 = (mcb_trial || four_fixed) ? nav_from_held(true) : nav8;
  }
  // measure_code_bits on directions: 4-bit walks want rotated directions (and often more of them than
  // 8-bit unrotated walks), so one graph can't serve both widths when walking on directions. A trial on
  // a sample times 8-bit unrotated vs 4-bit rotated on eligible counts, plus full-dim arms when check_walk
  // detects query shift so OOD workloads can still drop the direction walk.
  if (mcb_trial && (nav4 != nav8 || (nav8 != 0 && !options.fixed.nav_rotate))) {
    const bool check_ood = options.check_walk && own_queries_given && (nav8 != 0 || nav4 != 0);
    const double shift = check_ood ? query_shift(data, n, dim, options.metric, options.queries, options.query_count,
                                                 options.seed, options.threads)
                                   : 0.0;
    const bool ood_shift = check_ood && shift > kShiftRatio;
    std::vector<TrialArm> arms;
    auto push_arm = [&](std::size_t nav, std::size_t bits) {
      for (const auto& a : arms) {
        if (a.nav == nav && a.bits == bits) return;
      }
      arms.push_back({nav, bits});
    };
    push_arm(nav8, 8);
    if (ood_shift) push_arm(0, 8);
    push_arm(nav8, 4);
    push_arm(nav4, 4);
    if (ood_shift && dim >= kCodeBitsMinCodes) push_arm(0, 4);
    const bool has_four = std::any_of(arms.begin(), arms.end(), [](const TrialArm& a) { return a.bits == 4; });
    if (has_four) {
      const TrialResult r = run_trial(data, n, dim, options, arms, kTrialRows, [](const TrialArm& arm) {
        return std::to_string(arm.bits) + " bits on " + std::to_string(arm.nav) + " directions";
      });
      std::size_t best8 = arms.size(), best4 = arms.size();
      for (std::size_t i = 0; i < arms.size(); ++i) {
        if (r.seconds[i] <= 0.0) continue;
        if (arms[i].bits == 8 && (best8 == arms.size() || r.seconds[i] < r.seconds[best8])) best8 = i;
        if (arms[i].bits == 4 && (best4 == arms.size() || r.seconds[i] < r.seconds[best4])) best4 = i;
      }
      const bool none_reached = (best8 == arms.size() && best4 == arms.size());
      const bool keep = best4 < arms.size() &&
                        (best8 == arms.size() || r.seconds[best4] < r.seconds[best8] * (1.0 - kCodeBitsMinGain));
      const TrialArm chosen_arm = none_reached ? TrialArm{ood_shift ? 0 : nav8, 8}
                                  : keep       ? arms[best4]
                                               : arms[best8];
      AutoOptions o = options;
      o.measure_code_bits = false;
      o.check_walk = false;
      o.fixed.code_bits = chosen_arm.bits;
      o.fixed.nav_dim = chosen_arm.nav;
      auto index = build_auto(data, labels, n, dim, o);
      IndexProfile profile = index->profile();
      for (auto& [setting, text] : profile.notes) {
        if (setting == "code_bits") {
          text = none_reached
                     ? "8: no arm reached the recall target on " + trial_place(r) + " (" + r.tried + ")"
                     : std::string(keep ? "4" : "8") + ": faster at the recall target on " + trial_place(r) + " (" +
                           r.tried + "; 4 bits kept only if 3% faster)";
        } else if (setting == "nav_dim") {
          const std::size_t chosen = *o.fixed.nav_dim;
          text = chosen == 0 ? std::string("off: walking every dimension won, from the code_bits trial")
                             : std::to_string(chosen) + " directions (the " + (chosen == nav8 ? "8" : "4") +
                                   "-bit rule's count), from the code_bits trial";
        }
      }
      index->set_profile(std::move(profile));
      return index;
    }
  }
  // 4-bit walks chosen by the caller: the 4-bit rule's count is timed against the 8-bit rule's on a sample when
  // they differ.
  const bool count_trial = trial_allowed && four_fixed && nav8 != nav4;
  const std::size_t rule = count_trial ? nav4 : (four_fixed ? nav4 : nav8);
  // check_walk pays for its trial only when the queries look unlike the data (text against images).
  const double shift = !options.measure_nav && options.check_walk && own_queries_given && rule != 0 && trial_allowed
                           ? query_shift(data, n, dim, options.metric, options.queries, options.query_count, options.seed,
                                         options.threads)
                           : 0.0;
  const bool walk_check = options.check_walk && own_queries_given && rule != 0 && shift > kShiftRatio;
  if (trial_allowed && (options.measure_nav || count_trial || walk_check)) {
    std::vector<std::size_t> counts = {rule};
    if (options.measure_nav || walk_check) counts.push_back(0);
    if (count_trial) counts.push_back(nav8);
    if (options.measure_nav) {
      for (const std::size_t c : kTrialCounts) {
        if (c <= dim / 2) counts.push_back(c);
      }
    }
    const NavTrial trial = nav_by_trial(data, n, dim, options, rule, counts,
                                        options.measure_nav || count_trial ? kTrialRows : kWalkTrialRows);
    AutoOptions o = options;
    o.measure_nav = false;
    o.check_walk = false;
    o.fixed.nav_dim = trial.nav;
    auto index = build_auto(data, labels, n, dim, o);
    IndexProfile profile = index->profile();
    for (auto& [setting, text] : profile.notes) {
      if (setting == "nav_dim") text = (count_trial ? "4-bit walks on the 4-bit and 8-bit rules' counts: " : "") + trial.why;
    }
    index->set_profile(std::move(profile));
    return index;
  }
  AutoPlan plan = plan_auto(data, n, dim, options);
  IndexProfile& profile = plan.profile;
  const std::size_t threads = options.threads;
  const auto label = [&](std::size_t i) { return labels != nullptr ? labels[i] : static_cast<std::uint64_t>(i); };

  // Rows to calibrate on go in last, so the graph has never seen them when they are searched.
  std::vector<std::size_t> held;
  const bool own_queries = options.queries != nullptr && options.query_count > 0;
  if (plan.calibrate && !own_queries && n >= 4 * options.k) {
    held = sample_rows(n, std::min(kCalibrationQueries, n / 4), options.seed + 1);
  }
  std::vector<char> is_held(n, 0);
  for (const std::size_t r : held) is_held[r] = 1;

  auto index = std::make_unique<HnswIndex>(plan.params);
  index->train(data, n, threads);
  parallel_for(0, n, threads, [&](std::size_t i) {
    if (!is_held[i]) index->add(label(i), data + i * dim);
  });
  if (profile.refined) {
    // Without principal directions the second pass is most of the build, and half the beam gives the
    // same graph: GloVe-100 at 200k, recall within 0.001 at every ef, 7.7 s against 10.5 s. With them
    // it saved 5% and cost 0.002-0.004 recall (GIST1M), so 8-bit walks keep the full beam; 4-bit walks on
    // them take half (see plan_auto's fill_after).
    const bool half = plan.params.nav_dim == 0 || plan.code_bits == 4;
    const std::size_t ef = options.fixed.refine_ef.value_or(
        half ? std::max<std::size_t>(plan.params.ef_construction / 2, 2 * plan.params.M) : plan.params.ef_construction);
    index->refine_links(threads, ef);
  }
  if (profile.filled) index->fill_free_links(threads);
  const auto four_bit_rerank = [&](IndexProfile& p) {
    if (options.fixed.rerank_z || p.rerank_z != 0.0f) return;
    p.rerank_z = kNavRerankZ;  // the 4-bit walk ranks less exactly: re-rank up to max(rerank, ef), stopping early
    for (auto& [setting, text] : p.notes) {
      if (setting == "rerank_z") text = "stops the re-rank once the rest are 3 standard deviations past the k-th best (4-bit walk)";
    }
  };
  if (plan.code_bits == 4) {
    index->set_code_bits(4, threads);
    four_bit_rerank(profile);
  }

  bool prefetch_tuned = false;
  if (plan.calibrate) {
    const std::vector<float> rows = gather(data, dim, held);
    const float* queries = own_queries ? options.queries : rows.data();
    const std::size_t count = own_queries ? options.query_count : held.size();
    Truth truth;
    if (count > 0) {
      truth = exact_truth(*index, queries, count, profile.k, threads);
      const auto [ef, reached] = calibrate(*index, queries, count, profile, options.recall, threads, &truth);
      profile.ef = ef;
      profile.recall_measured = reached;
    } else {
      profile.ef = std::max<std::size_t>(64, options.k);  // too few rows to hold any out
    }
    if (count > 0 && plan.measure_code_bits) {
      // The same graph walked on 4-bit codes, calibrated to the same target and timed against the
      // 8-bit walk on one thread, each with its own prefetch setting.
      const auto prefetch_for = [&](IndexProfile& p) {
        if (!plan.tune) {
          index->set_prefetch(p.prefetch_depth, p.prefetch_lines);
          return;
        }
        const std::size_t tune = std::min(count, std::max(kMinTuneQueries, kTuneQueries * kTuneEf / std::max(kTuneEf, p.ef)));
        const auto [depth, lines] = index->tune_prefetch(queries, tune, p.k, p.ef, p.rerank, p.rerank_z);
        p.prefetch_depth = depth;
        p.prefetch_lines = lines;
      };
      prefetch_for(profile);
      const double seconds8 = time_search(*index, queries, count, profile.k,
                                          {.ef = profile.ef, .rerank = profile.rerank, .rerank_z = profile.rerank_z});
      IndexProfile four = profile;
      four_bit_rerank(four);
      index->set_code_bits(4, threads);
      const auto [ef4, reached4] = calibrate(*index, queries, count, four, options.recall, threads, &truth);
      const bool reaches = reached4 >= options.recall;
      four.ef = ef4;
      if (reaches) prefetch_for(four);
      const double seconds4 =
          reaches ? time_search(*index, queries, count, four.k, {.ef = ef4, .rerank = four.rerank, .rerank_z = four.rerank_z}) : 0.0;
      const bool keep = reaches && seconds4 < seconds8 * (1.0 - kCodeBitsMinGain);
      const auto micros = [](double s) { return std::to_string(static_cast<int>(s * 1e6 + 0.5)) + " us"; };
      const std::string why = !reaches ? "8: 4-bit codes reached only " + std::to_string(reached4).substr(0, 5) + " recall"
                              : keep   ? "4: " + micros(seconds4) + " a query at the recall target, against " + micros(seconds8) + " with 8 bits"
                                       : "8: " + micros(seconds8) + " a query at the recall target, against " + micros(seconds4) + " with 4 bits";
      if (keep) {
        four.ef = ef4;
        four.recall_measured = reached4;
        profile = std::move(four);
      } else {
        index->set_code_bits(8, threads);
        index->set_prefetch(profile.prefetch_depth, profile.prefetch_lines);
      }
      prefetch_tuned = plan.tune;
      for (auto& [setting, text] : profile.notes) {
        if (setting == "code_bits") text = why;
      }
    }
  }
  parallel_for(0, held.size(), threads, [&](std::size_t i) { index->add(label(held[i]), data + held[i] * dim); });

  if (plan.tune && !prefetch_tuned) {
    const std::size_t queries = std::max(kMinTuneQueries, kTuneQueries * kTuneEf / std::max(kTuneEf, profile.ef));
    const std::vector<float> rows =
        own_queries ? std::vector<float>{} : gather(data, dim, sample_rows(n, queries, options.seed + 2));
    const float* tune_queries = own_queries ? options.queries : rows.data();
    const std::size_t tune_count = own_queries ? std::min(options.query_count, queries) : rows.size() / dim;
    const auto [depth, lines] =
        index->tune_prefetch(tune_queries, tune_count, profile.k, profile.ef, profile.rerank, profile.rerank_z);
    profile.prefetch_depth = depth;
    profile.prefetch_lines = lines;
  } else if (!prefetch_tuned) {
    index->set_prefetch(profile.prefetch_depth, profile.prefetch_lines);
  }
  profile.machine = machine_name();
  profile.calibrated_size = plan.calibrate ? n : 0;
  index->set_profile(std::move(profile));
  if (plan.params.nav_dim != 0) {
    IndexProfile p = index->profile();
    p.nav_variance = static_cast<float>(nav_variance(*index, threads));
    index->set_profile(std::move(p));
  }
  return index;
}

std::pair<std::size_t, float> recalibrate(HnswIndex& index, const float* queries, std::size_t count, float recall,
                                          std::size_t threads) {
  if (queries == nullptr || count == 0) throw std::invalid_argument("recalibrate needs queries");
  IndexProfile profile = index.profile();
  const float target = recall > 0.0f ? recall : profile.recall_target > 0.0f ? profile.recall_target : 0.95f;
  if (!(target > 0.0f && target <= 1.0f)) throw std::invalid_argument("recall must be in (0, 1]");
  const auto [ef, reached] = calibrate(index, queries, count, profile, target, threads);
  profile.ef = ef;
  profile.recall_target = target;
  profile.recall_measured = reached;
  index.keep_growth_base(profile.calibrated_size);  // the growth refinement's tail starts where it did
  profile.calibrated_size = index.live_count();
  std::erase_if(profile.notes, [](const auto& note) { return note.first == "ef"; });
  note(profile, "ef", "recalibrated for recall " + std::to_string(target).substr(0, 4) + " on your queries");
  index.set_profile(std::move(profile));
  return {ef, reached};
}

namespace {
// Growth recalibration: at twice the calibrated size (log2 of the growth recalibrations over a lifetime), on up
// to kCalibrationQueries of the incoming rows, and only for batches with enough rows to hold some back.
constexpr double kAutoRecalibrateGrowth = 1.0;
constexpr std::size_t kGrowthHoldoutMin = 50;
}  // namespace

bool recalibration_due(const HnswIndex& index, std::size_t incoming) {
  const IndexProfile& p = index.profile();
  if (p.recall_target <= 0.0f || p.calibrated_size == 0 || p.k == 0) return false;  // ef fixed or never calibrated
  const double after = static_cast<double>(index.live_count() + incoming);
  return after >= static_cast<double>(p.calibrated_size) * (1.0 + kAutoRecalibrateGrowth);
}

std::size_t growth_holdout(std::size_t incoming) {
  const std::size_t held = std::min(kCalibrationQueries, incoming / 4);
  return held >= kGrowthHoldoutMin ? held : 0;
}

std::pair<std::size_t, float> recalibrate_for_growth(HnswIndex& index, const float* rows, std::size_t count,
                                                     std::size_t threads) {
  if (rows == nullptr || count == 0) throw std::invalid_argument("recalibrate_for_growth needs rows");
  IndexProfile profile = index.profile();
  const std::uint64_t before = profile.calibrated_size;
  const float target = profile.recall_target > 0.0f ? profile.recall_target : 0.95f;
  const auto [ef, reached] = calibrate(index, rows, count, profile, target, threads);
  profile.ef = ef;
  profile.recall_measured = reached;
  index.keep_growth_base(before);  // the growth refinement's tail starts where it did
  profile.calibrated_size = index.live_count();
  std::erase_if(profile.notes, [](const auto& note) { return note.first == "ef"; });
  note(profile, "ef", "recalibrated for recall " + std::to_string(target).substr(0, 4) + " when the index grew from " +
                          std::to_string(before) + " to " + std::to_string(profile.calibrated_size) +
                          " vectors, on new rows before they were added");
  index.set_profile(std::move(profile));
  return {ef, reached};
}

double nav_variance(const HnswIndex& index, std::size_t threads) {
  const std::vector<float>& basis = index.nav_basis();
  const std::size_t dim = index.params().dim;
  const std::size_t directions = index.params().nav_dim;
  if (basis.empty() || directions == 0) return 0.0;
  auto labels = index.live_labels();
  if (labels.size() < 2) return 0.0;
  std::shuffle(labels.begin(), labels.end(), std::mt19937_64(7));
  labels.resize(std::min(labels.size(), kHealthSample));
  std::vector<float> rows(labels.size() * dim);
  parallel_for(0, labels.size(), threads, [&](std::size_t i) { index.get_vector(labels[i], rows.data() + i * dim); });
  std::vector<double> mean(dim, 0.0);
  for (std::size_t i = 0; i < labels.size(); ++i) {
    for (std::size_t d = 0; d < dim; ++d) mean[d] += rows[i * dim + d];
  }
  for (double& m : mean) m /= static_cast<double>(labels.size());
  // Per row: its squared distance from the mean, and the part of it along the directions (orthonormal).
  std::vector<double> total(labels.size()), held(labels.size());
  parallel_for(0, labels.size(), threads, [&](std::size_t i) {
    const float* v = rows.data() + i * dim;
    double t = 0.0, h = 0.0;
    for (std::size_t d = 0; d < dim; ++d) t += (v[d] - mean[d]) * (v[d] - mean[d]);
    for (std::size_t r = 0; r < directions; ++r) {
      const float* q = basis.data() + r * dim;
      double dot = 0.0;
      for (std::size_t d = 0; d < dim; ++d) dot += q[d] * (v[d] - mean[d]);
      h += dot * dot;
    }
    total[i] = t;
    held[i] = h;
  });
  double t = 0.0, h = 0.0;
  for (std::size_t i = 0; i < labels.size(); ++i) {
    t += total[i];
    h += held[i];
  }
  return t > 0.0 ? std::min(1.0, h / t) : 0.0;
}

QueryCheck check_queries(const HnswIndex& index, const float* queries, std::size_t count, std::size_t threads) {
  if (queries == nullptr || count == 0) throw std::invalid_argument("check_queries needs queries");
  auto labels = index.live_labels();
  if (labels.size() < 3) throw std::invalid_argument("check_queries needs an index of at least 3 vectors");
  const std::size_t dim = index.params().dim;
  const std::size_t q = std::min(count, kQueryCheckSample);
  std::shuffle(labels.begin(), labels.end(), std::mt19937_64(11));
  labels.resize(std::min(labels.size(), kQueryCheckSample));
  std::vector<float> rows(labels.size() * dim);
  for (std::size_t i = 0; i < labels.size(); ++i) index.get_vector(labels[i], rows.data() + i * dim);
  std::vector<double> query_distance(q), row_distance(labels.size());
  parallel_for(0, q, threads, [&](std::size_t i) {
    query_distance[i] = index.exact_search(queries + i * dim, 1).front().distance;
  });
  // A row's nearest neighbour other than itself: the second result (the first is the row, at distance 0).
  parallel_for(0, labels.size(), threads, [&](std::size_t i) {
    const auto found = index.exact_search(rows.data() + i * dim, 2);
    row_distance[i] = found.size() > 1 ? found[1].distance : found.front().distance;
  });
  const auto median = [](std::vector<double>& v) {
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
  };
  QueryCheck out;
  out.query_distance = median(query_distance);
  out.row_distance = median(row_distance);
  out.ratio = out.row_distance > 0.0 ? out.query_distance / out.row_distance : (out.query_distance > 0.0 ? 1e9 : 1.0);
  out.shifted = out.ratio > kShiftRatio;
  const IndexProfile& profile = index.profile();
  const bool calibrated_on_queries = std::any_of(profile.notes.begin(), profile.notes.end(), [](const auto& note) {
    return note.first == "ef" && note.second.find("your queries") != std::string::npos;
  });
  if (out.shifted && !calibrated_on_queries) {
    char ratio[16];
    std::snprintf(ratio, sizeof(ratio), "%.1f", out.ratio);
    out.advice.push_back(std::string("recalibrate(queries): these queries sit ") + ratio +
                         "x farther from their nearest neighbours than rows of the data do, so recall calibrated on "
                         "the data overestimates theirs");
  }
  return out;
}

bool calibrated_on_rows(const HnswIndex& index) {
  const IndexProfile& profile = index.profile();
  return profile.recall_target > 0.0f &&
         std::none_of(profile.notes.begin(), profile.notes.end(), [](const auto& note) {
           return note.first == "ef" && note.second.find("your queries") != std::string::npos;
         });
}

std::string shift_warning(const HnswIndex& index, std::vector<double> query_distances) {
  if (query_distances.empty() || !calibrated_on_rows(index)) return {};
  auto labels = index.live_labels();
  if (labels.size() < 3) return {};
  std::shuffle(labels.begin(), labels.end(), std::mt19937_64(11));
  labels.resize(std::min(labels.size(), query_distances.size()));
  std::vector<float> row(index.params().dim);
  std::vector<double> row_distances;
  const SearchOptions options{.ef = std::max<std::size_t>(index.profile().ef, 64), .rerank = 20};
  for (const std::uint64_t label : labels) {
    if (!index.get_vector(label, row.data())) continue;
    std::uint64_t found[2];
    float distance[2];
    // The nearest is the row itself, so its nearest neighbour is the second.
    if (index.search_into(row.data(), 2, found, distance, options) == 2) row_distances.push_back(distance[1]);
  }
  if (row_distances.empty()) return {};
  const auto median = [](std::vector<double>& v) {
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
  };
  const double query = median(query_distances), rows = median(row_distances);
  if (rows <= 0.0 || query <= kShiftRatio * rows) return {};
  char ratio[32];
  std::snprintf(ratio, sizeof(ratio), "%.1f", query / rows);
  return std::string("these queries sit ") + ratio +
         "x farther from their nearest neighbours than rows of the data do (text queries against image vectors, "
         "say). This index was calibrated on its own rows, so recall for them is probably below the target. Pass a "
         "few hundred sample queries: build(data, queries=sample), or recalibrate(sample) on this index";
}

IndexHealth check_health(const HnswIndex& index, std::size_t threads) {
  IndexHealth out;
  const IndexProfile& profile = index.profile();
  out.live = index.live_count();
  out.deleted = index.deleted_count();
  const auto percent_of = [](double share) { return std::to_string(static_cast<long long>(std::lround(share * 100.0))) + "%"; };
  const double slots = static_cast<double>(out.live + out.deleted);
  if (slots > 0 && out.deleted / slots > kCompactShare) {
    out.advice.push_back("compact(): " + percent_of(out.deleted / slots) +
                         " of the index is deleted vectors, which still cost search time");
  }
  if (profile.calibrated_size > 0) {
    out.growth = static_cast<double>(out.live) / static_cast<double>(profile.calibrated_size) - 1.0;
    if (std::abs(out.growth) > kRecalibrateGrowth) {
      out.advice.push_back(std::string("recalibrate(queries): the index has ") + (out.growth > 0 ? "grown " : "shrunk ") +
                           percent_of(std::abs(out.growth)) + " since its beam width was calibrated");
    }
  } else if (profile.recall_target == 0.0f) {
    out.advice.push_back("recalibrate(queries): the beam width was never calibrated for a recall target");
  }
  out.code_error = index.code_error(kHealthSample, threads);
  if (out.code_error > kCodeErrorLimit) {
    out.advice.push_back("requantize(): vectors added since the build lie outside the ranges the 8-bit codes were "
                         "fitted on, and their codes miss " + percent_of(out.code_error) + " of the variance");
  }
  if (index.params().nav_dim != 0) {
    out.nav_variance_built = profile.nav_variance;
    out.nav_variance_now = nav_variance(index, threads);
    if (profile.nav_variance > 0.0f && out.nav_variance_now < out.nav_variance_built - kNavVarianceDrop) {
      out.advice.push_back("retrain_nav(): the principal directions now hold " + percent_of(out.nav_variance_now) +
                           " of the variance, down from " + percent_of(out.nav_variance_built) +
                           " when built; call retrain_nav() to adapt in place without a full rebuild");
    }
  }
  const InDegreeStats indeg = index.in_degree_stats();
  out.low_indeg_frac = indeg.low_frac;
  out.tail_indeg_ratio = indeg.tail_ratio;
  if (out.live >= 10'000 && indeg.head_mean > 0.0 && indeg.tail_ratio < 0.65 && indeg.low_frac >= 0.02) {
    out.advice.push_back("repair_tail(): recent arrivals average " + percent_of(indeg.tail_ratio) +
                         " of early nodes' layer-0 in-degree (" + percent_of(indeg.low_frac) +
                         " of nodes have <= 2 incoming links); call repair_tail() for zero-memory bounded repair");
  }
  return out;
}

}  // namespace epzero
