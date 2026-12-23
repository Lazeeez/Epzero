#pragma once

// Automatic configuration: an index set up for its data and for the machine it is built on, with
// every choice overridable. The rules come from measurements in docs/performance.md.
//
//   epzero::AutoOptions options;
//   options.metric = epzero::Metric::Cosine;
//   options.fixed.nav_dim = 0;                       // override any choice
//   auto index = epzero::build_auto(data, nullptr, n, dim, options);
//   index->profile();                                // what it chose, and why
//
// From the data: 8-bit codes, whether to walk on principal directions, the build passes, the
// re-rank, and the beam width (ef) that reaches the recall target, calibrated on rows held out of
// the graph (or on queries you pass). From the machine: the prefetch setting, timed here, and every
// core. All of it is saved with the index; see IndexProfile.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "epzero/hnsw.h"

namespace epzero {

// Settings build_auto() would otherwise choose. Any that is set is used as given.
struct AutoFixed {
  std::optional<Quantization> quantization;
  std::optional<std::size_t> nav_dim;
  std::optional<bool> nav_rotate;  // HnswParams::nav_rotate (otherwise on when code_bits is 4 and nav_dim is set)
  std::optional<bool> fast_build;
  std::optional<bool> refine;      // refine_links() after the build
  std::optional<std::size_t> refine_ef;  // that pass's beam (default: efConstruction for 8-bit walks on directions, half otherwise)
  std::optional<bool> fill_after;  // fill_free_links() after the build
  std::optional<std::size_t> rerank;
  std::optional<float> rerank_z;
  std::optional<std::size_t> ef;   // skips calibration
  std::optional<std::pair<std::size_t, std::size_t>> prefetch;  // (depth, lines); skips timing
  std::optional<bool> half_vectors;  // 16-bit full vectors: half their memory (never chosen automatically)
  std::optional<std::size_t> extra_backlinks;  // HnswParams::extra_backlinks (0 unless set)
  // 8 or 4 (otherwise 8, or the faster of the two with measure_code_bits). At 4, unless nav_dim is fixed, the
  // 4-bit and 8-bit rules' direction counts are timed on a sample when they differ, and the faster is built.
  std::optional<std::size_t> code_bits;
};

enum class BuildPreset : std::uint8_t {
  Balanced = 0,    // default: refine + fill_after (when directions used) + calibrated recall
  Fast = 1,        // 2-3x faster build: skips refine/fill_after, favors 4-bit walks at moderate recall
  Streaming = 2,   // arrival-bias guardrail: enables extra_backlinks=2 for incrementally grown graphs
  HighRecall = 3,  // adaptive M (24-32) + deeper construction beam for isotropic / recall >= 0.97 targets
};

struct AutoOptions {
  Metric metric = Metric::L2;
  std::size_t M = 16;
  std::size_t ef_construction = 200;
  std::size_t k = 10;            // the k the beam width is calibrated for
  float recall = 0.95f;          // the recall target
  std::size_t threads = 0;       // 0: every core
  std::size_t capacity = 0;      // vectors the index can hold (0: the rows given)
  std::uint64_t seed = 42;
  BuildPreset preset = BuildPreset::Balanced;
  // Optional typical queries (query_count rows of dim floats) to calibrate on. Rows of the data are
  // accurate when queries look like the data, and optimistic when they don't.
  const float* queries = nullptr;
  std::size_t query_count = 0;
  AutoFixed fixed;
  // Choose the number of principal directions to walk on by measurement instead of the variance rule
  // (unless nav_dim is fixed): a trial index on a sample of the data for each candidate count (none,
  // 128-512, and the rule's), calibrated to the recall target and timed on one thread, on `queries` when
  // given and on rows held out of the sample otherwise; the fastest that reaches the target is built.
  // Opt-in until measured on every dataset (docs/performance.md).
  bool measure_nav = false;
  // With your own `queries`, whether to walk on principal directions at all: the variance rule's walk and
  // none, each built on a sample and timed on them, so that queries unlike the data (text against images)
  // don't walk on the data's directions when that is slower. Cheaper than measure_nav: two small trials.
  bool check_walk = false;
  // Unless code_bits is fixed: time the walk on 8-bit and on 4-bit codes of the same graph and keep 4 bits
  // only if at least 3% faster at the recall target. Where the variance rules give the two widths different
  // numbers of principal directions, 8 bits on the 8-bit rule's count and 4 bits on both counts are each built
  // on a sample and timed the same way (as measure_nav's trial is), and the full index is built with the
  // fastest (4 bits again only if 3% faster). Opt-in: on the Gold 6226 the choice was within 3% of the
  // better one on 9 of 12 datasets, and 24% slower on GooAQ (round 14, docs/performance.md).
  bool measure_code_bits = false;
};

struct AutoPlan {
  HnswParams params;
  IndexProfile profile;  // ef is 0 while it still has to be calibrated
  bool calibrate = true;  // build_auto will calibrate ef
  bool tune = true;       // build_auto will time prefetch settings
  // The graph is always built on 8-bit codes (params.code_bits stays 8); build_auto then walks it on
  // `code_bits`, or, with measure_code_bits, on whichever of 8 and 4 bits is faster at the recall target.
  std::size_t code_bits = 8;
  bool measure_code_bits = false;
};

// What build_auto() would do with `data` (n rows of dim floats), without building.
AutoPlan plan_auto(const float* data, std::size_t n, std::size_t dim, const AutoOptions& options = {});

// Builds an index of `data` with labels[i] for row i (labels null: 0..n-1), configured automatically.
std::unique_ptr<HnswIndex> build_auto(const float* data, const std::uint64_t* labels, std::size_t n, std::size_t dim,
                                      const AutoOptions& options = {});

// Re-measures the beam width that reaches `recall` (0: the profile's target, else 0.95) on `queries`
// (count rows of dim floats) and stores it in the index's profile, which search() then uses. Pass real
// queries: rows already in the graph are linked to their own neighbours, so they make the search look
// easier than it is. Not thread-safe against concurrent searches. Returns (ef, recall reached).
std::pair<std::size_t, float> recalibrate(HnswIndex& index, const float* queries, std::size_t count, float recall = 0.0f,
                                          std::size_t threads = 0);

// Growth recalibration. A beam calibrated at one size misses more as the graph grows (CC-News, recall 0.95
// at k = 10: built at 2,000 rows with ef 18 and grown to 261,000 by insertion, 0.85 on real queries). When
// adding `incoming` vectors would take the index past twice its size at its last automatic calibration (never
// when the caller fixed ef), recalibration_due() is true; the caller then holds back growth_holdout() of the
// new rows, adds the rest, recalibrates on the held rows with recalibrate_for_growth() (they are not in the
// graph yet, as build_auto's calibration rows are not), and adds them.
bool recalibration_due(const HnswIndex& index, std::size_t incoming);
std::size_t growth_holdout(std::size_t incoming);  // 0: too few new rows to calibrate on
std::pair<std::size_t, float> recalibrate_for_growth(HnswIndex& index, const float* rows, std::size_t count,
                                                     std::size_t threads = 0);

// What an index needs, if anything, since it was built: a measurement plus advice in plain words.
struct IndexHealth {
  std::size_t live = 0;
  std::size_t deleted = 0;          // tombstones still in the graph
  double growth = 0.0;              // change in live vectors since calibration, as a share (0.3: 30% more)
  double nav_variance_built = 0.0;  // share of the variance the principal directions held when built
  double nav_variance_now = 0.0;    // and on the vectors in the index now (0 without principal directions)
  double code_error = 0.0;          // share of the variance the 8-bit codes miss (HnswIndex::code_error)
  double low_indeg_frac = 0.0;      // share of live nodes with layer-0 in-degree <= 2 (zero-query starvation signal)
  double tail_indeg_ratio = 1.0;    // mean in-degree of newest 20% live nodes / earliest 50% live nodes
  std::vector<std::string> advice;  // empty when nothing needs doing
};
IndexHealth check_health(const HnswIndex& index, std::size_t threads = 0);

// Whether `queries` (count rows) look like the data the index was calibrated on. A query from the data's
// distribution sits about as far from its nearest neighbour as rows of the data do from theirs; text
// queries against image vectors, say, sit far farther (VIBE's text-to-image sets: 2.3x, against 0.99-1.09x
// for queries like the data). Then recall calibrated on rows of the data overestimates theirs (0.74-0.80
// against a 0.95 target on those sets), and `advice` says to recalibrate on them.
struct QueryCheck {
  double query_distance = 0.0;  // median distance from a query to its nearest neighbour (sample)
  double row_distance = 0.0;    // the same for rows of the data
  double ratio = 0.0;           // query_distance / row_distance
  bool shifted = false;         // ratio above 1.5
  std::vector<std::string> advice;
};
QueryCheck check_queries(const HnswIndex& index, const float* queries, std::size_t count, std::size_t threads = 0);

// The distance part of that check for live traffic, from the nearest-neighbour distances searches already
// returned: a warning when the queries look shifted and the beam width was calibrated on rows of the data,
// else empty. Costs one search for each of a few dozen rows, not check_queries' exact scans.
bool calibrated_on_rows(const HnswIndex& index);
std::string shift_warning(const HnswIndex& index, std::vector<double> query_distances);

// Share of the variance of the index's vectors (a sample) that its principal directions hold.
double nav_variance(const HnswIndex& index, std::size_t threads = 0);

}  // namespace epzero
