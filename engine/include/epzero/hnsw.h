#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "epzero/distance.h"

namespace epzero {

namespace detail {
class VisitedPool;
}

enum class Quantization {
  None,  // full-precision float vectors in the graph
  SQ8,   // 8-bit scalar quantization: uint8 codes with per-dimension affine scales (call train() first)
  RaBitQ,  // 1-bit RaBitQ codes with an unbiased distance estimator (call train() first; keeps the
           // full vectors to build the graph and re-rank, see src/rabitq.h)
};

struct HnswParams {
  std::size_t dim = 0;
  Metric metric = Metric::L2;
  std::size_t max_elements = 0;
  std::size_t M = 16;                  // max links per node on layers >= 1 (layer 0 allows 2*M)
  std::size_t ef_construction = 200;   // beam width while building
  std::uint64_t seed = 42;             // makes level assignment reproducible
  Quantization quantization = Quantization::None;
  // SQ8: also keep full-precision vectors, used to build a better graph and to re-rank the final
  // candidates exactly. Without them the index stores ~4x less vector data. RaBitQ requires them.
  bool keep_vectors = true;
  // SQ8: walk the graph on 8-bit codes of this many principal directions, learned by train(), instead
  // of one code per dimension (0 = off). Each scored node then reads and computes nav_dim bytes, not
  // dim, and the final re-rank with full vectors recovers exact distances. For embeddings whose
  // variance sits in far fewer directions than they have dimensions. Needs keep_vectors, and
  // usually a larger SearchOptions::rerank than the default.
  std::size_t nav_dim = 0;
  // nav_dim: express the principal directions in a random orthonormal basis of the same subspace, so
  // every code has about the same variance. For queries like the data, lowers the codes' dot-product
  // error by about nav_dim * sum(var^2) / sum(var)^2, most at 4 bits; free at query time. Used by train(); the
  // directions it learns are what is saved.
  bool nav_rotate = false;
  // Building: when the diversity heuristic leaves a node's link list short, fill the free slots with
  // the closest candidates it pruned. The slots are allocated either way. Not saved with the index.
  bool fill_links = false;
  // Building, with SQ8: search for neighbours and prune them on the codes instead of the full
  // vectors. Not saved with the index: later inserts use full vectors.
  bool fast_build = false;
  // SQ8 with keep_vectors: keep the full vectors as 16-bit floats, which halves the largest part of the
  // index. They are read only to build the graph and to re-rank, where three significant digits are
  // enough (recall identical to four decimals on GIST1M and OpenAI embeddings). Saved with the index.
  bool half_vectors = false;
  // SQ8 with keep_vectors: bits per code, 8 or 4. Four halves the codes each scored node reads (two to a
  // byte, on the same per-dimension ranges at 16 levels instead of 256), so the walk ranks less exactly
  // and the re-rank with full vectors does more of the work. Saved with the index; set_code_bits()
  // changes it on a built index, keeping the graph.
  std::size_t code_bits = 8;
  // Building: old nodes keep receiving incoming links from every later arrival near them, so late
  // insertions have fewer and are found less often. With this set, each insertion also asks this many
  // of its closest construction candidates that it did not choose as neighbours to link to it at the
  // base layer (a full candidate gives up its farthest link), standing in for the later arrivals a
  // new node has not had yet. 0 keeps the standard behaviour. Not saved with the index.
  std::size_t extra_backlinks = 0;
};

struct SearchResult {
  std::uint64_t label;
  float distance;
};

// How a filtered search finds its results. Auto picks one per query from the filter's size.
enum class FilterStrategy : std::uint8_t {
  Auto,
  Exact,   // score only the allowed vectors, one by one: exact, and cheapest when few pass
  Inline,  // the normal graph walk, keeping only allowed nodes as results: best when most pass
  TwoHop,  // walk allowed nodes only; past a filtered-out neighbor, continue to its neighbors
           // (the idea behind ACORN), so the walk stays connected when many nodes are excluded
};
std::string_view to_string(FilterStrategy strategy) noexcept;

struct SearchStats {
  std::size_t distance_computations = 0;
  // Of those, how many read a full-precision vector (RaBitQ estimates the rest from its codes).
  std::size_t full_distance_computations = 0;
  std::size_t nodes_expanded = 0;
  FilterStrategy strategy = FilterStrategy::Auto;  // what a filtered search used
  bool shift_fallback = false;                     // true when zero-sample shift detection fell back to full-dim walk
};

// Which labels a search may return. Compiled against one index by HnswIndex::make_filter(), so
// any number of queries can reuse it. Always store sorted slots for exact scans.
// Larger filters also use a bitset. Nodes added after compilation are excluded.
class SearchFilter {
 public:
  std::size_t allowed() const noexcept { return ids_.size(); }
  // Allowed share of the live nodes when the filter was made (1.0 when nothing is filtered out).
  double selectivity() const noexcept {
    return universe_ == 0 ? 0.0 : static_cast<double>(ids_.size()) / static_cast<double>(universe_);
  }

 private:
  friend class HnswIndex;
  // Slot numbers belong to exactly one graph. The token outlives its index
  // if a caller caches a filter across a rebuild or reload.
  std::shared_ptr<const char> owner_;
  bool allows(std::uint32_t id) const noexcept {
    if (bits_.empty()) return std::binary_search(ids_.begin(), ids_.end(), id);
    return (id >> 6) < bits_.size() && ((bits_[id >> 6] >> (id & 63)) & 1u) != 0;
  }
  std::vector<std::uint64_t> bits_;
  std::vector<std::uint32_t> ids_;
  std::size_t universe_ = 0;
};

// One step of a search: while expanding `from` on `layer`, the neighbor `to` was scored.
// `accepted` means it entered the candidate beam. Labels are external ids.
struct TraceEvent {
  std::uint32_t layer;
  std::uint64_t from;
  std::uint64_t to;
  float distance;
  bool accepted;
};

// Full record of a query's path through the graph, used by the visualizer.
struct SearchTrace {
  std::uint64_t entry_label = 0;
  std::uint32_t entry_layer = 0;
  std::vector<TraceEvent> events;
};

struct SearchOptions {
  std::size_t ef = 64;              // beam width on layer 0; clamped to at least k
  // Per-query effort: stop once the best k haven't changed for this many node expansions in a
  // row (0 = off). An easy query settles quickly and stops early; a hard one keeps improving and
  // searches on, up to `ef`, which then only caps the beam. Unfiltered searches only.
  std::size_t patience = 0;
  // SQ8 with kept vectors: how many of the best approximate candidates to re-score exactly
  // (0 = 2 x k: on SIFT1M, GloVe-100, GIST1M and OpenAI embeddings it gave the same recall as 3 x k
  // and as re-scoring all ef of them, to within 0.0003, and 3-13% more queries per second than 3 x k
  // where full vectors are large). Ignored otherwise.
  std::size_t rerank = 0;
  // Stops the re-rank early (0 = off): candidates are scored in blocks, and scoring ends once the
  // next one, placed by this query's gap between estimated and exact distances, is more than this
  // many standard deviations past the k-th best. The cap is then max(`rerank`, `ef`): a wider beam
  // holds more true neighbours past a fixed cap, and the early stop ends the re-rank well before it
  // when they are found (at k = 100 a fixed 300 held recall at 0.988 from ef 400 on). 3 is a safe value.
  float rerank_z = 0.0f;
  SearchStats* stats = nullptr;     // optional
  SearchTrace* trace = nullptr;     // optional; costs nothing when null
  // Optional: only labels the filter allows are returned. Must come from this index's make_filter().
  const SearchFilter* filter = nullptr;
  FilterStrategy strategy = FilterStrategy::Auto;  // with a filter: force a strategy (benchmarks)
  // Zero-sample runtime distribution-shift protection: on principal-direction walks with kept full
  // vectors, if a query's subspace energy ratio drops far below the corpus subspace energy, fall back
  // to an exact full-dimension walk for that query automatically.
  bool auto_shift_fallback = true;
};

// Why a label is, or isn't, in a search's results: the answer to "why wasn't this retrieved?".
struct MissExplanation {
  enum class Cause : std::uint8_t {
    Returned,       // it is in the results
    NotInIndex,     // never added, or deleted
    FilteredOut,    // the search's filter excludes it
    NotNearEnough,  // the search was right: by exact distance it ranks below the top k
    SearchMissed,   // it is among the exact top k, but the approximate search didn't return it
  };
  Cause cause = Cause::NotInIndex;
  std::size_t exact_rank = 0;  // 1-based rank by exact distance among the live (allowed) vectors
  float distance = 0.0f;       // its exact distance to the query
  float kth_distance = 0.0f;   // distance of the k-th result the search returned
  bool scored = false;         // SearchMissed: the walk scored it but kept closer ones (else never reached it)
  std::size_t ef_needed = 0;   // SearchMissed: the smallest beam width (doubling, up to 4096) that returns it
};
std::string_view to_string(MissExplanation::Cause cause) noexcept;

// Zero-query layer-0 arrival-starvation health summary (single O(N * M0) pass).
struct InDegreeStats {
  std::size_t live = 0;         // live nodes counted
  double mean = 0.0;            // mean layer-0 in-degree across live nodes
  std::size_t min = 0;          // minimum layer-0 in-degree across live nodes
  std::size_t max = 0;          // maximum layer-0 in-degree across live nodes
  std::size_t zero_count = 0;   // live nodes with layer-0 in-degree == 0
  std::size_t low_count = 0;    // live nodes with layer-0 in-degree <= 2
  double low_frac = 0.0;        // low_count / live
  double head_mean = 0.0;       // mean layer-0 in-degree of earliest 50% of live nodes (by insertion slot)
  double tail_mean = 0.0;       // mean layer-0 in-degree of newest 20% of live nodes
  double tail_ratio = 1.0;      // tail_mean / head_mean (1.0 when empty or head_mean == 0)
};

// Target selection policy for zero-memory-overhead bounded degree-aware repair.
enum class RepairScope : std::uint8_t {
  RecentInDeg = 0,  // bottom-B by in-degree within the newest 2B live arrivals (Pareto-optimal at 5-10% budget)
  RecentTail = 1,   // newest B live arrivals (maximal cohort gap closure at 10-20% budget)
  GlobalInDeg = 2,  // bottom-B by in-degree across all live nodes (maximal aggregate recall)
};

struct RepairTailOptions {
  double budget_frac = 0.10;            // fraction of live nodes to repair (ignored when budget_nodes > 0)
  std::size_t budget_nodes = 0;         // explicit target count B (0: derive from budget_frac)
  RepairScope scope = RepairScope::RecentInDeg;
  std::size_t backlinks_per_target = 4; // target inbound layer-0 links per targeted node
  std::size_t ef_repair = 100;          // local beam search width (0: ef_construction)
  std::size_t min_safe_indeg = 4;       // in-degree floor guard: never evict a live neighbor with in_deg <= tau
  std::size_t threads = 0;              // 0: every core (parallelizes local candidate search)
};

struct RepairTailResult {
  std::size_t targets_repaired = 0;
  std::size_t edges_added_free = 0;
  std::size_t edges_replaced = 0;
  std::size_t edges_skipped_protected = 0;
  double tail_indeg_before = 0.0;
  double tail_indeg_after = 0.0;
};

// Hierarchical Navigable Small World index (Malkov & Yashunin, 2016).
//
// How an index was configured, and why, saved in its file. search() callers that pass no settings
// use k, ef, rerank and rerank_z from here (bindings fill them in; the C++ SearchOptions defaults are
// unchanged). build_auto() fills it in; set_profile() sets it by hand.
struct IndexProfile {
  std::size_t k = 10;
  std::size_t ef = 64;
  std::size_t rerank = 0;
  float rerank_z = 0.0f;
  float recall_target = 0.0f;    // the recall ef was calibrated for (0: not calibrated)
  float recall_measured = 0.0f;  // what calibration reached
  std::uint64_t calibrated_size = 0;  // live vectors when ef was calibrated
  float nav_variance = 0.0f;     // share of the variance the walk's principal directions held when built
  bool built_on_codes = false;   // the build searched and pruned on 8-bit codes (fast_build)
  bool refined = false;          // refine_links ran after the build
  bool filled = false;           // fill_free_links ran after the build
  // The prefetch setting chosen on `machine` (see machine_name()); a loaded index applies it only
  // on the same kind of machine.
  std::size_t prefetch_depth = std::numeric_limits<std::size_t>::max();
  std::size_t prefetch_lines = 1;
  std::string machine;
  std::vector<std::pair<std::string, std::string>> notes;  // setting, why it was chosen
};

// Thread safety: add(), remove() and search() may be called concurrently from any number of
// threads. train(), save() and compacted() must not run concurrently with add() or remove().
//
// Concurrency: search is lock-free. Neighbor-list slots are atomics written with release
// stores and read with acquire loads, so a reader that sees a node id also sees that node's
// data. Writers are serialized per node by a mutex that guards only that node's lists, and a
// thread never holds more than one node lock at a time, which rules out lock-order deadlocks.
// The entry point (node id + top level) is packed into one atomic word so readers always see
// a consistent pair.
//
// Deletes are tombstones: a removed node keeps routing searches through the graph but is never
// returned or linked to again. compacted() rebuilds the index without them.
class HnswIndex {
 public:
  explicit HnswIndex(const HnswParams& params);
  ~HnswIndex();

  HnswIndex(const HnswIndex&) = delete;
  HnswIndex& operator=(const HnswIndex&) = delete;

  // SQ8 only: learns per-dimension ranges from a representative sample. Must be called before
  // the first add(); values outside the sampled range are clamped. `threads == 0` uses every core.
  void train(const float* data, std::size_t n, std::size_t threads = 0);
  bool trained() const noexcept {
    return params_.quantization == Quantization::None || !sq8_scale_.empty() || !rbq_center_.empty();
  }

  // Inserts a vector of params().dim floats. Throws std::length_error when the index is full
  // and std::invalid_argument when `label` is already present.
  void add(std::uint64_t label, const float* vector);
  // Direct int8 quantized embedding ingestion: converts each int8 coordinate by `v * scale`
  // (default 1/127) and inserts into the index.
  void add_int8(std::uint64_t label, const std::int8_t* vector, float scale = 1.0f / 127.0f);

  // Tombstones `label`; returns false if it is not present. The label may be added again.
  bool remove(std::uint64_t label);

  // Raises the capacity to `max_elements` vectors (never lowers it). The nodes are copied into larger
  // blocks and the graph is kept, so growing costs a copy, not a rebuild. Not thread-safe: nothing else
  // may use the index meanwhile, as its memory moves.
  void reserve(std::size_t max_elements);

  // Returns up to k nearest live neighbors, closest first.
  std::vector<SearchResult> search(const float* query, std::size_t k,
                                   const SearchOptions& options = {}) const;
  // Zero-allocation search writing up to `k` labels and distances directly into caller buffers.
  // Returns the number of results written (<= k).
  std::size_t search_into(const float* query, std::size_t k, std::uint64_t* out_labels, float* out_distances,
                          const SearchOptions& options = {}) const;

  // The exact top-k: scores every live vector (only the allowed ones, with a filter). It is the
  // ground truth that recall is measured against, at the cost of a full scan. Uses the
  // full-precision vectors; an SQ8 index without them scores its codes instead.
  std::vector<SearchResult> exact_search(const float* query, std::size_t k, const SearchFilter* filter = nullptr) const;

  // Explains why `label` is or isn't among search(query, k, options)'s results: excluded, not
  // near enough, or missed by the approximate walk (and then whether it was reached, and what beam
  // width would have found it). Costs a full scan plus a few searches.
  MissExplanation explain(const float* query, std::size_t k, std::uint64_t label, const SearchOptions& options = {}) const;

  // Compiles a filter for search(): `allow` is asked once for each live node's label.
  SearchFilter make_filter(const std::function<bool(std::uint64_t label)>& allow) const;
  // The same, from a list of allowed labels; labels not in the index are ignored.
  SearchFilter make_filter(const std::uint64_t* labels, std::size_t count) const;

  // A fresh index holding only the live vectors (same parameters), for reclaiming the space of
  // deleted nodes. Requires full-precision vectors (always true unless SQ8 without keep_vectors,
  // where the decoded approximations are used instead).
  // shrink_capacity reserves only max(1, live_count()) slots in the replacement.
  std::unique_ptr<HnswIndex> compacted(std::size_t threads = 0, bool shrink_capacity = false) const;

  // Once the index is built: gives each node's free layer-0 link slots to its closest two-hop
  // neighbours. A cheaper way than fill_links to the same end, as links added here are never pruned
  // again. Must not run concurrently with add() or remove(). Returns the number of links added.
  std::size_t fill_free_links(std::size_t threads = 0);

  // Once the index is built: every node searches the finished graph and reconnects, as its first
  // neighbours were chosen from a sparser one. Must not run concurrently with add() or remove().
  // `exact` searches and prunes on full vectors even on an index built with fast_build. `first`: only
  // the nodes inserted from that position on (0 = all), e.g. those added since the last refine, so
  // that later insertions are refined like the bulk-built ones. `around`: also the older nodes those
  // link to on layer 0, so that they can choose the new nodes beside them. Returns the nodes refined.
  std::size_t refine_links(std::size_t threads = 0, std::size_t ef = 0, bool exact = false,
                           std::size_t first = 0, bool around = false, std::size_t limit = 0);  // ef 0: ef_construction
  // Refine a sufficiently grown tail in resumable chunks (zero means unrestricted). Same exclusive access as refine_links().
  std::size_t refine_growth(double threshold, std::size_t threads = 0, std::size_t max_nodes = 0);
  // The nodes refine_growth(threshold) would refine from (before the older neighbours `around` adds), 0 if not
  // due: what a maintenance dry run reports.
  std::size_t growth_tail(double threshold) const;
  // The size refine_growth() measures growth from: the calibrated size the graph was built (or loaded) with. A
  // recalibration calls this with the size it replaces before moving calibrated_size forward, so the grown tail is
  // still refined; later recalibrations leave it. Snapshots preserve the effective cursor.
  void keep_growth_base(std::uint64_t slots) noexcept {
    if (growth_base_ == kNoGrowthBase) growth_base_ = slots;
  }

  // Zero-query layer-0 in-degree distribution and head-vs-tail arrival-starvation telemetry.
  // Runs in one O(N * M0) pass over layer-0 neighbor slots.
  InDegreeStats in_degree_stats() const;

  // Zero-memory-overhead degree-aware bounded repair: restores inbound layer-0 links to starved
  // recent (or globally low-in-degree) nodes while enforcing the in-degree floor invariant
  // (never evicting edges into live neighbors with in_deg <= min_safe_indeg) and keeping
  // out-degree <= 2*M strictly. Must not run concurrently with add() or remove().
  RepairTailResult repair_tail(const RepairTailOptions& options = {});

  // HnswParams::extra_backlinks for the insertions from now on. It is not saved with the index, so an
  // index that keeps growing sets it again after load(). Must not run concurrently with add().
  void set_extra_backlinks(std::size_t count) { params_.extra_backlinks = count; }

  // Payload-aware graph shortcut links (Qdrant / Filtered-Vamana style): for each group of labels
  // sharing a categorical metadata value (e.g. tenant_id or category), connects nodes within the
  // group to up to `m_per_node` intra-group neighbors. Dramatically improves filtered-search recall
  // and latency in the 0.5-10% selectivity valley with zero cost on unfiltered searches.
  // Must not run concurrently with add() or remove(). Returns the total directed shortcut edges built.
  std::size_t build_payload_links(const std::vector<std::vector<std::uint64_t>>& groups,
                                  std::size_t m_per_node = 8, std::size_t threads = 0);
  void clear_payload_links();
  std::size_t payload_link_count() const noexcept { return payload_edges_.size(); }

  // SQ8: the share of the vectors' variance (in code space, up to `sample` live vectors) that their
  // 8-bit codes miss. Rounding alone loses about 1e-4; a vector added outside the ranges train() saw is
  // clipped to them and loses far more. 0 for other quantizations, or without the full vectors.
  double code_error(std::size_t sample = 5000, std::size_t threads = 0) const;

  // SQ8 with full vectors: refits the code ranges on the live vectors and re-encodes every node in place,
  // keeping the graph, for when vectors added since the build lie outside the ranges (code_error).
  // Not thread-safe: nothing else may use the index meanwhile.
  void requantize(std::size_t threads = 0);

  // SQ8 with full vectors: refits the principal-direction basis (respecting nav_rotate) and code ranges
  // on the live vectors and re-encodes every node in place without rebuilding the graph. If
  // `new_nav_dim == 0`, keeps current nav_dim; otherwise reallocates layer 0 copying all graph links.
  // Updates profile_.nav_variance. Not thread-safe: nothing else may use the index meanwhile.
  void retrain_nav(std::size_t new_nav_dim = 0, std::size_t threads = 0);

  // SQ8 with full vectors: re-encodes every node's codes at `bits` (8 or 4) from its full vector, keeping
  // the graph and the code ranges, so a graph built on 8-bit codes can be walked on 4-bit ones (or back).
  // Not thread-safe: nothing else may use the index meanwhile, as its memory moves.
  void set_code_bits(std::size_t bits, std::size_t threads = 0);

  void save(const std::string& path) const;
  // Loads a snapshot; corrupt or truncated files throw. With max_bytes, a snapshot whose index
  // would allocate more than that is refused before allocating (for untrusted files).
  static std::unique_ptr<HnswIndex> load(const std::string& path, std::size_t max_bytes = 0);
  // Memory an index with these parameters allocates up front (the layer-0 block, plus full
  // vectors for SQ8 with keep_vectors), before any upper-layer lists.
  static std::size_t estimated_bytes(const HnswParams& params) noexcept;

  // The graph without its vectors: every node's label, level and links. For shipping a prebuilt
  // index next to vectors that are stored elsewhere (e.g. the web demo's int8 file): a few bytes
  // per link instead of 4 * dim per node. Links are 16-bit when the index has < 65,536 nodes.
  // Only for full-precision indexes without deletions.
  std::vector<std::uint8_t> export_graph() const;
  // Rebuilds an index from export_graph() bytes and the vectors, where row `label` of `vectors`
  // (n x params.dim) is that label's vector. Validates every link, so corrupt bytes throw.
  static std::unique_ptr<HnswIndex> import_graph(const HnswParams& params, const float* vectors, std::size_t n,
                                                 const std::uint8_t* bytes, std::size_t size);

  // Introspection, used by tests, benchmarks and the topology export for the visualizer.
  std::size_t size() const noexcept { return count_.load(std::memory_order_acquire); }  // slots used
  std::size_t deleted_count() const noexcept { return deleted_count_.load(std::memory_order_acquire); }
  std::size_t live_count() const noexcept { return size() - deleted_count(); }
  bool contains(std::uint64_t label) const;
  const HnswParams& params() const noexcept { return params_; }
  SimdLevel simd_level() const noexcept { return simd_level_; }
  int max_level() const noexcept;
  int level_of(std::uint64_t label) const;
  std::vector<std::uint64_t> neighbors_of(std::uint64_t label, int layer) const;
  std::size_t memory_bytes() const noexcept;

  // Memory prefetching in the search loop: keep `depth` of a node's unvisited neighbors prefetched
  // ahead of the one being scored, `lines` cache lines of each. The default (every neighbor, one
  // line) was the best measured on SIFT1M; tune_prefetch() measures the best for this machine and
  // data. Not thread-safe against concurrent searches; set it before serving.
  void set_prefetch(std::size_t depth, std::size_t lines) noexcept;
  std::pair<std::size_t, std::size_t> prefetch_settings() const noexcept { return {prefetch_depth_, prefetch_lines_}; }
  // Times searches of `queries` (n rows; a few hundred, e.g. sampled from the data) at a grid of
  // prefetch settings and keeps the fastest, if it beats the default by at least 3% (smaller
  // differences are noise). Machine-specific, so not saved with the index: tune after loading.
  // Measured: +17% on GloVe-100 at full precision, nothing on GIST1M with SQ8. Returns the setting.
  std::pair<std::size_t, std::size_t> tune_prefetch(const float* queries, std::size_t n, std::size_t k = 10,
                                                    std::size_t ef = 64, std::size_t rerank = 0, float rerank_z = 0.0f);

  // The stored vector of `label` (dim floats, normalized for cosine; decoded from the codes if the full
  // vectors aren't kept). Returns false if the label isn't live.
  bool get_vector(std::uint64_t label, float* out) const;
  // Every live label, in no particular order.
  std::vector<std::uint64_t> live_labels() const;
  // The walk's principal directions (nav_dim rows of dim floats; empty without them).
  const std::vector<float>& nav_basis() const noexcept { return nav_basis_; }

  const IndexProfile& profile() const noexcept { return profile_; }
  // Not thread-safe against concurrent searches that read it; set it before serving.
  void set_profile(IndexProfile profile) { profile_ = std::move(profile); }

 private:
  friend class GpuHnswIndex;
  using id_t = std::uint32_t;
  struct Candidate {
    float distance;
    id_t id;
  };
  struct CloserFirst {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept { return a.distance > b.distance; }
  };
  struct FartherFirst {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept { return a.distance < b.distance; }
  };
  class Scorer;

  // Entry point packing: high 32 bits = top level + 1 (0 means empty), low 32 bits = node id.
  static constexpr std::uint64_t kEmpty = 0;
  static std::uint64_t pack_entry(id_t id, int level) noexcept {
    return (static_cast<std::uint64_t>(level + 1) << 32) | id;
  }

  bool sq8() const noexcept { return params_.quantization == Quantization::SQ8; }
  bool rabitq() const noexcept { return params_.quantization == Quantization::RaBitQ; }
  bool quantized() const noexcept { return params_.quantization != Quantization::None; }
  std::size_t rabitq_record_bytes() const noexcept;
  std::byte* record(id_t id) const noexcept { return level0_.get() + id * node_stride_; }
  // Full-precision vector: inside the layer-0 record (None) or in full_ (quantized + keep_vectors).
  const float* full_vector(id_t id) const noexcept;  // null with half_vectors
  const std::uint16_t* half_vector(id_t id) const noexcept {
    return half_.get() + static_cast<std::size_t>(id) * params_.dim;
  }
  // The full-precision distance from `query` to node `id`, from whichever copy is kept.
  float full_distance(const float* query, id_t id) const noexcept {
    return half_ ? dist_half_(query, half_vector(id), params_.dim) : dist_(query, full_vector(id), params_.dim);
  }
  bool has_full_x4() const noexcept { return half_ ? dist_half_x4_ != nullptr : dist_x4_ != nullptr; }
  void full_distance_x4(const float* query, id_t id0, id_t id1, id_t id2, id_t id3, float out[4]) const noexcept {
    if (half_) {
      dist_half_x4_(query, half_vector(id0), half_vector(id1), half_vector(id2), half_vector(id3), params_.dim, out);
    } else {
      dist_x4_(query, full_vector(id0), full_vector(id1), full_vector(id2), full_vector(id3), params_.dim, out);
    }
  }
  const void* full_address(id_t id) const noexcept {
    return half_ ? static_cast<const void*>(half_vector(id)) : static_cast<const void*>(full_vector(id));
  }
  // Node `id`'s full vector as floats: in place, or decoded from halves into `scratch`.
  const float* full_floats(id_t id, std::vector<float>& scratch) const;
  bool has_full_vectors() const noexcept { return !quantized() || params_.keep_vectors; }
  // Codes per node, and the projection onto the walk's directions (nav_dim only).
  std::size_t code_dim() const noexcept { return params_.nav_dim != 0 ? params_.nav_dim : params_.dim; }
  bool four_bit() const noexcept { return params_.code_bits == 4; }
  // Bytes of code per node: one per code, or two codes to a byte padded to 32 codes (src/sq4.h).
  std::size_t code_bytes() const noexcept { return four_bit() ? (code_dim() + 31) / 32 * 16 : code_dim(); }
  float max_code() const noexcept { return four_bit() ? 15.0f : 255.0f; }
  std::uint8_t code_at(const std::uint8_t* codes, std::size_t i) const noexcept;
  void project(const float* v, float* out) const noexcept;
  void project_query(const float* query, float* out) const;
  void prepare_query_projection();
  const std::uint8_t* codes_of(id_t id) const noexcept {
    return reinterpret_cast<const std::uint8_t*>(record(id) + sizeof(float));
  }
  float code_norm(id_t id) const noexcept { return *reinterpret_cast<const float*>(record(id)); }
  void encode(const float* v, std::uint8_t* codes, float* norm) const noexcept;
  // Each code's range over `n` stored vectors: row(i, out) writes the i-th one, or returns false to skip it.
  void fit_code_ranges(std::size_t n, const std::function<bool(std::size_t, float*)>& row, std::size_t threads);
  void decode(id_t id, float* out) const noexcept;
  bool is_deleted(id_t id) const noexcept;
  bool is_ready(id_t id) const noexcept;
  std::mutex& node_lock(id_t id) const noexcept { return node_locks_[id & (kLockStripes - 1)].mu; }

  // Layout of a neighbor list: [count, id_0, id_1, ..., id_{capacity-1}].
  id_t* links_of(id_t id, int layer) noexcept;
  const id_t* links_of(id_t id, int layer) const noexcept;
  std::size_t max_links(int layer) const noexcept { return layer == 0 ? max_links0_ : params_.M; }

  float pair_distance(id_t a, id_t b) const noexcept;
  // pair_distance split in two where it would decode 8-bit codes: one node folded into weights once (as a
  // query is), then scored against other nodes' codes without decoding them.
  struct FoldedNode {
    id_t id = 0;
    const float* weights = nullptr;  // nullptr: not folded, pair_distance(id, other) instead
    float offset = 0.0f;
    float norm = 0.0f;
  };
  bool folds_pairs() const noexcept;
  // `weights` holds code_dim() floats and must outlive the result's use.
  FoldedNode fold_node(id_t id, float* weights) const noexcept;
  float pair_distance(const FoldedNode& a, id_t b) const noexcept;
  int random_level();
  void copy_links(id_t id, int layer, std::vector<id_t>& out) const;
  // Caller must hold node_locks_[id].
  void write_links(id_t id, int layer, const std::vector<Candidate>& neighbors) noexcept;

  id_t greedy_descend(const Scorer& scorer, id_t entry, int from_layer, int to_layer, SearchStats& stats,
                      SearchTrace* trace) const;
  // Beam search on one layer. Tombstoned nodes are routed through but not returned, unless
  // `keep_deleted` (an insert that found no live neighbour links through them instead).
  // With `patience`, it also stops once the best `k` have gone that many expansions unchanged.
  std::vector<Candidate> search_layer(const Scorer& scorer, id_t entry, std::size_t ef, int layer,
                                      SearchStats& stats, SearchTrace* trace, bool keep_deleted = false,
                                      std::size_t k = 0, std::size_t patience = 0) const;
  // search_layer on an index with deletions: tombstones route the search but don't count as results.
  std::vector<Candidate> search_layer_tombstones(const Scorer& scorer, id_t entry, std::size_t ef, int layer,
                                                 SearchStats& stats, SearchTrace* trace, std::size_t k,
                                                 std::size_t patience) const;
  // Layer-0 beam search that only returns nodes the filter allows (Inline or TwoHop).
  std::vector<Candidate> search_layer_filtered(const Scorer& scorer, id_t entry, std::size_t ef,
                                               const SearchFilter& filter, bool two_hop, SearchStats& stats,
                                               SearchTrace* trace) const;
  // Exact: scores every allowed node and keeps the best `keep`.
  std::vector<Candidate> scan_allowed(const Scorer& scorer, const SearchFilter& filter, std::size_t keep,
                                      SearchStats& stats) const;
  FilterStrategy choose_strategy(const SearchFilter& filter, std::size_t ef) const noexcept;
  // Loaders: every link names one of the first `count` nodes, on a layer that node is on.
  bool links_are_valid(std::size_t count) const noexcept;
  SearchFilter filter_from_ids(std::vector<id_t> ids) const;
  void validate_filter(const SearchFilter* filter) const {
    if (filter && filter->owner_ && filter->owner_ != filter_identity_)
      throw std::invalid_argument("filter belongs to a different index; rebuild it from the allowed labels");
  }
  // The neighbor-selection heuristic (Algorithm 4 in the paper): keep a candidate only if it is
  // closer to the base point than to every neighbor already kept. This keeps links pointing in
  // diverse directions, which is what makes the graph navigable across clusters.
  std::vector<Candidate> select_neighbors(std::vector<Candidate> candidates, std::size_t max_count) const;
  void connect(id_t id, const std::vector<Candidate>& neighbors, int layer);
  void add_extra_backlinks(id_t id, const std::vector<Candidate>& candidates, const std::vector<Candidate>& chosen);

  std::size_t search_core(const float* query, std::size_t k, const SearchOptions& options,
                          std::vector<Candidate>& candidates) const;

  HnswParams params_;
  const std::shared_ptr<const char> filter_identity_ = std::make_shared<char>();
  SimdLevel simd_level_;
  DistanceFn dist_;
  DistanceX4Fn dist_x4_ = nullptr;
  Sq8DotFn sq8_dot_;
  // SQ8 in integers (int8 per-query weights), where the CPU has a kernel faster than the float one.
  Sq8IntDotFn sq8_int_dot_;
  Sq8IntDotX4Fn sq8_int_dot_x4_;
  Sq8IntMatvec4Fn sq8_int_matvec4_;
  Sq4Kernels sq4_kernels_;  // 4-bit codes: 1-way + 4-way + optional AVX-512 VNNI weight prepack
  RabitqIpFn rabitq_ip_;
  std::size_t max_links0_;
  double level_mult_;

  // Layer 0 is one contiguous block (2 MiB huge pages when large). Each node's record holds its
  // vector (floats, or SQ8 norm + codes) followed by its layer-0 neighbor list, so expanding a
  // node touches adjacent cache lines.
  std::size_t links0_offset_;
  std::size_t node_stride_;
  struct AlignedFree {
    void operator()(void* p) const noexcept;
  };
  std::unique_ptr<std::byte[], AlignedFree> allocate_level0() const;
  std::unique_ptr<std::byte[], AlignedFree> level0_;

  // SQ8: per-dimension x = min + code * scale (scale = range / 255, or / 15 with 4-bit codes), and the
  // kept full-precision vectors.
  std::vector<float> sq8_min_;
  std::vector<float> sq8_scale_;
  bool walk_full_ = false;
  bool build_exact_ = false;  // refine_links(exact): pair_distance uses full vectors for now
  std::vector<float> nav_basis_;  // nav_dim: the directions, nav_dim rows of dim floats
  DistanceFn dot_ = nullptr;      // nav_dim: 1 - dot, to project a vector
  // nav_dim, for queries: nav_basis_ rounded to int8, one row at a time, with each row's scale and
  // sum, plus a transposed float copy (dim x nav_dim) so outlier coordinates accumulate contiguously.
  // Not saved: rebuilt from nav_basis_.
  std::vector<std::int8_t> nav_ibasis_;
  std::vector<float> nav_iscale_;
  std::vector<std::int64_t> nav_isum_;
  std::vector<float> nav_basis_t_;
  std::unique_ptr<float[], AlignedFree> full_;
  std::unique_ptr<std::uint16_t[], AlignedFree> half_;  // instead of full_, with half_vectors
  HalfDistanceFn dist_half_ = nullptr;
  HalfDistanceX4Fn dist_half_x4_ = nullptr;
  HalfToFloatFn half_to_float_ = nullptr;  // widens a whole 16-bit vector (full_floats)
  FloatToHalfFn float_to_half_ = nullptr;  // narrows a whole 32-bit vector to 16-bit (add)

  // RaBitQ: the centroid, the rotation's random signs, and the padded (power of two) dimension.
  std::vector<float> rbq_center_;
  std::vector<std::int8_t> rbq_signs_;
  std::size_t rbq_padded_ = 0;

  // Upper layers are sparse (~1/M of nodes reach layer 1), so they are stored per node.
  std::vector<std::unique_ptr<id_t[]>> upper_links_;
  std::vector<std::int8_t> levels_;
  std::vector<std::uint64_t> labels_;
  std::unique_ptr<std::uint8_t[]> deleted_;  // tombstones, accessed atomically
  std::unique_ptr<std::uint8_t[]> ready_;    // set after vector/codes/label are written, accessed atomically
  std::atomic<std::size_t> deleted_count_{0};

  // Striped per-node writer locks (cache-line padded to avoid false sharing): a thread never holds
  // two node locks at once, so striping cannot deadlock and saves 40-80 bytes per capacity slot.
  static constexpr std::size_t kLockStripes = 8192;
  struct alignas(64) PaddedMutex {
    std::mutex mu;
  };
  mutable std::unique_ptr<PaddedMutex[]> node_locks_;
  std::mutex entry_lock_;
  std::atomic<std::uint64_t> entry_{kEmpty};
  std::atomic<std::size_t> count_{0};

  mutable std::mutex label_lock_;
  std::unordered_map<std::uint64_t, id_t> label_to_id_;

  std::mutex rng_lock_;
  std::mt19937_64 rng_;

  std::unique_ptr<detail::VisitedPool> visited_pool_;

  std::size_t prefetch_depth_ = std::numeric_limits<std::size_t>::max();  // everything up front
  std::size_t prefetch_lines_ = 1;
  IndexProfile profile_;
  std::size_t refined_slots_ = 0;
  bool growth_pending_ = false;  // finish a bounded pass even below the trigger
  static constexpr std::uint64_t kNoGrowthBase = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t growth_base_ = kNoGrowthBase;  // keep_growth_base(); unset: profile_.calibrated_size
  std::uint64_t growth_base() const noexcept {
    return growth_base_ != kNoGrowthBase ? growth_base_ : profile_.calibrated_size;
  }

  // Optional payload-aware shortcut edges (CSR format, indexed by internal slot id). Empty when unused.
  std::vector<std::uint32_t> payload_offsets_;
  std::vector<id_t> payload_edges_;
};

}  // namespace epzero
