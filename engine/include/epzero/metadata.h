#pragma once

// Metadata stored beside the vectors, for filtered search.
//
// Each label carries named fields (text, integers, decimals, booleans, string/integer arrays, or
// geographic coordinates). select() / select_expr() turns conditions on them into the labels that
// pass, which HnswIndex::make_filter compiles into a SearchFilter.
//
// Equality looks values up in an inverted index per field; numeric ranges walk an ordered map;
// text $prefix walks an ordered string map; optional trigram indexes accelerate $contains; and
// $geo_radius prunes by latitude band before exact Haversine evaluation.
//
// Thread safety: set(), patch(), remove(), and enable_trigram_index() may run concurrently with
// select() and with each other.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace epzero {

struct GeoPoint {
  double lat = 0.0;  // degrees in [-90, 90]
  double lon = 0.0;  // degrees in [-180, 180]
  bool operator==(const GeoPoint& o) const noexcept { return lat == o.lat && lon == o.lon; }
};

using MetaValue = std::variant<std::int64_t, double, std::string, bool, std::vector<std::string>,
                               std::vector<std::int64_t>, GeoPoint>;

// One condition on a field; select() requires all of them.
struct MetaCondition {
  std::string field;
  std::vector<MetaValue> any_of;        // scalar equality / $in (also matches array element membership)
  std::vector<MetaValue> contains_any;  // array/scalar contains at least one of these elements
  std::vector<MetaValue> contains_all;  // array/scalar contains every one of these elements
  std::optional<double> min;
  std::optional<double> max;
  bool min_exclusive = false;
  bool max_exclusive = false;
  bool negate = false;  // the label has the field and fails the rest of the condition
  std::optional<std::string> prefix;
  std::optional<std::string> contains;
  bool case_insensitive = false;
  bool missing = false;
  std::optional<GeoPoint> geo_center;
  std::optional<double> geo_radius_m;  // meters (Haversine distance <= geo_radius_m)
};

// Arbitrary boolean query tree over MetaCondition leaves: And, Or, Not.
struct MetaExpr {
  enum class Op : std::uint8_t { Condition, And, Or, Not };
  Op op = Op::Condition;
  MetaCondition condition;
  std::vector<MetaExpr> children;

  static MetaExpr leaf(MetaCondition c) {
    MetaExpr e;
    e.op = Op::Condition;
    e.condition = std::move(c);
    return e;
  }
  static MetaExpr all(std::vector<MetaExpr> clauses) {
    MetaExpr e;
    e.op = Op::And;
    e.children = std::move(clauses);
    return e;
  }
  static MetaExpr any(std::vector<MetaExpr> clauses) {
    MetaExpr e;
    e.op = Op::Or;
    e.children = std::move(clauses);
    return e;
  }
  static MetaExpr invert(MetaExpr child) {
    MetaExpr e;
    e.op = Op::Not;
    e.children.push_back(std::move(child));
    return e;
  }
};

struct MetaNumericStats {
  std::size_t count = 0;
  double min = 0.0;
  double max = 0.0;
  double sum = 0.0;
  double avg = 0.0;
};

class MetadataIndex {
 public:
  using Fields = std::vector<std::pair<std::string, MetaValue>>;

  MetadataIndex() = default;
  MetadataIndex(MetadataIndex&& other) noexcept;
  MetadataIndex& operator=(MetadataIndex&& other) noexcept;

  // Sets `label`'s fields, replacing any it had. A field named twice keeps the last value.
  void set(std::uint64_t label, const Fields& fields);
  // Partially updates `label`'s fields without erasing untouched fields; `unset` removes named fields.
  void patch(std::uint64_t label, const Fields& updates, const std::vector<std::string>& unset = {});
  // Forgets `label`; returns false if it had no fields.
  bool remove(std::uint64_t label);

  // Enables (or rebuilds) a 3-gram inverted index on `field` to accelerate `$contains` substring
  // queries from O(U) dictionary scans to sublinear trigram posting intersections.
  void enable_trigram_index(const std::string& field);
  bool has_trigram_index(const std::string& field) const;

  // The labels meeting every condition, in increasing order (no conditions: every label).
  std::vector<std::uint64_t> select(const std::vector<MetaCondition>& conditions) const;
  // The labels meeting an arbitrary boolean expression tree (And / Or / Not / Condition), sorted.
  std::vector<std::uint64_t> select_expr(const MetaExpr& expr) const;
  std::size_t count(const std::vector<MetaCondition>& conditions = {}) const;
  std::size_t count_expr(const MetaExpr& expr) const;

  // Value frequency counts for `field` across labels matching `conditions` (or `expr`), sorted by
  // count descending (tie-broken by canonical key). `limit == 0` returns all distinct values.
  std::vector<std::pair<MetaValue, std::size_t>> facets(const std::string& field,
                                                        const std::vector<MetaCondition>& conditions = {},
                                                        std::size_t limit = 0) const;
  std::vector<std::pair<MetaValue, std::size_t>> facets_expr(const std::string& field, const MetaExpr& expr,
                                                             std::size_t limit = 0) const;
  // Numeric summary statistics (count, min, max, sum, avg) for `field` across matching labels.
  MetaNumericStats stats(const std::string& field, const std::vector<MetaCondition>& conditions = {}) const;
  MetaNumericStats stats_expr(const std::string& field, const MetaExpr& expr) const;

  // `label`'s fields, empty if it has none.
  Fields get(std::uint64_t label) const;

  std::size_t size() const;  // labels with fields
  bool contains(std::uint64_t label) const;

  void save(const std::string& path) const;
  static MetadataIndex load(const std::string& path);

  // Haversine great-circle distance in meters between two GeoPoints.
  static double haversine_meters(const GeoPoint& a, const GeoPoint& b) noexcept;

 private:
  static std::string key_of(const MetaValue& value);
  static std::optional<double> number_of(const MetaValue& value);
  void index_value_locked(const std::string& name, std::uint64_t label, const MetaValue& value);
  void unindex_value_locked(const std::string& name, std::uint64_t label, const MetaValue& value);
  void remove_locked(std::uint64_t label);
  std::vector<std::uint64_t> all_labels_locked() const;
  std::vector<std::uint64_t> select_one(const MetaCondition& condition) const;
  std::vector<std::uint64_t> select_locked(const std::vector<MetaCondition>& conditions) const;
  std::vector<std::uint64_t> eval_expr_locked(const MetaExpr& expr) const;
  std::vector<std::pair<MetaValue, std::size_t>> facets_over_locked(const std::string& field,
                                                                    const std::vector<std::uint64_t>& labels,
                                                                    std::size_t limit) const;
  MetaNumericStats stats_over_locked(const std::string& field, const std::vector<std::uint64_t>& labels) const;

  struct Field {
    std::unordered_map<std::string, std::unordered_set<std::uint64_t>> by_value;  // equality/element key -> labels
    std::map<double, std::unordered_set<std::uint64_t>> by_number;               // numeric values, ordered
    std::map<std::string, std::unordered_set<std::uint64_t>> by_text;            // exact text values, ordered
    std::map<double, std::vector<std::pair<std::uint64_t, GeoPoint>>> by_geo_lat;  // latitude-ordered geo points
    std::unordered_set<std::uint64_t> labels;                                    // every label that has it
    mutable std::unique_ptr<std::mutex> icase_lock = std::make_unique<std::mutex>();
    mutable bool icase_dirty = true;
    mutable std::map<std::string, std::vector<const std::unordered_set<std::uint64_t>*>> by_text_icase;
    bool trigram_enabled = false;
    std::unordered_map<std::uint32_t, std::unordered_set<std::uint64_t>> trigrams;  // lowercased 3-byte trigram -> labels
  };
  static void ensure_icase_index(const Field& field);
  static void add_trigrams(Field& field, std::uint64_t label, const std::string& text);
  static void rebuild_trigrams(Field& field, const std::unordered_map<std::uint64_t, Fields>& rows,
                               const std::string& field_name);

  mutable std::shared_mutex lock_;
  std::unordered_map<std::string, Field> fields_;
  std::unordered_set<std::string> trigram_fields_;  // remembered even if field has no docs yet
  std::unordered_map<std::uint64_t, Fields> rows_;
};

}  // namespace epzero
