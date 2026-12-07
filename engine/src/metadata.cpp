#include "epzero/metadata.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace epzero {
namespace {

constexpr char kMagic[8] = {'E', 'P', 'Z', 'R', 'M', 'E', 'T', 'A'};
constexpr std::uint32_t kVersion1 = 1;
constexpr std::uint32_t kVersion2 = 2;
constexpr std::uint32_t kMaxName = 4096;
constexpr std::uint32_t kMaxText = 1u << 20;
constexpr std::uint32_t kMaxFields = 4096;
constexpr std::uint32_t kMaxArrayLen = 65536;
constexpr double kEarthRadiusM = 6371008.8;
constexpr double kPi = 3.14159265358979323846;

enum class Type : std::uint8_t {
  Integer = 0,
  Decimal = 1,
  Text = 2,
  Boolean = 3,
  TextArray = 4,
  IntArray = 5,
  Geo = 6,
};

template <typename T>
void write_pod(std::ofstream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T read_pod(std::ifstream& in) {
  T value{};
  if (!in.read(reinterpret_cast<char*>(&value), sizeof(T))) throw std::runtime_error("metadata file is truncated");
  return value;
}

std::string read_string(std::ifstream& in, std::uint32_t limit) {
  const auto length = read_pod<std::uint32_t>(in);
  if (length > limit) throw std::runtime_error("metadata file is corrupt");
  std::string text(length, '\0');
  if (length > 0 && !in.read(text.data(), length)) throw std::runtime_error("metadata file is truncated");
  return text;
}

void write_string(std::ofstream& out, const std::string& text) {
  write_pod(out, static_cast<std::uint32_t>(text.size()));
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

std::vector<std::uint64_t> sorted(const std::unordered_set<std::uint64_t>& labels) {
  std::vector<std::uint64_t> out(labels.begin(), labels.end());
  std::sort(out.begin(), out.end());
  return out;
}

std::string to_lower_ascii(const std::string& s) {
  std::string out = s;
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

inline std::uint32_t pack_trigram(unsigned char a, unsigned char b, unsigned char c) noexcept {
  return (static_cast<std::uint32_t>(a) << 16) | (static_cast<std::uint32_t>(b) << 8) | static_cast<std::uint32_t>(c);
}

bool text_starts_with(const std::string& text, const std::string& prefix, bool icase) {
  if (text.size() < prefix.size()) return false;
  if (!icase) return std::memcmp(text.data(), prefix.data(), prefix.size()) == 0;
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(text[i])) != std::tolower(static_cast<unsigned char>(prefix[i]))) {
      return false;
    }
  }
  return true;
}

bool text_contains(const std::string& text, const std::string& needle, bool icase) {
  if (needle.empty()) return true;
  if (!icase) return text.find(needle) != std::string::npos;
  const std::string lt = to_lower_ascii(text);
  const std::string ln = to_lower_ascii(needle);
  return lt.find(ln) != std::string::npos;
}

bool scalar_matches_element(const MetaValue& elem, const MetaValue& cand, bool icase,
                            const std::function<std::string(const MetaValue&)>& key_fn) {
  if (icase) {
    const auto* et = std::get_if<std::string>(&elem);
    const auto* ct = std::get_if<std::string>(&cand);
    if (et != nullptr && ct != nullptr) return to_lower_ascii(*et) == to_lower_ascii(*ct);
  }
  return key_fn(elem) == key_fn(cand);
}

bool value_contains_element(const MetaValue& val, const MetaValue& cand, bool icase,
                            const std::function<std::string(const MetaValue&)>& key_fn) {
  if (const auto* arr = std::get_if<std::vector<std::string>>(&val)) {
    const auto* ct = std::get_if<std::string>(&cand);
    if (ct == nullptr) return false;
    const std::string lc = icase ? to_lower_ascii(*ct) : *ct;
    for (const auto& s : *arr) {
      if (icase ? (to_lower_ascii(s) == lc) : (s == lc)) return true;
    }
    return false;
  }
  if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&val)) {
    const std::string ck = key_fn(cand);
    for (std::int64_t x : *iarr) {
      if (key_fn(MetaValue{x}) == ck) return true;
    }
    return false;
  }
  return scalar_matches_element(val, cand, icase, key_fn);
}

bool matches_condition_value(const MetaValue& val, const MetaCondition& c,
                             const std::function<std::optional<double>(const MetaValue&)>& num_of,
                             const std::function<std::string(const MetaValue&)>& key_fn) {
  const bool ranged = c.min.has_value() || c.max.has_value();
  const auto in_range = [&](double x) {
    if (std::isnan(x)) return false;
    if (c.min && (c.min_exclusive ? !(x > *c.min) : !(x >= *c.min))) return false;
    if (c.max && (c.max_exclusive ? !(x < *c.max) : !(x <= *c.max))) return false;
    return true;
  };
  bool matched = true;

  if (c.geo_center.has_value() && c.geo_radius_m.has_value()) {
    const auto* gp = std::get_if<GeoPoint>(&val);
    matched = gp != nullptr && MetadataIndex::haversine_meters(*gp, *c.geo_center) <= *c.geo_radius_m;
  }

  if (matched && !c.contains_any.empty()) {
    bool any = false;
    for (const MetaValue& cand : c.contains_any) {
      if (value_contains_element(val, cand, c.case_insensitive, key_fn)) {
        any = true;
        break;
      }
    }
    matched = any;
  }

  if (matched && !c.contains_all.empty()) {
    for (const MetaValue& cand : c.contains_all) {
      if (!value_contains_element(val, cand, c.case_insensitive, key_fn)) {
        matched = false;
        break;
      }
    }
  }

  if (matched && !c.any_of.empty()) {
    bool any = false;
    for (const MetaValue& cand : c.any_of) {
      if (ranged) {
        const auto num = num_of(cand);
        if (!num || !in_range(*num)) continue;
      }
      if (value_contains_element(val, cand, c.case_insensitive, key_fn)) {
        any = true;
        break;
      }
    }
    matched = any;
  } else if (matched && ranged) {
    if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&val)) {
      bool any = false;
      for (std::int64_t x : *iarr) {
        if (in_range(static_cast<double>(x))) {
          any = true;
          break;
        }
      }
      matched = any;
    } else {
      const auto num = num_of(val);
      matched = num.has_value() && in_range(*num);
    }
  }

  if (matched && c.prefix.has_value()) {
    if (const auto* text_val = std::get_if<std::string>(&val)) {
      matched = text_starts_with(*text_val, *c.prefix, c.case_insensitive);
    } else if (const auto* arr = std::get_if<std::vector<std::string>>(&val)) {
      matched = std::any_of(arr->begin(), arr->end(),
                            [&](const std::string& s) { return text_starts_with(s, *c.prefix, c.case_insensitive); });
    } else {
      matched = false;
    }
  }
  if (matched && c.contains.has_value()) {
    if (const auto* text_val = std::get_if<std::string>(&val)) {
      matched = text_contains(*text_val, *c.contains, c.case_insensitive);
    } else if (const auto* arr = std::get_if<std::vector<std::string>>(&val)) {
      matched = std::any_of(arr->begin(), arr->end(),
                            [&](const std::string& s) { return text_contains(s, *c.contains, c.case_insensitive); });
    } else {
      matched = false;
    }
  }
  return c.negate ? !matched : matched;
}

void validate_field_value(const std::string& name, const MetaValue& value) {
  if (name.size() > kMaxName) throw std::invalid_argument("metadata field names are limited to 4096 bytes");
  if (const auto* text = std::get_if<std::string>(&value); text != nullptr && text->size() > kMaxText) {
    throw std::invalid_argument("metadata text values are limited to 1 MiB");
  }
  if (const auto* arr = std::get_if<std::vector<std::string>>(&value)) {
    if (arr->size() > kMaxArrayLen) throw std::invalid_argument("metadata string array exceeds maximum length");
    for (const auto& s : *arr) {
      if (s.size() > kMaxText) throw std::invalid_argument("metadata text element exceeds 1 MiB");
    }
  }
  if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&value)) {
    if (iarr->size() > kMaxArrayLen) throw std::invalid_argument("metadata integer array exceeds maximum length");
  }
  if (const auto* gp = std::get_if<GeoPoint>(&value)) {
    if (!std::isfinite(gp->lat) || !std::isfinite(gp->lon) || gp->lat < -90.0 || gp->lat > 90.0 ||
        gp->lon < -180.0 || gp->lon > 180.0) {
      throw std::invalid_argument("GeoPoint lat must be in [-90, 90] and lon in [-180, 180]");
    }
  }
}

}  // namespace

double MetadataIndex::haversine_meters(const GeoPoint& a, const GeoPoint& b) noexcept {
  const double lat1 = a.lat * (kPi / 180.0);
  const double lat2 = b.lat * (kPi / 180.0);
  const double dlat = (b.lat - a.lat) * (kPi / 180.0);
  const double dlon = (b.lon - a.lon) * (kPi / 180.0);
  const double s1 = std::sin(dlat * 0.5);
  const double s2 = std::sin(dlon * 0.5);
  const double h = s1 * s1 + std::cos(lat1) * std::cos(lat2) * s2 * s2;
  const double clamped = std::clamp(h, 0.0, 1.0);
  return 2.0 * kEarthRadiusM * std::asin(std::sqrt(clamped));
}

MetadataIndex::MetadataIndex(MetadataIndex&& other) noexcept {
  std::unique_lock lock(other.lock_);
  fields_ = std::move(other.fields_);
  trigram_fields_ = std::move(other.trigram_fields_);
  rows_ = std::move(other.rows_);
}

MetadataIndex& MetadataIndex::operator=(MetadataIndex&& other) noexcept {
  if (this != &other) {
    std::scoped_lock lock(lock_, other.lock_);
    fields_ = std::move(other.fields_);
    trigram_fields_ = std::move(other.trigram_fields_);
    rows_ = std::move(other.rows_);
  }
  return *this;
}

std::optional<double> MetadataIndex::number_of(const MetaValue& value) {
  if (const auto* i = std::get_if<std::int64_t>(&value)) return static_cast<double>(*i);
  if (const auto* d = std::get_if<double>(&value)) return *d;
  return std::nullopt;
}

std::string MetadataIndex::key_of(const MetaValue& value) {
  if (const auto number = number_of(value)) {
    char buffer[32];
    const auto end = std::to_chars(buffer, buffer + sizeof(buffer), *number == 0.0 ? 0.0 : *number).ptr;
    return "n" + std::string(buffer, end);
  }
  if (const auto* text = std::get_if<std::string>(&value)) return "s" + *text;
  if (const auto* b = std::get_if<bool>(&value)) return *b ? "b1" : "b0";
  if (const auto* gp = std::get_if<GeoPoint>(&value)) {
    char buf[64];
    auto* p = std::to_chars(buf, buf + 30, gp->lat).ptr;
    *p++ = ',';
    p = std::to_chars(p, buf + sizeof(buf), gp->lon).ptr;
    return "g" + std::string(buf, p);
  }
  if (const auto* sarr = std::get_if<std::vector<std::string>>(&value)) {
    std::string out = "S[";
    for (const auto& s : *sarr) {
      out += std::to_string(s.size()) + ":" + s + ";";
    }
    return out + "]";
  }
  if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&value)) {
    std::string out = "I[";
    for (std::int64_t x : *iarr) out += std::to_string(x) + ",";
    return out + "]";
  }
  return "";
}

void MetadataIndex::add_trigrams(Field& field, std::uint64_t label, const std::string& text) {
  if (text.size() < 3) return;
  const std::string low = to_lower_ascii(text);
  for (std::size_t i = 0; i + 3 <= low.size(); ++i) {
    const std::uint32_t tg = pack_trigram(static_cast<unsigned char>(low[i]),
                                          static_cast<unsigned char>(low[i + 1]),
                                          static_cast<unsigned char>(low[i + 2]));
    field.trigrams[tg].insert(label);
  }
}

void MetadataIndex::rebuild_trigrams(Field& field, const std::unordered_map<std::uint64_t, Fields>& rows,
                                     const std::string& field_name) {
  field.trigrams.clear();
  if (!field.trigram_enabled) return;
  for (const std::uint64_t label : field.labels) {
    const auto it = rows.find(label);
    if (it == rows.end()) continue;
    for (const auto& [name, val] : it->second) {
      if (name != field_name) continue;
      if (const auto* t = std::get_if<std::string>(&val)) {
        add_trigrams(field, label, *t);
      } else if (const auto* arr = std::get_if<std::vector<std::string>>(&val)) {
        for (const auto& s : *arr) add_trigrams(field, label, s);
      }
      break;
    }
  }
}

void MetadataIndex::index_value_locked(const std::string& name, std::uint64_t label, const MetaValue& value) {
  Field& field = fields_[name];
  if (trigram_fields_.contains(name)) field.trigram_enabled = true;

  if (const auto* arr = std::get_if<std::vector<std::string>>(&value)) {
    for (const auto& elem : *arr) {
      field.by_value["s" + elem].insert(label);
      auto& set = field.by_text[elem];
      const bool inserted_key = set.empty();
      set.insert(label);
      if (inserted_key) {
        field.icase_dirty = true;
        field.by_text_icase.clear();
      }
      if (field.trigram_enabled) add_trigrams(field, label, elem);
    }
  } else if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&value)) {
    for (std::int64_t x : *iarr) {
      field.by_value[key_of(MetaValue{x})].insert(label);
      field.by_number[static_cast<double>(x)].insert(label);
    }
  } else if (const auto* gp = std::get_if<GeoPoint>(&value)) {
    field.by_value[key_of(value)].insert(label);
    field.by_geo_lat[gp->lat].emplace_back(label, *gp);
  } else {
    field.by_value[key_of(value)].insert(label);
    if (const auto number = number_of(value); number && !std::isnan(*number)) {
      field.by_number[*number].insert(label);
    }
    if (const auto* text = std::get_if<std::string>(&value)) {
      auto& set = field.by_text[*text];
      const bool inserted_key = set.empty();
      set.insert(label);
      if (inserted_key) {
        field.icase_dirty = true;
        field.by_text_icase.clear();
      }
      if (field.trigram_enabled) add_trigrams(field, label, *text);
    }
  }
  field.labels.insert(label);
}

void MetadataIndex::unindex_value_locked(const std::string& name, std::uint64_t label, const MetaValue& value) {
  const auto f = fields_.find(name);
  if (f == fields_.end()) return;
  Field& field = f->second;

  auto erase_text = [&](const std::string& text) {
    if (const auto v = field.by_value.find("s" + text); v != field.by_value.end()) {
      v->second.erase(label);
      if (v->second.empty()) field.by_value.erase(v);
    }
    if (const auto t = field.by_text.find(text); t != field.by_text.end()) {
      t->second.erase(label);
      if (t->second.empty()) {
        field.by_text.erase(t);
        field.icase_dirty = true;
        field.by_text_icase.clear();
      }
    }
    if (field.trigram_enabled && text.size() >= 3) {
      const std::string low = to_lower_ascii(text);
      for (std::size_t i = 0; i + 3 <= low.size(); ++i) {
        const std::uint32_t tg = pack_trigram(static_cast<unsigned char>(low[i]),
                                              static_cast<unsigned char>(low[i + 1]),
                                              static_cast<unsigned char>(low[i + 2]));
        if (const auto tit = field.trigrams.find(tg); tit != field.trigrams.end()) {
          tit->second.erase(label);
          if (tit->second.empty()) field.trigrams.erase(tit);
        }
      }
    }
  };

  if (const auto* arr = std::get_if<std::vector<std::string>>(&value)) {
    for (const auto& elem : *arr) erase_text(elem);
  } else if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&value)) {
    for (std::int64_t x : *iarr) {
      if (const auto v = field.by_value.find(key_of(MetaValue{x})); v != field.by_value.end()) {
        v->second.erase(label);
        if (v->second.empty()) field.by_value.erase(v);
      }
      if (const auto n = field.by_number.find(static_cast<double>(x)); n != field.by_number.end()) {
        n->second.erase(label);
        if (n->second.empty()) field.by_number.erase(n);
      }
    }
  } else if (const auto* gp = std::get_if<GeoPoint>(&value)) {
    if (const auto v = field.by_value.find(key_of(value)); v != field.by_value.end()) {
      v->second.erase(label);
      if (v->second.empty()) field.by_value.erase(v);
    }
    if (const auto g = field.by_geo_lat.find(gp->lat); g != field.by_geo_lat.end()) {
      std::erase_if(g->second, [&](const auto& p) { return p.first == label; });
      if (g->second.empty()) field.by_geo_lat.erase(g);
    }
  } else if (const auto* text = std::get_if<std::string>(&value)) {
    erase_text(*text);
  } else {
    if (const auto v = field.by_value.find(key_of(value)); v != field.by_value.end()) {
      v->second.erase(label);
      if (v->second.empty()) field.by_value.erase(v);
    }
    if (const auto number = number_of(value); number && !std::isnan(*number)) {
      if (const auto n = field.by_number.find(*number); n != field.by_number.end()) {
        n->second.erase(label);
        if (n->second.empty()) field.by_number.erase(n);
      }
    }
  }
  field.labels.erase(label);
  if (field.labels.empty()) fields_.erase(f);
}

void MetadataIndex::remove_locked(std::uint64_t label) {
  const auto row = rows_.find(label);
  if (row == rows_.end()) return;
  for (const auto& [name, value] : row->second) {
    unindex_value_locked(name, label, value);
  }
  rows_.erase(row);
}

void MetadataIndex::set(std::uint64_t label, const Fields& fields) {
  Fields unique;
  for (const auto& [name, value] : fields) {
    validate_field_value(name, value);
    const auto same = std::find_if(unique.begin(), unique.end(), [&](const auto& f) { return f.first == name; });
    if (same != unique.end()) {
      same->second = value;
    } else {
      unique.emplace_back(name, value);
    }
  }
  if (unique.size() > kMaxFields) throw std::invalid_argument("a label may have at most 4096 metadata fields");
  std::unique_lock lock(lock_);
  remove_locked(label);
  if (unique.empty()) return;
  for (const auto& [name, value] : unique) {
    index_value_locked(name, label, value);
  }
  rows_.emplace(label, std::move(unique));
}

void MetadataIndex::patch(std::uint64_t label, const Fields& updates, const std::vector<std::string>& unset) {
  for (const auto& [name, value] : updates) {
    validate_field_value(name, value);
  }
  std::unique_lock lock(lock_);
  Fields merged;
  if (const auto it = rows_.find(label); it != rows_.end()) merged = it->second;
  if (!unset.empty()) {
    std::unordered_set<std::string> drop(unset.begin(), unset.end());
    std::erase_if(merged, [&](const auto& kv) { return drop.contains(kv.first); });
  }
  for (const auto& [name, value] : updates) {
    const auto same = std::find_if(merged.begin(), merged.end(), [&](const auto& f) { return f.first == name; });
    if (same != merged.end()) {
      same->second = value;
    } else {
      merged.emplace_back(name, value);
    }
  }
  if (merged.size() > kMaxFields) throw std::invalid_argument("a label may have at most 4096 metadata fields");
  remove_locked(label);
  if (merged.empty()) return;
  for (const auto& [name, value] : merged) {
    index_value_locked(name, label, value);
  }
  rows_.emplace(label, std::move(merged));
}

void MetadataIndex::enable_trigram_index(const std::string& field_name) {
  std::unique_lock lock(lock_);
  trigram_fields_.insert(field_name);
  if (const auto it = fields_.find(field_name); it != fields_.end()) {
    if (!it->second.trigram_enabled) {
      it->second.trigram_enabled = true;
      rebuild_trigrams(it->second, rows_, field_name);
    }
  }
}

bool MetadataIndex::has_trigram_index(const std::string& field_name) const {
  std::shared_lock lock(lock_);
  return trigram_fields_.contains(field_name);
}

void MetadataIndex::ensure_icase_index(const Field& field) {
  std::lock_guard guard(*field.icase_lock);
  if (!field.icase_dirty) return;
  field.by_text_icase.clear();
  for (const auto& [text, labels] : field.by_text) {
    field.by_text_icase[to_lower_ascii(text)].push_back(&labels);
  }
  field.icase_dirty = false;
}

bool MetadataIndex::remove(std::uint64_t label) {
  std::unique_lock lock(lock_);
  if (!rows_.contains(label)) return false;
  remove_locked(label);
  return true;
}

std::vector<std::uint64_t> MetadataIndex::all_labels_locked() const {
  std::vector<std::uint64_t> all;
  all.reserve(rows_.size());
  for (const auto& [label, fields] : rows_) all.push_back(label);
  std::sort(all.begin(), all.end());
  return all;
}

std::vector<std::uint64_t> MetadataIndex::select_one(const MetaCondition& c) const {
  if (c.missing) {
    const auto f = fields_.find(c.field);
    if (f == fields_.end()) return c.negate ? std::vector<std::uint64_t>{} : all_labels_locked();
    const Field& field = f->second;
    if (c.negate) return sorted(field.labels);
    std::vector<std::uint64_t> out;
    out.reserve(rows_.size() - std::min(rows_.size(), field.labels.size()));
    for (const auto& [label, _] : rows_) {
      if (!field.labels.contains(label)) out.push_back(label);
    }
    std::sort(out.begin(), out.end());
    return out;
  }
  const auto f = fields_.find(c.field);
  if (f == fields_.end()) return {};
  const Field& field = f->second;
  const bool ranged = c.min.has_value() || c.max.has_value();
  const bool has_geo = c.geo_center.has_value() && c.geo_radius_m.has_value();
  const bool has_arr = !c.contains_any.empty() || !c.contains_all.empty();
  const auto in_range = [&](double x) {
    if (c.min && (c.min_exclusive ? !(x > *c.min) : !(x >= *c.min))) return false;
    if (c.max && (c.max_exclusive ? !(x < *c.max) : !(x <= *c.max))) return false;
    return true;
  };

  std::unordered_set<std::uint64_t> matching;

  if (has_geo && !has_arr && !ranged && c.any_of.empty() && !c.prefix && !c.contains) {
    const GeoPoint center = *c.geo_center;
    const double radius = std::max(0.0, *c.geo_radius_m);
    const double dlat_deg = (radius / kEarthRadiusM) * (180.0 / kPi) + 1e-6;
    const double min_lat = std::max(-90.0, center.lat - dlat_deg);
    const double max_lat = std::min(90.0, center.lat + dlat_deg);
    for (auto it = field.by_geo_lat.lower_bound(min_lat);
         it != field.by_geo_lat.end() && it->first <= max_lat; ++it) {
      for (const auto& [label, gp] : it->second) {
        if (haversine_meters(gp, center) <= radius) matching.insert(label);
      }
    }
  } else if (has_arr && !has_geo && !ranged && c.any_of.empty() && !c.prefix && !c.contains && !c.case_insensitive) {
    // Pure inverted-index path for array $contains_any and $contains_all.
    bool init = false;
    if (!c.contains_any.empty()) {
      for (const MetaValue& cand : c.contains_any) {
        if (const auto v = field.by_value.find(key_of(cand)); v != field.by_value.end()) {
          matching.insert(v->second.begin(), v->second.end());
        }
      }
      init = true;
    }
    if (!c.contains_all.empty()) {
      // Intersect smallest posting lists first.
      std::vector<const std::unordered_set<std::uint64_t>*> sets;
      sets.reserve(c.contains_all.size());
      for (const MetaValue& cand : c.contains_all) {
        const auto v = field.by_value.find(key_of(cand));
        if (v == field.by_value.end()) {
          matching.clear();
          init = true;
          sets.clear();
          break;
        }
        sets.push_back(&v->second);
      }
      if (!sets.empty()) {
        std::sort(sets.begin(), sets.end(), [](const auto* a, const auto* b) { return a->size() < b->size(); });
        if (!init) {
          for (std::uint64_t lbl : *sets[0]) {
            bool ok = true;
            for (std::size_t i = 1; i < sets.size(); ++i) {
              if (!sets[i]->contains(lbl)) {
                ok = false;
                break;
              }
            }
            if (ok) matching.insert(lbl);
          }
        } else {
          std::erase_if(matching, [&](std::uint64_t lbl) {
            for (const auto* s : sets) {
              if (!s->contains(lbl)) return true;
            }
            return false;
          });
        }
      }
    }
  } else if (c.contains.has_value() && !c.prefix && !ranged && !has_geo && !has_arr && c.any_of.empty() &&
             field.trigram_enabled && c.contains->size() >= 3) {
    // Sublinear trigram intersection + exact verification on candidate rows.
    const std::string low = to_lower_ascii(*c.contains);
    std::vector<const std::unordered_set<std::uint64_t>*> postings;
    bool empty_hit = false;
    for (std::size_t i = 0; i + 3 <= low.size(); ++i) {
      const std::uint32_t tg = pack_trigram(static_cast<unsigned char>(low[i]),
                                            static_cast<unsigned char>(low[i + 1]),
                                            static_cast<unsigned char>(low[i + 2]));
      const auto it = field.trigrams.find(tg);
      if (it == field.trigrams.end()) {
        empty_hit = true;
        break;
      }
      postings.push_back(&it->second);
    }
    if (!empty_hit && !postings.empty()) {
      std::sort(postings.begin(), postings.end(), [](const auto* a, const auto* b) { return a->size() < b->size(); });
      MetaCondition positive = c;
      positive.negate = false;
      for (const std::uint64_t label : *postings[0]) {
        bool in_all = true;
        for (std::size_t i = 1; i < postings.size(); ++i) {
          if (!postings[i]->contains(label)) {
            in_all = false;
            break;
          }
        }
        if (!in_all) continue;
        const auto row = rows_.find(label);
        if (row == rows_.end()) continue;
        for (const auto& [name, val] : row->second) {
          if (name == c.field) {
            if (matches_condition_value(val, positive, number_of, key_of)) matching.insert(label);
            break;
          }
        }
      }
    }
  } else if ((c.prefix.has_value() || c.contains.has_value()) && !ranged && !has_geo && !has_arr && c.any_of.empty()) {
    if (!c.case_insensitive) {
      auto it = c.prefix ? field.by_text.lower_bound(*c.prefix) : field.by_text.begin();
      for (; it != field.by_text.end(); ++it) {
        if (c.prefix && !text_starts_with(it->first, *c.prefix, false)) break;
        if (c.contains && it->first.find(*c.contains) == std::string::npos) continue;
        matching.insert(it->second.begin(), it->second.end());
      }
    } else {
      ensure_icase_index(field);
      const std::optional<std::string> lp = c.prefix ? std::optional<std::string>(to_lower_ascii(*c.prefix)) : std::nullopt;
      const std::optional<std::string> lc = c.contains ? std::optional<std::string>(to_lower_ascii(*c.contains)) : std::nullopt;
      auto it = lp ? field.by_text_icase.lower_bound(*lp) : field.by_text_icase.begin();
      for (; it != field.by_text_icase.end(); ++it) {
        if (lp && !text_starts_with(it->first, *lp, false)) break;
        if (lc && it->first.find(*lc) == std::string::npos) continue;
        for (const auto* set_ptr : it->second) matching.insert(set_ptr->begin(), set_ptr->end());
      }
    }
  } else if (c.case_insensitive && !ranged && !has_geo && !has_arr && !c.any_of.empty() && !c.prefix && !c.contains) {
    ensure_icase_index(field);
    for (const MetaValue& cand : c.any_of) {
      if (const auto* ct = std::get_if<std::string>(&cand)) {
        if (const auto it = field.by_text_icase.find(to_lower_ascii(*ct)); it != field.by_text_icase.end()) {
          for (const auto* set_ptr : it->second) matching.insert(set_ptr->begin(), set_ptr->end());
        }
      } else if (const auto v = field.by_value.find(key_of(cand)); v != field.by_value.end()) {
        matching.insert(v->second.begin(), v->second.end());
      }
    }
  } else if (has_geo || has_arr || c.prefix.has_value() || c.contains.has_value() ||
             (c.case_insensitive && !c.any_of.empty())) {
    for (const std::uint64_t label : field.labels) {
      const auto row = rows_.find(label);
      if (row == rows_.end()) continue;
      for (const auto& [name, val] : row->second) {
        if (name == c.field) {
          if (matches_condition_value(val, c, number_of, key_of)) matching.insert(label);
          break;
        }
      }
    }
    return sorted(matching);
  } else if (!c.any_of.empty()) {
    for (const MetaValue& value : c.any_of) {
      if (ranged) {
        const auto number = number_of(value);
        if (!number || !in_range(*number)) continue;
      }
      if (const auto v = field.by_value.find(key_of(value)); v != field.by_value.end()) {
        matching.insert(v->second.begin(), v->second.end());
      }
    }
  } else if (ranged) {
    auto it = c.min ? field.by_number.lower_bound(*c.min) : field.by_number.begin();
    for (; it != field.by_number.end(); ++it) {
      if (c.max && (c.max_exclusive ? it->first >= *c.max : it->first > *c.max)) break;
      if (in_range(it->first)) matching.insert(it->second.begin(), it->second.end());
    }
  } else {
    matching = field.labels;
  }

  if (!c.negate) return sorted(matching);
  std::vector<std::uint64_t> out;
  out.reserve(field.labels.size() - std::min(field.labels.size(), matching.size()));
  for (const std::uint64_t label : field.labels) {
    if (!matching.contains(label)) out.push_back(label);
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<std::uint64_t> MetadataIndex::select_locked(const std::vector<MetaCondition>& conditions) const {
  if (conditions.empty()) return all_labels_locked();
  const auto estimate = [&](const MetaCondition& c) -> std::size_t {
    if (c.missing) {
      const auto f = fields_.find(c.field);
      const std::size_t present = f == fields_.end() ? 0 : f->second.labels.size();
      return c.negate ? present : (rows_.size() - std::min(rows_.size(), present));
    }
    const auto f = fields_.find(c.field);
    if (f == fields_.end()) return 0;
    const Field& field = f->second;
    if (!c.any_of.empty() && !c.negate && !c.case_insensitive && !c.prefix && !c.contains && !c.geo_center &&
        c.contains_any.empty() && c.contains_all.empty()) {
      std::size_t total = 0;
      for (const MetaValue& value : c.any_of) {
        if (const auto v = field.by_value.find(key_of(value)); v != field.by_value.end()) total += v->second.size();
      }
      return total;
    }
    return field.labels.size();
  };

  std::vector<std::pair<std::size_t, std::size_t>> order;
  order.reserve(conditions.size());
  for (std::size_t i = 0; i < conditions.size(); ++i) {
    const std::size_t est = estimate(conditions[i]);
    if (est == 0) return {};
    order.emplace_back(est, i);
  }
  std::sort(order.begin(), order.end());

  std::vector<std::uint64_t> result = select_one(conditions[order[0].second]);
  std::vector<std::uint64_t> next;
  for (std::size_t i = 1; i < order.size() && !result.empty(); ++i) {
    const MetaCondition& c = conditions[order[i].second];
    if (result.size() * 4 < order[i].first) {
      next.clear();
      next.reserve(result.size());
      for (const std::uint64_t label : result) {
        const auto row = rows_.find(label);
        if (row == rows_.end()) continue;
        bool found = false;
        for (const auto& [name, val] : row->second) {
          if (name == c.field) {
            found = true;
            if (!c.missing && matches_condition_value(val, c, number_of, key_of)) next.push_back(label);
            if (c.missing && c.negate) next.push_back(label);
            break;
          }
        }
        if (!found && c.missing && !c.negate) next.push_back(label);
      }
      result.swap(next);
    } else {
      const auto part = select_one(c);
      next.clear();
      std::set_intersection(result.begin(), result.end(), part.begin(), part.end(), std::back_inserter(next));
      result.swap(next);
    }
  }
  return result;
}

std::vector<std::uint64_t> MetadataIndex::eval_expr_locked(const MetaExpr& expr) const {
  switch (expr.op) {
    case MetaExpr::Op::Condition:
      return select_one(expr.condition);
    case MetaExpr::Op::And: {
      if (expr.children.empty()) return all_labels_locked();
      bool all_leaves = true;
      for (const auto& ch : expr.children) {
        if (ch.op != MetaExpr::Op::Condition) {
          all_leaves = false;
          break;
        }
      }
      if (all_leaves) {
        std::vector<MetaCondition> leaves;
        leaves.reserve(expr.children.size());
        for (const auto& ch : expr.children) leaves.push_back(ch.condition);
        return select_locked(leaves);
      }
      std::vector<std::uint64_t> acc = eval_expr_locked(expr.children[0]);
      std::vector<std::uint64_t> next;
      for (std::size_t i = 1; i < expr.children.size() && !acc.empty(); ++i) {
        const auto part = eval_expr_locked(expr.children[i]);
        next.clear();
        std::set_intersection(acc.begin(), acc.end(), part.begin(), part.end(), std::back_inserter(next));
        acc.swap(next);
      }
      return acc;
    }
    case MetaExpr::Op::Or: {
      std::vector<std::uint64_t> acc;
      std::vector<std::uint64_t> merged;
      for (const auto& ch : expr.children) {
        const auto part = eval_expr_locked(ch);
        if (part.empty()) continue;
        if (acc.empty()) {
          acc = part;
        } else {
          merged.clear();
          std::set_union(acc.begin(), acc.end(), part.begin(), part.end(), std::back_inserter(merged));
          acc.swap(merged);
        }
      }
      return acc;
    }
    case MetaExpr::Op::Not: {
      const auto all = all_labels_locked();
      if (expr.children.empty()) return all;
      const auto drop = eval_expr_locked(expr.children[0]);
      std::vector<std::uint64_t> out;
      std::set_difference(all.begin(), all.end(), drop.begin(), drop.end(), std::back_inserter(out));
      return out;
    }
  }
  return {};
}

std::vector<std::uint64_t> MetadataIndex::select(const std::vector<MetaCondition>& conditions) const {
  std::shared_lock lock(lock_);
  return select_locked(conditions);
}

std::vector<std::uint64_t> MetadataIndex::select_expr(const MetaExpr& expr) const {
  std::shared_lock lock(lock_);
  return eval_expr_locked(expr);
}

std::size_t MetadataIndex::count(const std::vector<MetaCondition>& conditions) const {
  std::shared_lock lock(lock_);
  if (conditions.empty()) return rows_.size();
  return select_locked(conditions).size();
}

std::size_t MetadataIndex::count_expr(const MetaExpr& expr) const {
  std::shared_lock lock(lock_);
  return eval_expr_locked(expr).size();
}

std::vector<std::pair<MetaValue, std::size_t>> MetadataIndex::facets_over_locked(
    const std::string& field, const std::vector<std::uint64_t>& labels, std::size_t limit) const {
  std::unordered_map<std::string, std::pair<MetaValue, std::size_t>> counts;
  auto bump = [&](const MetaValue& v) {
    const std::string k = key_of(v);
    auto it = counts.find(k);
    if (it == counts.end()) {
      counts.emplace(k, std::pair<MetaValue, std::size_t>{v, 1});
    } else {
      ++it->second.second;
    }
  };
  for (const std::uint64_t label : labels) {
    const auto row = rows_.find(label);
    if (row == rows_.end()) continue;
    for (const auto& [name, val] : row->second) {
      if (name == field) {
        if (const auto* sarr = std::get_if<std::vector<std::string>>(&val)) {
          std::unordered_set<std::string> seen(sarr->begin(), sarr->end());
          for (const auto& s : seen) bump(MetaValue{s});
        } else if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&val)) {
          std::unordered_set<std::int64_t> seen(iarr->begin(), iarr->end());
          for (std::int64_t x : seen) bump(MetaValue{x});
        } else {
          bump(val);
        }
        break;
      }
    }
  }
  std::vector<std::pair<std::string, std::pair<MetaValue, std::size_t>>> ordered(counts.begin(), counts.end());
  std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
    if (a.second.second != b.second.second) return a.second.second > b.second.second;
    return a.first < b.first;
  });
  if (limit > 0 && ordered.size() > limit) ordered.resize(limit);
  std::vector<std::pair<MetaValue, std::size_t>> out;
  out.reserve(ordered.size());
  for (auto& [k, vc] : ordered) out.push_back(std::move(vc));
  return out;
}

MetaNumericStats MetadataIndex::stats_over_locked(const std::string& field,
                                                  const std::vector<std::uint64_t>& labels) const {
  MetaNumericStats s;
  double lo = std::numeric_limits<double>::infinity();
  double hi = -std::numeric_limits<double>::infinity();
  for (const std::uint64_t label : labels) {
    const auto row = rows_.find(label);
    if (row == rows_.end()) continue;
    for (const auto& [name, val] : row->second) {
      if (name == field) {
        if (const auto num = number_of(val); num && !std::isnan(*num)) {
          ++s.count;
          lo = std::min(lo, *num);
          hi = std::max(hi, *num);
          s.sum += *num;
        }
        break;
      }
    }
  }
  if (s.count > 0) {
    s.min = lo;
    s.max = hi;
    s.avg = s.sum / static_cast<double>(s.count);
  }
  return s;
}

std::vector<std::pair<MetaValue, std::size_t>> MetadataIndex::facets(const std::string& field,
                                                                     const std::vector<MetaCondition>& conditions,
                                                                     std::size_t limit) const {
  std::shared_lock lock(lock_);
  return facets_over_locked(field, select_locked(conditions), limit);
}

std::vector<std::pair<MetaValue, std::size_t>> MetadataIndex::facets_expr(const std::string& field, const MetaExpr& expr,
                                                                          std::size_t limit) const {
  std::shared_lock lock(lock_);
  return facets_over_locked(field, eval_expr_locked(expr), limit);
}

MetaNumericStats MetadataIndex::stats(const std::string& field, const std::vector<MetaCondition>& conditions) const {
  std::shared_lock lock(lock_);
  return stats_over_locked(field, select_locked(conditions));
}

MetaNumericStats MetadataIndex::stats_expr(const std::string& field, const MetaExpr& expr) const {
  std::shared_lock lock(lock_);
  return stats_over_locked(field, eval_expr_locked(expr));
}

MetadataIndex::Fields MetadataIndex::get(std::uint64_t label) const {
  std::shared_lock lock(lock_);
  const auto row = rows_.find(label);
  return row == rows_.end() ? Fields{} : row->second;
}

std::size_t MetadataIndex::size() const {
  std::shared_lock lock(lock_);
  return rows_.size();
}

bool MetadataIndex::contains(std::uint64_t label) const {
  std::shared_lock lock(lock_);
  return rows_.contains(label);
}

void MetadataIndex::save(const std::string& path) const {
  std::shared_lock lock(lock_);
  bool needs_v2 = !trigram_fields_.empty();
  if (!needs_v2) {
    for (const auto& [label, fields] : rows_) {
      for (const auto& [name, value] : fields) {
        if (std::holds_alternative<std::vector<std::string>>(value) ||
            std::holds_alternative<std::vector<std::int64_t>>(value) ||
            std::holds_alternative<GeoPoint>(value)) {
          needs_v2 = true;
          break;
        }
      }
      if (needs_v2) break;
    }
  }

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot open " + path + " for writing");
  out.write(kMagic, sizeof(kMagic));
  write_pod(out, needs_v2 ? kVersion2 : kVersion1);
  write_pod(out, static_cast<std::uint64_t>(rows_.size()));
  for (const auto& [label, fields] : rows_) {
    write_pod(out, label);
    write_pod(out, static_cast<std::uint32_t>(fields.size()));
    for (const auto& [name, value] : fields) {
      write_string(out, name);
      if (const auto* i = std::get_if<std::int64_t>(&value)) {
        write_pod(out, Type::Integer);
        write_pod(out, *i);
      } else if (const auto* d = std::get_if<double>(&value)) {
        write_pod(out, Type::Decimal);
        write_pod(out, *d);
      } else if (const auto* text = std::get_if<std::string>(&value)) {
        write_pod(out, Type::Text);
        write_string(out, *text);
      } else if (const auto* b = std::get_if<bool>(&value)) {
        write_pod(out, Type::Boolean);
        write_pod(out, static_cast<std::uint8_t>(*b ? 1 : 0));
      } else if (const auto* sarr = std::get_if<std::vector<std::string>>(&value)) {
        write_pod(out, Type::TextArray);
        write_pod(out, static_cast<std::uint32_t>(sarr->size()));
        for (const auto& elem : *sarr) write_string(out, elem);
      } else if (const auto* iarr = std::get_if<std::vector<std::int64_t>>(&value)) {
        write_pod(out, Type::IntArray);
        write_pod(out, static_cast<std::uint32_t>(iarr->size()));
        for (std::int64_t elem : *iarr) write_pod(out, elem);
      } else if (const auto* gp = std::get_if<GeoPoint>(&value)) {
        write_pod(out, Type::Geo);
        write_pod(out, gp->lat);
        write_pod(out, gp->lon);
      }
    }
  }
  if (needs_v2) {
    write_pod(out, static_cast<std::uint32_t>(trigram_fields_.size()));
    for (const auto& tf : trigram_fields_) write_string(out, tf);
  }
  out.flush();
  if (!out) throw std::runtime_error("failed to write " + path);
}

MetadataIndex MetadataIndex::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  char magic[sizeof(kMagic)];
  if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error(path + " is not an Epzero metadata file");
  }
  const auto version = read_pod<std::uint32_t>(in);
  if (version != kVersion1 && version != kVersion2) {
    throw std::runtime_error(path + ": unsupported metadata version");
  }
  const auto rows = read_pod<std::uint64_t>(in);
  if (rows > std::filesystem::file_size(path) / 12) throw std::runtime_error(path + ": corrupt metadata header");
  MetadataIndex index;
  for (std::uint64_t r = 0; r < rows; ++r) {
    const auto label = read_pod<std::uint64_t>(in);
    const auto count = read_pod<std::uint32_t>(in);
    if (count > kMaxFields) throw std::runtime_error(path + ": corrupt metadata row");
    Fields fields;
    fields.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
      std::string name = read_string(in, kMaxName);
      const auto t = static_cast<Type>(read_pod<std::uint8_t>(in));
      switch (t) {
        case Type::Integer: fields.emplace_back(std::move(name), read_pod<std::int64_t>(in)); break;
        case Type::Decimal: fields.emplace_back(std::move(name), read_pod<double>(in)); break;
        case Type::Text: fields.emplace_back(std::move(name), read_string(in, kMaxText)); break;
        case Type::Boolean: fields.emplace_back(std::move(name), read_pod<std::uint8_t>(in) != 0); break;
        case Type::TextArray: {
          if (version < kVersion2) throw std::runtime_error(path + ": unexpected v2 type in v1 file");
          const auto len = read_pod<std::uint32_t>(in);
          if (len > kMaxArrayLen) throw std::runtime_error(path + ": corrupt metadata array");
          std::vector<std::string> arr;
          arr.reserve(len);
          for (std::uint32_t j = 0; j < len; ++j) arr.push_back(read_string(in, kMaxText));
          fields.emplace_back(std::move(name), std::move(arr));
          break;
        }
        case Type::IntArray: {
          if (version < kVersion2) throw std::runtime_error(path + ": unexpected v2 type in v1 file");
          const auto len = read_pod<std::uint32_t>(in);
          if (len > kMaxArrayLen) throw std::runtime_error(path + ": corrupt metadata array");
          std::vector<std::int64_t> arr(len);
          for (std::uint32_t j = 0; j < len; ++j) arr[j] = read_pod<std::int64_t>(in);
          fields.emplace_back(std::move(name), std::move(arr));
          break;
        }
        case Type::Geo: {
          if (version < kVersion2) throw std::runtime_error(path + ": unexpected v2 type in v1 file");
          GeoPoint gp;
          gp.lat = read_pod<double>(in);
          gp.lon = read_pod<double>(in);
          fields.emplace_back(std::move(name), gp);
          break;
        }
        default: throw std::runtime_error(path + ": corrupt metadata value");
      }
    }
    if (index.rows_.contains(label)) throw std::runtime_error(path + ": a label is listed twice");
    index.set(label, fields);
  }
  if (version >= kVersion2) {
    const auto n_tg = read_pod<std::uint32_t>(in);
    if (n_tg > kMaxFields) throw std::runtime_error(path + ": corrupt trigram field header");
    for (std::uint32_t i = 0; i < n_tg; ++i) {
      index.enable_trigram_index(read_string(in, kMaxName));
    }
  }
  return index;
}

}  // namespace epzero
