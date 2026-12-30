#include "epzero/text.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

#include "porter.h"

namespace epzero {

namespace {

// Version 2 adds the stemmer after b; version 1 files (and the Oryx ones from before the rename) were
// written without stemming, and load with Stemmer::None so their terms still match.
// Optional trailing footer `EPZPOS1\0` stores positional postings for exact phrase queries while
// keeping header magic v1/v2 backward-compatible with older readers.
constexpr char kMagic[8] = {'E', 'P', 'Z', 'R', 'T', 'X', 'T', '2'};
constexpr char kMagicV1[8] = {'E', 'P', 'Z', 'R', 'T', 'X', 'T', '1'};
constexpr char kLegacyMagic[8] = {'O', 'R', 'Y', 'X', 'T', 'X', 'T', '1'};
constexpr char kPosFooter[8] = {'E', 'P', 'Z', 'P', 'O', 'S', '1', '\0'};

bool ascii_word(unsigned char c) noexcept {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_ascii_str(std::string_view s) noexcept {
  for (const char ch : s) {
    if (static_cast<unsigned char>(ch) >= 0x80) return false;
  }
  return true;
}

// Decodes one UTF-8 codepoint starting at `pos`, advancing `pos`. Invalid bytes advance by 1 and return 0xFFFD.
std::uint32_t next_utf8(std::string_view text, std::size_t& pos) noexcept {
  const auto b0 = static_cast<unsigned char>(text[pos]);
  if (b0 < 0x80) {
    ++pos;
    return b0;
  }
  if ((b0 & 0xE0u) == 0xC0u && pos + 1 < text.size()) {
    const auto b1 = static_cast<unsigned char>(text[pos + 1]);
    if ((b1 & 0xC0u) == 0x80u) {
      const std::uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
      if (cp >= 0x80u) {
        pos += 2;
        return cp;
      }
    }
  } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < text.size()) {
    const auto b1 = static_cast<unsigned char>(text[pos + 1]);
    const auto b2 = static_cast<unsigned char>(text[pos + 2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      const std::uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
      if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
        pos += 3;
        return cp;
      }
    }
  } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < text.size()) {
    const auto b1 = static_cast<unsigned char>(text[pos + 1]);
    const auto b2 = static_cast<unsigned char>(text[pos + 2]);
    const auto b3 = static_cast<unsigned char>(text[pos + 3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
      const std::uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
      if (cp >= 0x10000u && cp <= 0x10FFFFu) {
        pos += 4;
        return cp;
      }
    }
  }
  ++pos;
  return 0xFFFDu;
}

void append_utf8(std::string& out, std::uint32_t cp) {
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp < 0x10000u) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

bool is_cjk(std::uint32_t cp) noexcept {
  return (cp >= 0x3040u && cp <= 0x30FFu) ||   // Hiragana + Katakana
         (cp >= 0x3400u && cp <= 0x4DBFu) ||   // CJK Extension A
         (cp >= 0x4E00u && cp <= 0x9FFFu) ||   // CJK Unified Ideographs
         (cp >= 0xAC00u && cp <= 0xD7AFu) ||   // Hangul Syllables
         (cp >= 0xF900u && cp <= 0xFAFFu) ||   // CJK Compatibility Ideographs
         (cp >= 0x20000u && cp <= 0x2A6DFu);   // CJK Extension B
}

bool is_unicode_separator(std::uint32_t cp) noexcept {
  if (cp == 0x00A0u || cp == 0x3000u || cp == 0xFFFDu) return true;
  if (cp >= 0x2000u && cp <= 0x206Fu) return true;   // general punctuation, smart quotes, dashes, spaces
  if (cp >= 0x3001u && cp <= 0x303Fu) return true;   // CJK symbols & punctuation (、。「」 etc.)
  if (cp >= 0xFF01u && cp <= 0xFF0Fu) return true;   // fullwidth ASCII punctuation
  if (cp >= 0xFF1Au && cp <= 0xFF20u) return true;
  if (cp >= 0xFF3Bu && cp <= 0xFF40u) return true;
  if (cp >= 0xFF5Bu && cp <= 0xFF65u) return true;
  return false;
}

std::uint32_t fold_lower(std::uint32_t cp) noexcept {
  if (cp >= 'A' && cp <= 'Z') return cp - 'A' + 'a';
  if (cp >= 0x00C0u && cp <= 0x00DEu && cp != 0x00D7u) return cp + 0x20u;  // Latin-1 uppercase
  if (cp >= 0x0410u && cp <= 0x042Fu) return cp + 0x20u;                   // Cyrillic uppercase
  return cp;
}

// Bounded Optimal String Alignment (Damerau-Levenshtein) distance over UTF-8 bytes/chars.
// Returns max_edits + 1 if distance exceeds max_edits.
std::size_t bounded_edit_distance(std::string_view a, std::string_view b, std::size_t max_edits) noexcept {
  const std::size_t n = a.size();
  const std::size_t m = b.size();
  if (n > m ? (n - m > max_edits) : (m - n > max_edits)) return max_edits + 1;
  if (n == 0) return m;
  if (m == 0) return n;
  if (n > 64 || m > 64) return max_edits + 1;
  std::uint8_t prev2[65];
  std::uint8_t prev1[65];
  std::uint8_t curr[65];
  for (std::size_t j = 0; j <= m; ++j) prev1[j] = static_cast<std::uint8_t>(j);
  for (std::size_t i = 1; i <= n; ++i) {
    curr[0] = static_cast<std::uint8_t>(i);
    std::uint8_t row_min = curr[0];
    for (std::size_t j = 1; j <= m; ++j) {
      const std::uint8_t cost = (a[i - 1] == b[j - 1]) ? 0u : 1u;
      std::uint8_t v = static_cast<std::uint8_t>(std::min({prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost}));
      if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
        v = std::min<std::uint8_t>(v, static_cast<std::uint8_t>(prev2[j - 2] + 1));
      }
      curr[j] = v;
      if (v < row_min) row_min = v;
    }
    if (row_min > max_edits) return max_edits + 1;
    std::memcpy(prev2, prev1, m + 1);
    std::memcpy(prev1, curr, m + 1);
  }
  return prev1[m];
}

struct ParsedQuery {
  std::vector<std::vector<std::string>> phrases;       // stemmed token sequences inside "..."
  std::vector<std::string> exact_terms;                // stemmed exact terms (including phrase terms)
  std::vector<std::string> prefixes;                   // lowercased prefixes from term*
  std::vector<std::pair<std::string, std::size_t>> fuzzy_terms;  // (stemmed term, max_edits)
};

template <typename T>
void put(std::ofstream& out, const T& value) {
  out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T get(std::ifstream& in) {
  T value{};
  if (!in.read(reinterpret_cast<char*>(&value), sizeof(T))) throw std::runtime_error("text index file is truncated");
  return value;
}

}  // namespace

std::vector<std::string> TextIndex::tokenize(std::string_view text) {
  std::vector<std::string> tokens;
  std::string current;
  std::vector<std::uint32_t> cjk_run;

  auto flush_word = [&]() {
    if (!current.empty()) {
      tokens.push_back(std::move(current));
      current.clear();
    }
  };
  auto flush_cjk = [&]() {
    if (cjk_run.empty()) return;
    if (cjk_run.size() == 1) {
      std::string tok;
      append_utf8(tok, cjk_run[0]);
      tokens.push_back(std::move(tok));
    } else {
      for (std::size_t i = 0; i + 1 < cjk_run.size(); ++i) {
        std::string tok;
        append_utf8(tok, cjk_run[i]);
        append_utf8(tok, cjk_run[i + 1]);
        tokens.push_back(std::move(tok));
      }
    }
    cjk_run.clear();
  };

  std::size_t pos = 0;
  while (pos < text.size()) {
    const auto b = static_cast<unsigned char>(text[pos]);
    if (b < 0x80u) {
      ++pos;
      if (ascii_word(b)) {
        flush_cjk();
        current.push_back(b >= 'A' && b <= 'Z' ? static_cast<char>(b - 'A' + 'a') : static_cast<char>(b));
      } else {
        flush_word();
        flush_cjk();
      }
      continue;
    }
    const std::uint32_t cp = next_utf8(text, pos);
    if (is_cjk(cp)) {
      flush_word();
      cjk_run.push_back(cp);
    } else if (is_unicode_separator(cp)) {
      flush_word();
      flush_cjk();
    } else {
      flush_cjk();
      append_utf8(current, fold_lower(cp));
    }
  }
  flush_word();
  flush_cjk();
  return tokens;
}

std::vector<std::string> TextIndex::terms(std::string_view text) const {
  auto words = tokenize(text);
  if (options_.stemmer == Stemmer::Porter) {
    thread_local porter::Stemmer stemmer;
    for (auto& w : words) {
      if (is_ascii_str(w)) w = stemmer.stem(w);
    }
  }
  return words;
}

TextIndex::TextIndex(TextIndex&& other) noexcept {
  std::unique_lock lock(other.lock_);
  options_ = other.options_;
  term_ids_ = std::move(other.term_ids_);
  postings_ = std::move(other.postings_);
  live_df_ = std::move(other.live_df_);
  docs_ = std::move(other.docs_);
  slot_of_ = std::move(other.slot_of_);
  live_ = other.live_;
  total_length_ = other.total_length_;
}

TextIndex& TextIndex::operator=(TextIndex&& other) noexcept {
  if (this != &other) {
    std::scoped_lock lock(lock_, other.lock_);
    options_ = other.options_;
    term_ids_ = std::move(other.term_ids_);
    postings_ = std::move(other.postings_);
    live_df_ = std::move(other.live_df_);
    docs_ = std::move(other.docs_);
    slot_of_ = std::move(other.slot_of_);
    live_ = other.live_;
    total_length_ = other.total_length_;
  }
  return *this;
}

void TextIndex::add(std::uint64_t label, std::string_view text) {
  const auto tokens = terms(text);
  std::unordered_map<std::string_view, std::vector<std::uint32_t>> pos_map;
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    pos_map[tokens[i]].push_back(static_cast<std::uint32_t>(i));
  }

  std::unique_lock lock(lock_);
  remove_locked(label);
  // Postings of removed documents are skipped at query time; once they are the majority, drop them.
  if (docs_.size() >= 1024 && docs_.size() > 2 * live_) {
    auto replacement = compacted_locked();
    replace_storage(replacement);
  }

  const auto slot = static_cast<std::uint32_t>(docs_.size());
  Doc doc{label, static_cast<std::uint32_t>(tokens.size()), true, {}};
  doc.terms.reserve(pos_map.size());
  for (auto& [term, positions] : pos_map) {
    auto [it, inserted] = term_ids_.try_emplace(std::string(term), static_cast<std::uint32_t>(postings_.size()));
    if (inserted) {
      postings_.emplace_back();
      live_df_.push_back(0);
    }
    const auto tf = static_cast<std::uint32_t>(positions.size());
    postings_[it->second].push_back({slot, tf, std::move(positions)});
    ++live_df_[it->second];
    doc.terms.push_back(it->second);
  }
  docs_.push_back(std::move(doc));
  slot_of_[label] = slot;
  ++live_;
  total_length_ += tokens.size();
}

void TextIndex::remove_locked(std::uint64_t label) {
  const auto it = slot_of_.find(label);
  if (it == slot_of_.end()) return;
  Doc& doc = docs_[it->second];
  doc.live = false;
  for (const auto t : doc.terms) --live_df_[t];
  doc.terms.clear();
  doc.terms.shrink_to_fit();
  --live_;
  total_length_ -= doc.length;
  slot_of_.erase(it);
}

bool TextIndex::remove(std::uint64_t label) {
  std::unique_lock lock(lock_);
  if (!slot_of_.contains(label)) return false;
  remove_locked(label);
  return true;
}

std::size_t TextIndex::size() const {
  std::shared_lock lock(lock_);
  return live_;
}

bool TextIndex::contains(std::uint64_t label) const {
  std::shared_lock lock(lock_);
  return slot_of_.contains(label);
}

TextIndex::StorageStats TextIndex::storage_stats() const {
  std::shared_lock lock(lock_);
  StorageStats out{live_, docs_.size(), term_ids_.size(), 0, 0};
  for (std::size_t t = 0; t < postings_.size(); ++t) {
    out.live_terms += live_df_[t] != 0;
    out.postings += postings_[t].size();
  }
  return out;
}

void TextIndex::replace_storage(TextIndex& replacement) noexcept {
  term_ids_.swap(replacement.term_ids_);
  postings_.swap(replacement.postings_);
  live_df_.swap(replacement.live_df_);
  docs_.swap(replacement.docs_);
  slot_of_.swap(replacement.slot_of_);
  std::swap(live_, replacement.live_);
  std::swap(total_length_, replacement.total_length_);
}

TextIndex TextIndex::compacted_locked() const {
  TextIndex out(options_);
  std::vector<std::uint32_t> remap(docs_.size(), UINT32_MAX);
  out.docs_.reserve(live_);
  out.slot_of_.reserve(live_);
  for (std::size_t i = 0; i < docs_.size(); ++i) {
    const auto& doc = docs_[i];
    if (!doc.live) continue;
    auto slot = static_cast<std::uint32_t>(out.docs_.size());
    remap[i] = slot;
    out.docs_.push_back({doc.label, doc.length, true, {}});
    out.slot_of_.emplace(doc.label, slot);
  }
  // Original term IDs define traversal order. Preserve it to keep score accumulation stable.
  std::vector<const std::string*> names(postings_.size());
  for (const auto& [name, id] : term_ids_) names[id] = &name;
  for (std::size_t t = 0; t < postings_.size(); ++t) {
    if (live_df_[t] == 0) continue;
    auto id = static_cast<std::uint32_t>(out.postings_.size());
    out.term_ids_.emplace(*names[t], id);
    out.postings_.emplace_back();
    out.postings_.back().reserve(live_df_[t]);
    out.live_df_.push_back(live_df_[t]);
    for (const auto& p : postings_[t]) {
      if (remap[p.doc] == UINT32_MAX) continue;
      out.postings_.back().push_back({remap[p.doc], p.tf, p.positions});
      out.docs_[remap[p.doc]].terms.push_back(id);
    }
  }
  out.live_ = live_;
  out.total_length_ = total_length_;
  return out;
}

TextIndex TextIndex::compacted() const {
  std::shared_lock lock(lock_);
  return compacted_locked();
}

std::vector<SearchResult> TextIndex::search(std::string_view query, std::size_t k) const {
  return search_filtered(query, k, nullptr, 0, TextSearchOptions{});
}

std::vector<SearchResult> TextIndex::search(std::string_view query, std::size_t k,
                                            const TextSearchOptions& opts) const {
  return search_filtered(query, k, nullptr, 0, opts);
}

std::vector<SearchResult> TextIndex::search_filtered(std::string_view query, std::size_t k,
                                                     const std::uint64_t* allowed_labels,
                                                     std::size_t allowed_count) const {
  return search_filtered(query, k, allowed_labels, allowed_count, TextSearchOptions{});
}

std::vector<SearchResult> TextIndex::search_filtered(std::string_view query, std::size_t k,
                                                     const std::uint64_t* allowed_labels,
                                                     std::size_t allowed_count,
                                                     const TextSearchOptions& opts) const {
  // Parse quoted phrases ("..."), prefix wildcards (term*), fuzzy terms (term~ / term~1 / term~2),
  // and normal BM25 terms.
  ParsedQuery parsed;
  const std::size_t default_edits = std::min<std::size_t>(opts.max_edits, 2);

  auto stem_one = [&](std::string w) -> std::string {
    if (options_.stemmer == Stemmer::Porter && is_ascii_str(w)) {
      thread_local porter::Stemmer stemmer;
      w = stemmer.stem(w);
    }
    return w;
  };

  auto parse_unquoted = [&](std::string_view seg) {
    std::size_t i = 0;
    while (i < seg.size()) {
      while (i < seg.size() && (seg[i] == ' ' || seg[i] == '\t' || seg[i] == '\n' || seg[i] == '\r')) ++i;
      if (i >= seg.size()) break;
      std::size_t j = i;
      while (j < seg.size() && seg[j] != ' ' && seg[j] != '\t' && seg[j] != '\n' && seg[j] != '\r') ++j;
      const std::string_view chunk = seg.substr(i, j - i);
      i = j;

      if (chunk.size() >= 3 && chunk.back() == '*') {
        const auto toks = tokenize(chunk.substr(0, chunk.size() - 1));
        if (!toks.empty()) {
          for (std::size_t t = 0; t + 1 < toks.size(); ++t) parsed.exact_terms.push_back(stem_one(toks[t]));
          parsed.prefixes.push_back(toks.back());
          continue;
        }
      }
      if (chunk.size() >= 2 && (chunk.back() == '~' ||
          (chunk.size() >= 3 && chunk[chunk.size() - 2] == '~' && (chunk.back() == '1' || chunk.back() == '2')))) {
        const std::size_t edits = (chunk.back() == '~') ? 1 : static_cast<std::size_t>(chunk.back() - '0');
        const std::size_t cut = (chunk.back() == '~') ? 1 : 2;
        const auto toks = tokenize(chunk.substr(0, chunk.size() - cut));
        for (const auto& t : toks) {
          parsed.fuzzy_terms.emplace_back(stem_one(t), edits);
        }
        continue;
      }
      for (auto& t : terms(chunk)) {
        if (default_edits > 0) {
          parsed.fuzzy_terms.emplace_back(std::move(t), default_edits);
        } else {
          parsed.exact_terms.push_back(std::move(t));
        }
      }
    }
  };

  // Split query around double quotes "...".
  std::size_t pos = 0;
  while (pos < query.size()) {
    const std::size_t q1 = query.find('"', pos);
    if (q1 == std::string_view::npos) {
      parse_unquoted(query.substr(pos));
      break;
    }
    if (q1 > pos) parse_unquoted(query.substr(pos, q1 - pos));
    const std::size_t q2 = query.find('"', q1 + 1);
    if (q2 == std::string_view::npos) {
      parse_unquoted(query.substr(q1 + 1));
      break;
    }
    auto pterms = terms(query.substr(q1 + 1, q2 - q1 - 1));
    if (pterms.size() == 1) {
      parsed.exact_terms.push_back(std::move(pterms[0]));
    } else if (pterms.size() > 1) {
      for (const auto& t : pterms) parsed.exact_terms.push_back(t);
      parsed.phrases.push_back(std::move(pterms));
    }
    pos = q2 + 1;
  }

  std::sort(parsed.exact_terms.begin(), parsed.exact_terms.end());
  parsed.exact_terms.erase(std::unique(parsed.exact_terms.begin(), parsed.exact_terms.end()), parsed.exact_terms.end());
  std::sort(parsed.prefixes.begin(), parsed.prefixes.end());
  parsed.prefixes.erase(std::unique(parsed.prefixes.begin(), parsed.prefixes.end()), parsed.prefixes.end());

  std::shared_lock lock(lock_);
  if (k == 0 || live_ == 0) return {};
  const bool filtered = allowed_labels != nullptr;
  if (filtered && allowed_count == 0) return {};
  std::vector<std::uint64_t> allowed_bits;
  if (filtered) {
    allowed_bits.assign((docs_.size() + 63) / 64, 0);
    std::size_t any = 0;
    for (std::size_t i = 0; i < allowed_count; ++i) {
      const auto it = slot_of_.find(allowed_labels[i]);
      if (it == slot_of_.end()) continue;
      const std::uint32_t slot = it->second;
      allowed_bits[slot >> 6] |= std::uint64_t{1} << (slot & 63);
      ++any;
    }
    if (any == 0) return {};
  }

  // If the query contains quoted phrases, restrict candidate documents to those matching every phrase.
  std::unordered_set<std::uint32_t> phrase_docs;
  const bool has_phrases = !parsed.phrases.empty();
  if (has_phrases) {
    bool first_phrase = true;
    for (const auto& phrase : parsed.phrases) {
      std::vector<std::uint32_t> tids;
      tids.reserve(phrase.size());
      for (const auto& pt : phrase) {
        const auto it = term_ids_.find(pt);
        if (it == term_ids_.end() || live_df_[it->second] == 0) return {};
        tids.push_back(it->second);
      }
      // Build doc -> positions lookup for terms 1..m-1 in the phrase.
      std::vector<std::unordered_map<std::uint32_t, const std::vector<std::uint32_t>*>> pos_tables(tids.size() - 1);
      for (std::size_t step = 1; step < tids.size(); ++step) {
        auto& tbl = pos_tables[step - 1];
        const auto& plist = postings_[tids[step]];
        tbl.reserve(plist.size());
        for (const auto& p : plist) {
          if (docs_[p.doc].live) tbl.emplace(p.doc, &p.positions);
        }
      }
      std::unordered_set<std::uint32_t> matched;
      for (const auto& p0 : postings_[tids[0]]) {
        if (!docs_[p0.doc].live) continue;
        if (filtered && ((allowed_bits[p0.doc >> 6] >> (p0.doc & 63)) & 1u) == 0) continue;
        if (!first_phrase && !phrase_docs.contains(p0.doc)) continue;
        bool ok_doc = true;
        for (std::size_t step = 1; step < tids.size(); ++step) {
          if (!pos_tables[step - 1].contains(p0.doc)) {
            ok_doc = false;
            break;
          }
        }
        if (!ok_doc) continue;
        // Exact adjacency check if positions are available (graceful term-cooccurrence fallback on legacy v1/v2 files).
        if (!p0.positions.empty()) {
          bool adjacent = false;
          for (const std::uint32_t start_pos : p0.positions) {
            bool all_hit = true;
            for (std::size_t step = 1; step < tids.size(); ++step) {
              const auto* next_pos = pos_tables[step - 1][p0.doc];
              if (next_pos->empty()) continue;
              const std::uint32_t want = start_pos + static_cast<std::uint32_t>(step);
              if (!std::binary_search(next_pos->begin(), next_pos->end(), want)) {
                all_hit = false;
                break;
              }
            }
            if (all_hit) {
              adjacent = true;
              break;
            }
          }
          if (!adjacent) continue;
        }
        matched.insert(p0.doc);
      }
      if (matched.empty()) return {};
      phrase_docs = std::move(matched);
      first_phrase = false;
    }
  }

  const double n = static_cast<double>(live_);
  const double average = static_cast<double>(total_length_) / n;
  const double k1_base = options_.k1 * (1.0 - options_.b);
  const double k1_b_inv_avg = options_.k1 * options_.b / std::max(average, 1e-9);
  std::unordered_map<std::uint32_t, double> scores;

  auto score_term_id = [&](std::uint32_t tid, double weight) {
    const double df = live_df_[tid];
    if (df == 0) return;
    const double idf = std::log(1.0 + (n - df + 0.5) / (df + 0.5));  // never negative (Lucene's form)
    const double idf_scale = weight * idf * (options_.k1 + 1.0);
    for (const Posting& p : postings_[tid]) {
      if (filtered && ((allowed_bits[p.doc >> 6] >> (p.doc & 63)) & 1u) == 0) continue;
      if (has_phrases && !phrase_docs.contains(p.doc)) continue;
      const Doc& doc = docs_[p.doc];
      if (!doc.live) continue;
      const double tf = p.tf;
      const double norm = k1_base + k1_b_inv_avg * doc.length;
      scores[p.doc] += idf_scale * tf / (tf + norm);
    }
  };

  std::unordered_map<std::uint32_t, double> term_weights;
  auto add_term_weight = [&](std::uint32_t tid, double weight) {
    if (live_df_[tid] == 0) return;
    auto it = term_weights.find(tid);
    if (it == term_weights.end()) {
      term_weights.emplace(tid, weight);
    } else if (weight > it->second) {
      it->second = weight;
    }
  };

  for (const auto& token : parsed.exact_terms) {
    const auto it = term_ids_.find(token);
    if (it != term_ids_.end()) add_term_weight(it->second, 1.0);
  }

  for (const auto& pfx : parsed.prefixes) {
    const std::string stemmed_pfx = stem_one(pfx);
    for (const auto& [dict_term, tid] : term_ids_) {
      if (live_df_[tid] == 0) continue;
      if (dict_term.starts_with(pfx) || (!stemmed_pfx.empty() && dict_term.starts_with(stemmed_pfx))) {
        add_term_weight(tid, 1.0);
      }
    }
  }

  for (const auto& [ftok, max_ed] : parsed.fuzzy_terms) {
    const auto exact_it = term_ids_.find(ftok);
    if (exact_it != term_ids_.end() && live_df_[exact_it->second] > 0) {
      add_term_weight(exact_it->second, 1.0);
    }
    const std::size_t pfx_req = std::min(opts.prefix_len, ftok.size());
    for (const auto& [dict_term, tid] : term_ids_) {
      if (live_df_[tid] == 0 || dict_term == ftok) continue;
      if (pfx_req > 0 && (dict_term.size() < pfx_req || dict_term.compare(0, pfx_req, ftok, 0, pfx_req) != 0)) {
        continue;
      }
      const std::size_t ed = bounded_edit_distance(ftok, dict_term, max_ed);
      if (ed <= max_ed) {
        add_term_weight(tid, 1.0 / (1.0 + static_cast<double>(ed)));
      }
    }
  }

  std::vector<std::pair<std::uint32_t, double>> unique_terms(term_weights.begin(), term_weights.end());
  std::sort(unique_terms.begin(), unique_terms.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  for (const auto& [tid, weight] : unique_terms) {
    score_term_id(tid, weight);
  }

  std::vector<SearchResult> results;
  results.reserve(scores.size());
  for (const auto& [slot, score] : scores) results.push_back({docs_[slot].label, static_cast<float>(-score)});
  const auto better = [](const SearchResult& a, const SearchResult& b) {
    return a.distance != b.distance ? a.distance < b.distance : a.label < b.label;
  };
  const std::size_t keep = std::min(k, results.size());
  std::partial_sort(results.begin(), results.begin() + static_cast<std::ptrdiff_t>(keep), results.end(), better);
  results.resize(keep);
  return results;
}

void TextIndex::save(const std::string& path) const {
  std::shared_lock lock(lock_);
  // Per live document: its label, length and (term, tf, positions) tuples; inverted lists are rebuilt on load.
  struct TermEntry {
    std::uint32_t term;
    std::uint32_t tf;
    const std::vector<std::uint32_t>* positions;
  };
  std::vector<std::vector<TermEntry>> terms_of(docs_.size());
  bool any_positions = false;
  for (std::uint32_t t = 0; t < postings_.size(); ++t) {
    for (const Posting& p : postings_[t]) {
      if (docs_[p.doc].live) {
        terms_of[p.doc].push_back({t, p.tf, &p.positions});
        if (!p.positions.empty()) any_positions = true;
      }
    }
  }
  std::vector<const std::string*> names(postings_.size());
  for (const auto& [name, id] : term_ids_) names[id] = &name;

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path);
  // The oldest version that holds it: an index without stemming is still version 1.
  const bool stemmed = options_.stemmer != Stemmer::None;
  out.write(stemmed ? kMagic : kMagicV1, sizeof(kMagic));
  put(out, options_.k1);
  put(out, options_.b);
  if (stemmed) put(out, static_cast<std::uint8_t>(options_.stemmer));
  put(out, static_cast<std::uint64_t>(live_));
  for (std::uint32_t i = 0; i < docs_.size(); ++i) {
    if (!docs_[i].live) continue;
    put(out, docs_[i].label);
    put(out, docs_[i].length);
    put(out, static_cast<std::uint32_t>(terms_of[i].size()));
    for (const auto& entry : terms_of[i]) {
      put(out, static_cast<std::uint32_t>(names[entry.term]->size()));
      out.write(names[entry.term]->data(), static_cast<std::streamsize>(names[entry.term]->size()));
      put(out, entry.tf);
    }
  }
  if (any_positions) {
    out.write(kPosFooter, sizeof(kPosFooter));
    for (std::uint32_t i = 0; i < docs_.size(); ++i) {
      if (!docs_[i].live) continue;
      for (const auto& entry : terms_of[i]) {
        const std::uint32_t pcount = static_cast<std::uint32_t>(entry.positions->size());
        put(out, pcount);
        if (pcount > 0) {
          out.write(reinterpret_cast<const char*>(entry.positions->data()),
                    static_cast<std::streamsize>(pcount * sizeof(std::uint32_t)));
        }
      }
    }
  }
  if (!out) throw std::runtime_error("failed writing " + path);
}

TextIndex TextIndex::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::streamoff end_off = in.tellg();
  if (end_off < static_cast<std::streamoff>(sizeof(kMagic) + 16)) {
    throw std::runtime_error(path + " is not an Epzero text index");
  }
  const std::uint64_t file_bytes = static_cast<std::uint64_t>(end_off);
  in.seekg(0, std::ios::beg);

  char magic[sizeof(kMagic)];
  if (!in.read(magic, sizeof(magic))) throw std::runtime_error(path + " is not an Epzero text index");
  const bool current = std::memcmp(magic, kMagic, sizeof(kMagic)) == 0;
  if (!current && std::memcmp(magic, kMagicV1, sizeof(kMagic)) != 0 && std::memcmp(magic, kLegacyMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error(path + " is not an Epzero text index");
  }
  Options options;
  options.k1 = get<float>(in);
  options.b = get<float>(in);
  if (!std::isfinite(options.k1) || options.k1 < 0.0f || !std::isfinite(options.b) || options.b < 0.0f || options.b > 1.0f) {
    throw std::runtime_error("text index file has invalid BM25 parameters");
  }
  options.stemmer = Stemmer::None;
  if (current) {
    const auto stemmer = get<std::uint8_t>(in);
    if (stemmer > static_cast<std::uint8_t>(Stemmer::Porter)) throw std::runtime_error("text index file has an unknown stemmer");
    options.stemmer = static_cast<Stemmer>(stemmer);
  }
  TextIndex index(options);
  const auto docs = get<std::uint64_t>(in);
  // Each document occupies at least 16 bytes (label + length + count); prevent OOM on crafted headers.
  if (docs > file_bytes / 16u) throw std::runtime_error("text index file header exceeds file size");
  std::unordered_set<std::uint64_t> seen;
  seen.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(docs, 1u << 20)));
  std::vector<std::vector<std::pair<std::uint32_t, std::size_t>>> posting_refs;
  posting_refs.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(docs, 1u << 20)));

  for (std::uint64_t d = 0; d < docs; ++d) {
    const auto label = get<std::uint64_t>(in);
    const auto length = get<std::uint32_t>(in);
    const auto count = get<std::uint32_t>(in);
    if (count > file_bytes / 9u) throw std::runtime_error("text index file term count exceeds file size");
    if (!seen.insert(label).second) throw std::runtime_error("text index file repeats a label");
    const auto slot = static_cast<std::uint32_t>(index.docs_.size());
    Doc doc{label, length, true, {}};
    doc.terms.reserve(count);
    std::vector<std::pair<std::uint32_t, std::size_t>> refs;
    refs.reserve(count);
    std::uint64_t counted = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
      const auto size = get<std::uint32_t>(in);
      if (size == 0 || size > (1u << 20) || size > file_bytes) throw std::runtime_error("text index file is corrupt");
      std::string term(size, '\0');
      if (!in.read(term.data(), size)) throw std::runtime_error("text index file is truncated");
      const auto tf = get<std::uint32_t>(in);
      if (tf == 0) throw std::runtime_error("text index file is corrupt");
      counted += tf;
      auto [it, inserted] = index.term_ids_.try_emplace(std::move(term), static_cast<std::uint32_t>(index.postings_.size()));
      if (inserted) {
        index.postings_.emplace_back();
        index.live_df_.push_back(0);
      } else if (!index.postings_[it->second].empty() && index.postings_[it->second].back().doc == slot) {
        throw std::runtime_error("text index file repeats a term");
      }
      const std::size_t p_idx = index.postings_[it->second].size();
      index.postings_[it->second].push_back({slot, tf, {}});
      ++index.live_df_[it->second];
      doc.terms.push_back(it->second);
      refs.emplace_back(it->second, p_idx);
    }
    if (counted != length) throw std::runtime_error("text index file is corrupt");
    index.docs_.push_back(std::move(doc));
    posting_refs.push_back(std::move(refs));
    index.slot_of_[label] = slot;
    ++index.live_;
    index.total_length_ += length;
  }

  // Optional trailing positional footer (`EPZPOS1\0`) for exact phrase matching.
  char footer[sizeof(kPosFooter)];
  if (in.read(footer, sizeof(footer))) {
    if (std::memcmp(footer, kPosFooter, sizeof(kPosFooter)) == 0) {
      for (std::size_t d = 0; d < posting_refs.size(); ++d) {
        for (const auto& [tid, p_idx] : posting_refs[d]) {
          const auto pcount = get<std::uint32_t>(in);
          auto& posting = index.postings_[tid][p_idx];
          if (pcount != 0 && pcount != posting.tf) {
            throw std::runtime_error("text index positional footer is corrupt");
          }
          if (pcount > 0) {
            if (static_cast<std::uint64_t>(pcount) * sizeof(std::uint32_t) > file_bytes) {
              throw std::runtime_error("text index positional footer exceeds file size");
            }
            posting.positions.resize(pcount);
            if (!in.read(reinterpret_cast<char*>(posting.positions.data()),
                         static_cast<std::streamsize>(pcount * sizeof(std::uint32_t)))) {
              throw std::runtime_error("text index positional footer is truncated");
            }
          }
        }
      }
    }
  }
  return index;
}

std::vector<SearchResult> fuse_rankings(const std::vector<std::vector<SearchResult>>& lists, std::size_t k, double rrf_k,
                                        const std::vector<double>& weights) {
  if (!std::isfinite(rrf_k) || rrf_k < 0.0) {
    throw std::invalid_argument("fuse_rankings: rrf_k must be finite and >= 0");
  }
  if (!weights.empty() && weights.size() != lists.size()) {
    throw std::invalid_argument("fuse_rankings: one weight per list");
  }
  for (double w : weights) {
    if (!std::isfinite(w)) {
      throw std::invalid_argument("fuse_rankings: weights must be finite");
    }
  }
  std::unordered_map<std::uint64_t, double> scores;
  for (std::size_t l = 0; l < lists.size(); ++l) {
    const double weight = weights.empty() ? 1.0 : weights[l];
    for (std::size_t r = 0; r < lists[l].size(); ++r) {
      scores[lists[l][r].label] += weight / (rrf_k + static_cast<double>(r + 1));
    }
  }
  std::vector<SearchResult> fused;
  fused.reserve(scores.size());
  for (const auto& [label, score] : scores) fused.push_back({label, static_cast<float>(-score)});
  const std::size_t keep = std::min(k, fused.size());
  std::partial_sort(fused.begin(), fused.begin() + static_cast<std::ptrdiff_t>(keep), fused.end(),
                    [](const SearchResult& a, const SearchResult& b) {
                      return a.distance != b.distance ? a.distance < b.distance : a.label < b.label;
                    });
  fused.resize(keep);
  return fused;
}

std::vector<SearchResult> hybrid_search(const HnswIndex& vectors, const TextIndex& text, const float* query_vector,
                                        std::string_view query_text, std::size_t k, const HybridOptions& options) {
  const std::size_t candidates = std::max(options.candidates, k);
  // The index's own settings (its profile) unless ef is given: an index that walks on principal
  // directions needs its deeper re-rank, and an automatic one its calibrated beam width.
  const IndexProfile& profile = vectors.profile();
  const std::size_t ef = std::max(options.ef != 0 ? options.ef : profile.ef, candidates);
  const auto vec_hits = vectors.search(
      query_vector, candidates,
      {.ef = ef, .rerank = profile.rerank, .rerank_z = profile.rerank_z, .filter = options.filter});
  const auto text_hits = options.allowed_labels != nullptr
                             ? text.search_filtered(query_text, candidates, options.allowed_labels, options.allowed_count)
                             : text.search(query_text, candidates);
  return fuse_rankings({vec_hits, text_hits}, k, options.rrf_k, {options.vector_weight, options.text_weight});
}

}  // namespace epzero
