// sqlite-epzero: Loadable SQLite3 extension backed by Epzero's stable C11 ABI (epzero_c.h).
//
// Exposes durable HNSW + BM25 hybrid search, WAL persistence, and graph health inspection
// directly inside SQLite queries (composable with SQLite's built-in json_each() for SQL JOINs).

#include "sqlite3ext.h"
SQLITE_EXTENSION_INIT1

#include "epzero/epzero_c.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct Registry {
  std::mutex mu;
  std::unordered_map<std::string, epzero_store_t*> stores;

  ~Registry() {
    std::lock_guard<std::mutex> lock(mu);
    for (auto& kv : stores) {
      if (kv.second) epzero_store_close(kv.second);
    }
    stores.clear();
  }
};

struct RegistryHolder {
  std::shared_ptr<Registry> reg;
};

void destroy_holder(void* p) {
  delete static_cast<RegistryHolder*>(p);
}

bool parse_vector_arg(sqlite3_value* val, std::vector<float>& out, std::string& err) {
  const int t = sqlite3_value_type(val);
  if (t == SQLITE_BLOB) {
    const int nbytes = sqlite3_value_bytes(val);
    if (nbytes <= 0 || (nbytes % static_cast<int>(sizeof(float))) != 0) {
      err = "vector blob size must be a positive multiple of 4 bytes (float32)";
      return false;
    }
    const auto* raw = static_cast<const float*>(sqlite3_value_blob(val));
    const size_t n = static_cast<size_t>(nbytes) / sizeof(float);
    out.resize(n);
    std::memcpy(out.data(), raw, static_cast<size_t>(nbytes));
    return true;
  }
  if (t == SQLITE_TEXT) {
    const auto* txt = reinterpret_cast<const char*>(sqlite3_value_text(val));
    if (!txt) {
      err = "empty vector text";
      return false;
    }
    out.clear();
    const char* p = txt;
    while (*p) {
      while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '[' || *p == ']' || *p == ',') {
        ++p;
      }
      if (!*p) break;
      char* end = nullptr;
      const float v = std::strtof(p, &end);
      if (end == p || !std::isfinite(v)) {
        err = "invalid float element in vector JSON array";
        return false;
      }
      out.push_back(v);
      p = end;
    }
    if (out.empty()) {
      err = "vector JSON array must contain at least one float";
      return false;
    }
    return true;
  }
  err = "vector must be a JSON float array string or a little-endian float32 BLOB";
  return false;
}

int parse_metric(const char* name) {
  if (!name || !*name) return EPZERO_METRIC_COSINE;
  std::string s(name);
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (s == "l2" || s == "euclidean") return EPZERO_METRIC_L2;
  if (s == "ip" || s == "dot" || s == "inner_product") return EPZERO_METRIC_IP;
  if (s == "cosine" || s == "cos") return EPZERO_METRIC_COSINE;
  return -1;
}

std::string hits_to_json(const uint64_t* labels, const float* scores, size_t count) {
  std::ostringstream oss;
  oss << '[';
  oss << std::setprecision(7);
  for (size_t i = 0; i < count; ++i) {
    if (i > 0) oss << ',';
    oss << "{\"id\":" << labels[i] << ",\"score\":" << scores[i] << '}';
  }
  oss << ']';
  return oss.str();
}

epzero_store_t* lookup_store(sqlite3_context* ctx, const char* name) {
  auto* holder = static_cast<RegistryHolder*>(sqlite3_user_data(ctx));
  std::lock_guard<std::mutex> lock(holder->reg->mu);
  auto it = holder->reg->stores.find(name);
  if (it == holder->reg->stores.end()) return nullptr;
  return it->second;
}

void fn_version(sqlite3_context* ctx, int /*argc*/, sqlite3_value** /*argv*/) {
  const char* v = epzero_version();
  sqlite3_result_text(ctx, v ? v : "unknown", -1, SQLITE_TRANSIENT);
}

void fn_open(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc < 3 || argc > 5) {
    sqlite3_result_error(ctx, "epzero_open(name, dir, dim [, metric [, enable_text]]) requires 3-5 args", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  const auto* dir = reinterpret_cast<const char*>(sqlite3_value_text(argv[1]));
  const int dim = sqlite3_value_int(argv[2]);
  if (!name || !*name || !dir || !*dir || dim <= 0) {
    sqlite3_result_error(ctx, "epzero_open: invalid name, dir, or dim", -1);
    return;
  }
  const char* metric_str = argc >= 4 ? reinterpret_cast<const char*>(sqlite3_value_text(argv[3])) : "cosine";
  const int metric = parse_metric(metric_str);
  if (metric < 0) {
    sqlite3_result_error(ctx, "epzero_open: metric must be 'cosine', 'l2', or 'ip'", -1);
    return;
  }
  const int enable_text = argc >= 5 ? sqlite3_value_int(argv[4]) : 1;

  auto* holder = static_cast<RegistryHolder*>(sqlite3_user_data(ctx));
  std::lock_guard<std::mutex> lock(holder->reg->mu);
  auto existing = holder->reg->stores.find(name);
  if (existing != holder->reg->stores.end() && existing->second) {
    epzero_store_close(existing->second);
    holder->reg->stores.erase(existing);
  }
  epzero_store_t* store = epzero_store_open(dir, static_cast<uint32_t>(dim), metric, 0, 16, 200,
                                            EPZERO_SYNC_BATCH, enable_text);
  if (!store) {
    const char* err = epzero_last_error();
    sqlite3_result_error(ctx, err ? err : "epzero_store_open failed", -1);
    return;
  }
  holder->reg->stores[name] = store;
  sqlite3_result_int64(ctx, static_cast<sqlite3_int64>(epzero_store_count(store)));
}

void fn_upsert(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc < 3 || argc > 5) {
    sqlite3_result_error(ctx, "epzero_upsert(name, id, vector [, text [, metadata_json]]) requires 3-5 args", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  if (!name || !*name) {
    sqlite3_result_error(ctx, "epzero_upsert: name required", -1);
    return;
  }
  epzero_store_t* store = lookup_store(ctx, name);
  if (!store) {
    sqlite3_result_error(ctx, "epzero_upsert: unknown store handle (call epzero_open first)", -1);
    return;
  }
  const uint64_t id = static_cast<uint64_t>(sqlite3_value_int64(argv[1]));
  std::vector<float> vec;
  std::string perr;
  if (!parse_vector_arg(argv[2], vec, perr)) {
    sqlite3_result_error(ctx, perr.c_str(), -1);
    return;
  }
  const char* text = (argc >= 4 && sqlite3_value_type(argv[3]) != SQLITE_NULL)
                         ? reinterpret_cast<const char*>(sqlite3_value_text(argv[3]))
                         : nullptr;
  const char* meta = (argc >= 5 && sqlite3_value_type(argv[4]) != SQLITE_NULL)
                         ? reinterpret_cast<const char*>(sqlite3_value_text(argv[4]))
                         : nullptr;

  const int rc = epzero_store_upsert(store, id, vec.data(), static_cast<uint32_t>(vec.size()), text, meta);
  if (rc != EPZERO_OK) {
    const char* err = epzero_last_error();
    sqlite3_result_error(ctx, err ? err : "epzero_store_upsert failed", -1);
    return;
  }
  sqlite3_result_int(ctx, 1);
}

void fn_remove(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc != 2) {
    sqlite3_result_error(ctx, "epzero_remove(name, id) requires 2 args", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  epzero_store_t* store = name ? lookup_store(ctx, name) : nullptr;
  if (!store) {
    sqlite3_result_error(ctx, "epzero_remove: unknown store handle", -1);
    return;
  }
  const uint64_t id = static_cast<uint64_t>(sqlite3_value_int64(argv[1]));
  const int rc = epzero_store_remove(store, id);
  if (rc != EPZERO_OK) {
    const char* err = epzero_last_error();
    sqlite3_result_error(ctx, err ? err : "epzero_store_remove failed", -1);
    return;
  }
  sqlite3_result_int(ctx, 1);
}

void fn_search(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc < 3 || argc > 4) {
    sqlite3_result_error(ctx, "epzero_search(name, query, k [, ef]) requires 3-4 args", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  epzero_store_t* store = name ? lookup_store(ctx, name) : nullptr;
  if (!store) {
    sqlite3_result_error(ctx, "epzero_search: unknown store handle", -1);
    return;
  }
  std::vector<float> q;
  std::string perr;
  if (!parse_vector_arg(argv[1], q, perr)) {
    sqlite3_result_error(ctx, perr.c_str(), -1);
    return;
  }
  const int k_int = sqlite3_value_int(argv[2]);
  if (k_int <= 0) {
    sqlite3_result_text(ctx, "[]", -1, SQLITE_STATIC);
    return;
  }
  const size_t k = static_cast<size_t>(k_int);
  const uint32_t ef = argc >= 4 ? static_cast<uint32_t>(sqlite3_value_int(argv[3])) : 0;

  std::vector<uint64_t> labels(k);
  std::vector<float> scores(k);
  size_t count = 0;
  const int rc = epzero_store_search_dense(store, q.data(), static_cast<uint32_t>(q.size()),
                                           k, ef, labels.data(), scores.data(), &count);
  if (rc != EPZERO_OK) {
    const char* err = epzero_last_error();
    sqlite3_result_error(ctx, err ? err : "epzero_store_search_dense failed", -1);
    return;
  }
  const std::string json = hits_to_json(labels.data(), scores.data(), count);
  sqlite3_result_text(ctx, json.c_str(), static_cast<int>(json.size()), SQLITE_TRANSIENT);
}

void fn_search_hybrid(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc < 4 || argc > 7) {
    sqlite3_result_error(ctx, "epzero_search_hybrid(name, query, text, k [, ef [, vec_w [, text_w]]]) requires 4-7 args", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  epzero_store_t* store = name ? lookup_store(ctx, name) : nullptr;
  if (!store) {
    sqlite3_result_error(ctx, "epzero_search_hybrid: unknown store handle", -1);
    return;
  }
  std::vector<float> q;
  const float* q_ptr = nullptr;
  uint32_t q_dim = 0;
  if (sqlite3_value_type(argv[1]) != SQLITE_NULL) {
    std::string perr;
    if (!parse_vector_arg(argv[1], q, perr)) {
      sqlite3_result_error(ctx, perr.c_str(), -1);
      return;
    }
    q_ptr = q.data();
    q_dim = static_cast<uint32_t>(q.size());
  }
  const char* text = sqlite3_value_type(argv[2]) != SQLITE_NULL
                         ? reinterpret_cast<const char*>(sqlite3_value_text(argv[2]))
                         : nullptr;
  const int k_int = sqlite3_value_int(argv[3]);
  if (k_int <= 0) {
    sqlite3_result_text(ctx, "[]", -1, SQLITE_STATIC);
    return;
  }
  const size_t k = static_cast<size_t>(k_int);
  const uint32_t ef = argc >= 5 ? static_cast<uint32_t>(sqlite3_value_int(argv[4])) : 0;
  const double vec_w = argc >= 6 ? sqlite3_value_double(argv[5]) : 1.0;
  const double text_w = argc >= 7 ? sqlite3_value_double(argv[6]) : 1.0;

  std::vector<uint64_t> labels(k);
  std::vector<float> scores(k);
  size_t count = 0;
  const int rc = epzero_store_search_hybrid(store, q_ptr, q_dim, text, k, ef, vec_w, text_w, 60.0,
                                            labels.data(), scores.data(), &count);
  if (rc != EPZERO_OK) {
    const char* err = epzero_last_error();
    sqlite3_result_error(ctx, err ? err : "epzero_store_search_hybrid failed", -1);
    return;
  }
  const std::string json = hits_to_json(labels.data(), scores.data(), count);
  sqlite3_result_text(ctx, json.c_str(), static_cast<int>(json.size()), SQLITE_TRANSIENT);
}

void fn_health(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc != 1) {
    sqlite3_result_error(ctx, "epzero_health(name) requires 1 arg", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  epzero_store_t* store = name ? lookup_store(ctx, name) : nullptr;
  if (!store) {
    sqlite3_result_error(ctx, "epzero_health: unknown store handle", -1);
    return;
  }
  char* json = epzero_store_health_json(store);
  if (!json) {
    const char* err = epzero_last_error();
    sqlite3_result_error(ctx, err ? err : "epzero_store_health_json failed", -1);
    return;
  }
  sqlite3_result_text(ctx, json, -1, SQLITE_TRANSIENT);
  epzero_string_free(json);
}

void fn_flush(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc != 1) {
    sqlite3_result_error(ctx, "epzero_flush(name) requires 1 arg", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  epzero_store_t* store = name ? lookup_store(ctx, name) : nullptr;
  if (!store) {
    sqlite3_result_error(ctx, "epzero_flush: unknown store handle", -1);
    return;
  }
  const int rc = epzero_store_flush(store);
  if (rc != EPZERO_OK) {
    const char* err = epzero_last_error();
    sqlite3_result_error(ctx, err ? err : "epzero_store_flush failed", -1);
    return;
  }
  sqlite3_result_int(ctx, 1);
}

void fn_compact(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc != 1) {
    sqlite3_result_error(ctx, "epzero_compact(name) requires 1 arg", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  epzero_store_t* store = name ? lookup_store(ctx, name) : nullptr;
  if (!store) {
    sqlite3_result_error(ctx, "epzero_compact: unknown store handle", -1);
    return;
  }
  const int rc = epzero_store_compact(store);
  if (rc != EPZERO_OK) {
    const char* err = epzero_last_error();
    sqlite3_result_error(ctx, err ? err : "epzero_store_compact failed", -1);
    return;
  }
  sqlite3_result_int(ctx, 1);
}

void fn_close(sqlite3_context* ctx, int argc, sqlite3_value** argv) {
  if (argc != 1) {
    sqlite3_result_error(ctx, "epzero_close(name) requires 1 arg", -1);
    return;
  }
  const auto* name = reinterpret_cast<const char*>(sqlite3_value_text(argv[0]));
  if (!name || !*name) {
    sqlite3_result_int(ctx, 0);
    return;
  }
  auto* holder = static_cast<RegistryHolder*>(sqlite3_user_data(ctx));
  std::lock_guard<std::mutex> lock(holder->reg->mu);
  auto it = holder->reg->stores.find(name);
  if (it == holder->reg->stores.end()) {
    sqlite3_result_int(ctx, 0);
    return;
  }
  if (it->second) epzero_store_close(it->second);
  holder->reg->stores.erase(it);
  sqlite3_result_int(ctx, 1);
}

int register_all(sqlite3* db) {
  auto reg = std::make_shared<Registry>();
  struct FnDef {
    const char* name;
    int nargs;
    void (*fn)(sqlite3_context*, int, sqlite3_value**);
  };
  const FnDef defs[] = {
      {"epzero_version", 0, fn_version},
      {"epzero_open", -1, fn_open},
      {"epzero_upsert", -1, fn_upsert},
      {"epzero_remove", 2, fn_remove},
      {"epzero_search", -1, fn_search},
      {"epzero_search_hybrid", -1, fn_search_hybrid},
      {"epzero_health", 1, fn_health},
      {"epzero_flush", 1, fn_flush},
      {"epzero_compact", 1, fn_compact},
      {"epzero_close", 1, fn_close},
  };
  for (const auto& d : defs) {
    auto* holder = new RegistryHolder{reg};
    const int rc = sqlite3_create_function_v2(
        db, d.name, d.nargs, SQLITE_UTF8, holder, d.fn, nullptr, nullptr, destroy_holder);
    if (rc != SQLITE_OK) return rc;
  }
  return SQLITE_OK;
}

}  // namespace

#if defined(_WIN32)
#  define SQLITE_EPZERO_EXPORT __declspec(dllexport)
#else
#  define SQLITE_EPZERO_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

SQLITE_EPZERO_EXPORT int sqlite3_sqliteepzero_init(sqlite3* db, char** /*pzErrMsg*/,
                                                   const sqlite3_api_routines* pApi) {
  SQLITE_EXTENSION_INIT2(pApi);
  return register_all(db);
}

SQLITE_EPZERO_EXPORT int sqlite3_extension_init(sqlite3* db, char** pzErrMsg,
                                                const sqlite3_api_routines* pApi) {
  return sqlite3_sqliteepzero_init(db, pzErrMsg, pApi);
}

}  // extern "C"
