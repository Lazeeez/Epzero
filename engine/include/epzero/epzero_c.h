#ifndef EPZERO_C_H
#define EPZERO_C_H

#include <stddef.h>
#include <stdint.h>

/* Stable, ABI-versioned C API for Epzero.
 *
 * Conventions:
 *  - Functions returning `int` return EPZERO_OK (0) on success and a negative
 *    EPZERO_ERR_* code on failure.
 *  - Functions returning pointers return NULL on failure.
 *  - Every failure records a human-readable UTF-8 message retrievable on the
 *    calling thread via `epzero_last_error()`.
 *  - Strings returned as `char*` (JSON payloads, metadata) are heap-allocated
 *    and MUST be released with `epzero_string_free()`.
 */

#define EPZERO_C_API_VERSION 1

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(EPZERO_C_BUILDING_DLL)
#    define EPZERO_API __declspec(dllexport)
#  elif defined(EPZERO_C_STATIC)
#    define EPZERO_API
#  else
#    define EPZERO_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define EPZERO_API __attribute__((visibility("default")))
#  else
#    define EPZERO_API
#  endif
#endif

/* Status codes */
#define EPZERO_OK               0
#define EPZERO_ERR_INVALID_ARG -1
#define EPZERO_ERR_NOT_FOUND   -2
#define EPZERO_ERR_CAPACITY    -3
#define EPZERO_ERR_IO          -4
#define EPZERO_ERR_INTERNAL    -5

/* Distance metrics */
#define EPZERO_METRIC_L2      0
#define EPZERO_METRIC_IP      1
#define EPZERO_METRIC_COSINE  2

/* Durable store WAL sync modes */
#define EPZERO_SYNC_ALWAYS    0
#define EPZERO_SYNC_BATCH     1
#define EPZERO_SYNC_NONE      2

#ifdef __cplusplus
extern "C" {
#endif

typedef struct epzero_index epzero_index_t;
typedef struct epzero_store epzero_store_t;

/* Diagnostics & ABI metadata */
EPZERO_API const char* epzero_last_error(void);
EPZERO_API const char* epzero_version(void);
EPZERO_API uint32_t    epzero_c_api_version(void);
EPZERO_API void        epzero_string_free(char* s);

/* =========================================================================
 * Standalone HNSW Index Handle (epzero_index_t)
 * ========================================================================= */

/* Creates an in-memory HNSW index.
 * metric: 0=L2, 1=IP, 2=Cosine.
 * m=0 defaults to 16; ef_construction=0 defaults to 200.
 */
EPZERO_API epzero_index_t* epzero_index_create(uint32_t dim,
                                               int      metric,
                                               size_t   max_elements,
                                               uint32_t m,
                                               uint32_t ef_construction);

/* Loads a previously saved index file from `path`. */
EPZERO_API epzero_index_t* epzero_index_load(const char* path);

/* Saves the index to `path`. */
EPZERO_API int epzero_index_save(epzero_index_t* idx, const char* path);

/* Inserts `vector` (length `dim`) under `label`. Fails if label already exists. */
EPZERO_API int epzero_index_add(epzero_index_t* idx,
                                uint64_t        label,
                                const float*    vector,
                                uint32_t        dim);

/* Tombstones `label`. Idempotent: returns EPZERO_OK whether or not label existed. */
EPZERO_API int epzero_index_remove(epzero_index_t* idx, uint64_t label);

/* Searches for up to `k` nearest neighbors (ef=0 defaults to max(k, 64)).
 * Writes up to `k` pairs into `out_labels` and `out_distances` (smaller is closer)
 * and sets `*out_count` to the actual number of results written.
 */
EPZERO_API int epzero_index_search(epzero_index_t* idx,
                                   const float*    query,
                                   uint32_t        dim,
                                   size_t          k,
                                   uint32_t        ef,
                                   uint64_t*       out_labels,
                                   float*          out_distances,
                                   size_t*         out_count);

/* Returns the number of live (non-deleted) vectors in the index (0 if idx is NULL). */
EPZERO_API size_t epzero_index_size(epzero_index_t* idx);

/* Returns heap-allocated JSON with layer-0 in-degree stats. Free with epzero_string_free(). */
EPZERO_API char* epzero_index_in_degree_stats_json(epzero_index_t* idx);

/* Runs bounded degree-aware tail repair.
 * budget=0 uses the default 10% budget fraction; ef=0 uses the default repair ef.
 * If out_repaired is non-NULL, stores the number of nodes repaired.
 */
EPZERO_API int epzero_index_repair_tail(epzero_index_t* idx,
                                        size_t          budget,
                                        uint32_t        ef,
                                        size_t*         out_repaired);

/* Frees the index handle (safe on NULL). */
EPZERO_API void epzero_index_free(epzero_index_t* idx);

/* =========================================================================
 * Unified Durable Hybrid Store Handle (epzero_store_t)
 *   - CRC32C WAL + HNSW dense vectors (epzero::Database)
 *   - Optional Okapi BM25 text index (epzero::TextIndex)
 *   - Crash-safe WAL + atomic snapshot text & JSON metadata sidecar
 * ========================================================================= */

/* Opens or creates a durable hybrid store in directory `dir`.
 * metric: 0=L2, 1=IP, 2=Cosine.
 * max_elements: initial capacity (auto-grows transparently; 0 defaults to 1024).
 * m=0 defaults to 16; ef_construction=0 defaults to 200.
 * sync_mode: 0=Always, 1=Batch, 2=None.
 * enable_text: non-zero enables the BM25 keyword index for hybrid search.
 */
EPZERO_API epzero_store_t* epzero_store_open(const char* dir,
                                             uint32_t    dim,
                                             int         metric,
                                             size_t      max_elements,
                                             uint32_t    m,
                                             uint32_t    ef_construction,
                                             int         sync_mode,
                                             int         enable_text);

/* Inserts or replaces `label` with dense `vector` (length `dim`), optional UTF-8
 * `text_utf8` (may be NULL), and optional UTF-8 `metadata_json_utf8` (may be NULL).
 */
EPZERO_API int epzero_store_upsert(epzero_store_t* store,
                                   uint64_t        label,
                                   const float*    vector,
                                   uint32_t        dim,
                                   const char*     text_utf8,
                                   const char*     metadata_json_utf8);

/* Batch-inserts or replaces documents under a single writer lock.
 * Before applying rows, the store publishes c_batch.redo. On interruption,
 * reopening completes that entire batch, including text and metadata. A failed
 * call after publication may therefore commit. Close and reopen on I/O errors.
 * Batches sync both journals even in deferred sync modes. Use a single writer
 * handle per store directory. Reopen with this version before downgrading.
 * `vectors` is a contiguous row-major array of `count * dim` floats.
 * `texts_utf8` and `metadatas_json_utf8` may be NULL or arrays of `count` pointers
 * (individual entries may also be NULL).
 */
EPZERO_API int epzero_store_upsert_batch(epzero_store_t*    store,
                                         size_t             count,
                                         const uint64_t*    labels,
                                         const float*       vectors,
                                         uint32_t           dim,
                                         const char* const* texts_utf8,
                                         const char* const* metadatas_json_utf8);

/* Removes `label` from vector, text, and metadata stores. Idempotent (returns EPZERO_OK). */
EPZERO_API int epzero_store_remove(epzero_store_t* store, uint64_t label);

/* Dense vector search. Writes up to `k` labels and metric distances (smaller is closer)
 * into `out_labels` and `out_scores`, setting `*out_count`.
 */
EPZERO_API int epzero_store_search_dense(epzero_store_t* store,
                                         const float*    query,
                                         uint32_t        dim,
                                         size_t          k,
                                         uint32_t        ef,
                                         uint64_t*       out_labels,
                                         float*          out_scores,
                                         size_t*         out_count);

/* Hybrid dense + BM25 search merged via Reciprocal Rank Fusion (RRF).
 * `query` may be NULL if `query_text_utf8` is provided (keyword-only), and
 * `query_text_utf8` may be NULL/empty if `query` is provided (vector-only).
 * Writes up to `k` labels (best first) and positive RRF scores (higher is better)
 * into `out_labels` and `out_scores`, setting `*out_count`.
 * rrf_k <= 0 defaults to 60.0.
 */
EPZERO_API int epzero_store_search_hybrid(epzero_store_t* store,
                                          const float*    query,
                                          uint32_t        dim,
                                          const char*     query_text_utf8,
                                          size_t          k,
                                          uint32_t        ef,
                                          double          vec_weight,
                                          double          text_weight,
                                          double          rrf_k,
                                          uint64_t*       out_labels,
                                          float*          out_scores,
                                          size_t*         out_count);

/* Copies the stored dense vector for `label` into `out_vector` (length `dim`).
 * Returns EPZERO_ERR_NOT_FOUND if `label` is not live.
 */
EPZERO_API int epzero_store_get_vector(epzero_store_t* store,
                                       uint64_t        label,
                                       float*          out_vector,
                                       uint32_t        dim);

/* Returns a heap-allocated UTF-8 copy of the metadata JSON stored for `label`.
 * Returns NULL (and sets epzero_last_error) if `label` is not live.
 * Free the returned string with `epzero_string_free()`.
 */
EPZERO_API char* epzero_store_get_metadata_json(epzero_store_t* store, uint64_t label);

/* Retrieves live labels in the store.
 * Always writes total live label count to `*out_count`.
 * Copies up to `capacity` labels into `out_labels` when `out_labels != NULL && capacity > 0`.
 */
EPZERO_API int epzero_store_live_labels(epzero_store_t* store,
                                        uint64_t*       out_labels,
                                        size_t          capacity,
                                        size_t*         out_count);

/* Returns the number of live documents in the store (0 if store is NULL). */
EPZERO_API size_t epzero_store_count(epzero_store_t* store);

/* Flushes/fsyncs all pending WAL writes (vector + doc sidecar). */
EPZERO_API int epzero_store_flush(epzero_store_t* store);

/* Compacts tombstones, writes fresh snapshots, and truncates WALs. */
EPZERO_API int epzero_store_compact(epzero_store_t* store);

/* Returns heap-allocated JSON summarizing store health and in-degree stats.
 * Free the returned string with `epzero_string_free()`.
 */
EPZERO_API char* epzero_store_health_json(epzero_store_t* store);

/* Closes and frees the store handle (safe on NULL). */
EPZERO_API void epzero_store_close(epzero_store_t* store);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* EPZERO_C_H */
