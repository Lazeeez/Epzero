// Package epzero provides idiomatic Go bindings over Epzero's stable C11 ABI (epzero_c.h).
package epzero

/*
#cgo CFLAGS: -I${SRCDIR}/../../engine/include
#cgo LDFLAGS: -lepzero_c
#include "epzero/epzero_c.h"
#include <stdlib.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"unsafe"
)

// Metric selects the vector distance space.
type Metric int

const (
	MetricL2     Metric = C.EPZERO_METRIC_L2
	MetricIP     Metric = C.EPZERO_METRIC_IP
	MetricCosine Metric = C.EPZERO_METRIC_COSINE
)

// SyncMode configures durable WAL fsync behavior.
type SyncMode int

const (
	SyncAlways SyncMode = C.EPZERO_SYNC_ALWAYS
	SyncBatch  SyncMode = C.EPZERO_SYNC_BATCH
	SyncNone   SyncMode = C.EPZERO_SYNC_NONE
)

// Hit represents a single search match.
type Hit struct {
	Label uint64
	Score float32
}

// Version returns the native Epzero library version string.
func Version() string {
	return C.GoString(C.epzero_version())
}

// CAPIVersion returns the native C11 ABI version integer.
func CAPIVersion() uint32 {
	return uint32(C.epzero_c_api_version())
}

func lastError(fallback string, code C.int) error {
	msg := C.GoString(C.epzero_last_error())
	if msg == "" {
		return fmt.Errorf("%s (code %d)", fallback, int(code))
	}
	return fmt.Errorf("%s: %s (code %d)", fallback, msg, int(code))
}

// Index wraps a standalone in-memory HNSW handle (epzero_index_t).
type Index struct {
	ptr *C.epzero_index_t
	dim uint32
}

// NewIndex creates a standalone HNSW index.
func NewIndex(dim uint32, metric Metric, maxElements uint64, m, efConstruction uint32) (*Index, error) {
	ptr := C.epzero_index_create(C.uint32_t(dim), C.int(metric), C.size_t(maxElements), C.uint32_t(m), C.uint32_t(efConstruction))
	if ptr == nil {
		return nil, lastError("epzero_index_create failed", C.EPZERO_ERR_INTERNAL)
	}
	return &Index{ptr: ptr, dim: dim}, nil
}

// LoadIndex loads a serialized index file from path.
func LoadIndex(path string, dim uint32) (*Index, error) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	ptr := C.epzero_index_load(cPath)
	if ptr == nil {
		return nil, lastError("epzero_index_load failed", C.EPZERO_ERR_IO)
	}
	return &Index{ptr: ptr, dim: dim}, nil
}

// Save writes the index to path.
func (idx *Index) Save(path string) error {
	if idx.ptr == nil {
		return errors.New("epzero: index closed")
	}
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))
	if rc := C.epzero_index_save(idx.ptr, cPath); rc != C.EPZERO_OK {
		return lastError("epzero_index_save failed", rc)
	}
	return nil
}

// Add inserts vector under label.
func (idx *Index) Add(label uint64, vector []float32) error {
	if idx.ptr == nil {
		return errors.New("epzero: index closed")
	}
	if len(vector) == 0 {
		return errors.New("epzero: empty vector")
	}
	rc := C.epzero_index_add(idx.ptr, C.uint64_t(label), (*C.float)(unsafe.Pointer(&vector[0])), C.uint32_t(len(vector)))
	if rc != C.EPZERO_OK {
		return lastError("epzero_index_add failed", rc)
	}
	return nil
}

// Remove tombstones label.
func (idx *Index) Remove(label uint64) error {
	if idx.ptr == nil {
		return errors.New("epzero: index closed")
	}
	if rc := C.epzero_index_remove(idx.ptr, C.uint64_t(label)); rc != C.EPZERO_OK {
		return lastError("epzero_index_remove failed", rc)
	}
	return nil
}

// Search returns up to k nearest neighbors (smaller score is closer).
func (idx *Index) Search(query []float32, k int, ef uint32) ([]Hit, error) {
	if idx.ptr == nil {
		return nil, errors.New("epzero: index closed")
	}
	if k <= 0 || len(query) == 0 {
		return nil, nil
	}
	labels := make([]C.uint64_t, k)
	dists := make([]C.float, k)
	var count C.size_t
	rc := C.epzero_index_search(
		idx.ptr,
		(*C.float)(unsafe.Pointer(&query[0])),
		C.uint32_t(len(query)),
		C.size_t(k),
		C.uint32_t(ef),
		&labels[0],
		&dists[0],
		&count,
	)
	if rc != C.EPZERO_OK {
		return nil, lastError("epzero_index_search failed", rc)
	}
	n := int(count)
	out := make([]Hit, n)
	for i := 0; i < n; i++ {
		out[i] = Hit{Label: uint64(labels[i]), Score: float32(dists[i])}
	}
	return out, nil
}

// Size returns the number of live vectors in the index.
func (idx *Index) Size() int {
	if idx.ptr == nil {
		return 0
	}
	return int(C.epzero_index_size(idx.ptr))
}

// InDegreeStatsJSON returns layer-0 in-degree health JSON.
func (idx *Index) InDegreeStatsJSON() (string, error) {
	if idx.ptr == nil {
		return "", errors.New("epzero: index closed")
	}
	raw := C.epzero_index_in_degree_stats_json(idx.ptr)
	if raw == nil {
		return "", lastError("epzero_index_in_degree_stats_json failed", C.EPZERO_ERR_INTERNAL)
	}
	defer C.epzero_string_free(raw)
	return C.GoString(raw), nil
}

// RepairTail repairs arrival-starved tail nodes in place.
func (idx *Index) RepairTail(budget uint64, ef uint32) (uint64, error) {
	if idx.ptr == nil {
		return 0, errors.New("epzero: index closed")
	}
	var repaired C.size_t
	if rc := C.epzero_index_repair_tail(idx.ptr, C.size_t(budget), C.uint32_t(ef), &repaired); rc != C.EPZERO_OK {
		return 0, lastError("epzero_index_repair_tail failed", rc)
	}
	return uint64(repaired), nil
}

// Close releases the native index handle.
func (idx *Index) Close() {
	if idx.ptr != nil {
		C.epzero_index_free(idx.ptr)
		idx.ptr = nil
	}
}

// Store wraps a unified durable HNSW + BM25 + metadata store (epzero_store_t).
type Store struct {
	ptr *C.epzero_store_t
}

// OpenStore opens or creates a durable hybrid store in dir.
func OpenStore(dir string, dim uint32, metric Metric, maxElements uint64, m, efConstruction uint32, syncMode SyncMode, enableText bool) (*Store, error) {
	cDir := C.CString(dir)
	defer C.free(unsafe.Pointer(cDir))
	textFlag := C.int(0)
	if enableText {
		textFlag = 1
	}
	ptr := C.epzero_store_open(cDir, C.uint32_t(dim), C.int(metric), C.size_t(maxElements), C.uint32_t(m), C.uint32_t(efConstruction), C.int(syncMode), textFlag)
	if ptr == nil {
		return nil, lastError("epzero_store_open failed", C.EPZERO_ERR_IO)
	}
	return &Store{ptr: ptr}, nil
}

// Upsert inserts or replaces a document with vector, optional text, and optional JSON metadata.
func (s *Store) Upsert(label uint64, vector []float32, text, metadataJSON string) error {
	if s.ptr == nil {
		return errors.New("epzero: store closed")
	}
	if len(vector) == 0 {
		return errors.New("epzero: empty vector")
	}
	var cText *C.char
	if text != "" {
		cText = C.CString(text)
		defer C.free(unsafe.Pointer(cText))
	}
	var cMeta *C.char
	if metadataJSON != "" {
		cMeta = C.CString(metadataJSON)
		defer C.free(unsafe.Pointer(cMeta))
	}
	rc := C.epzero_store_upsert(s.ptr, C.uint64_t(label), (*C.float)(unsafe.Pointer(&vector[0])), C.uint32_t(len(vector)), cText, cMeta)
	if rc != C.EPZERO_OK {
		return lastError("epzero_store_upsert failed", rc)
	}
	return nil
}

// UpsertBatch inserts or replaces multiple documents in one native C API call.
// Each optional slice must be empty or contain one entry per label.
func (s *Store) UpsertBatch(labels []uint64, vectors []float32, dim uint32, texts []string, metadatas []string) error {
	if s.ptr == nil {
		return errors.New("epzero: store closed")
	}
	n := len(labels)
	if len(texts) != 0 && len(texts) != n {
		return errors.New("epzero: expected one text per label")
	}
	if len(metadatas) != 0 && len(metadatas) != n {
		return errors.New("epzero: expected one metadata entry per label")
	}
	if uint64(len(vectors)) != uint64(n)*uint64(dim) {
		return errors.New("epzero: vectors length must equal len(labels)*dim")
	}
	if n == 0 {
		return nil
	}
	if dim == 0 {
		return errors.New("epzero: dimension must be positive")
	}
	cLabels := make([]C.uint64_t, n)
	for i, l := range labels {
		cLabels[i] = C.uint64_t(l)
	}
	var cTexts []*C.char
	var cTextsPtr **C.char
	if len(texts) == n {
		cTexts = make([]*C.char, n)
		for i, txt := range texts {
			if txt != "" {
				cTexts[i] = C.CString(txt)
			}
		}
		defer func() {
			for _, p := range cTexts {
				if p != nil {
					C.free(unsafe.Pointer(p))
				}
			}
		}()
		cTextsPtr = &cTexts[0]
	}
	var cMetas []*C.char
	var cMetasPtr **C.char
	if len(metadatas) == n {
		cMetas = make([]*C.char, n)
		for i, m := range metadatas {
			if m != "" {
				cMetas[i] = C.CString(m)
			}
		}
		defer func() {
			for _, p := range cMetas {
				if p != nil {
					C.free(unsafe.Pointer(p))
				}
			}
		}()
		cMetasPtr = &cMetas[0]
	}
	rc := C.epzero_store_upsert_batch(
		s.ptr,
		C.size_t(n),
		&cLabels[0],
		(*C.float)(unsafe.Pointer(&vectors[0])),
		C.uint32_t(dim),
		cTextsPtr,
		cMetasPtr,
	)
	if rc != C.EPZERO_OK {
		return lastError("epzero_store_upsert_batch failed", rc)
	}
	return nil
}

// Remove deletes label from dense, BM25, and metadata stores.
func (s *Store) Remove(label uint64) error {
	if s.ptr == nil {
		return errors.New("epzero: store closed")
	}
	if rc := C.epzero_store_remove(s.ptr, C.uint64_t(label)); rc != C.EPZERO_OK {
		return lastError("epzero_store_remove failed", rc)
	}
	return nil
}

// SearchDense performs dense vector search.
func (s *Store) SearchDense(query []float32, k int, ef uint32) ([]Hit, error) {
	if s.ptr == nil {
		return nil, errors.New("epzero: store closed")
	}
	if k <= 0 || len(query) == 0 {
		return nil, nil
	}
	labels := make([]C.uint64_t, k)
	scores := make([]C.float, k)
	var count C.size_t
	rc := C.epzero_store_search_dense(s.ptr, (*C.float)(unsafe.Pointer(&query[0])), C.uint32_t(len(query)), C.size_t(k), C.uint32_t(ef), &labels[0], &scores[0], &count)
	if rc != C.EPZERO_OK {
		return nil, lastError("epzero_store_search_dense failed", rc)
	}
	n := int(count)
	out := make([]Hit, n)
	for i := 0; i < n; i++ {
		out[i] = Hit{Label: uint64(labels[i]), Score: float32(scores[i])}
	}
	return out, nil
}

// SearchHybrid performs dense + BM25 RRF hybrid search.
func (s *Store) SearchHybrid(query []float32, queryText string, k int, ef uint32, vecWeight, textWeight, rrfK float64) ([]Hit, error) {
	if s.ptr == nil {
		return nil, errors.New("epzero: store closed")
	}
	if k <= 0 {
		return nil, nil
	}
	var qPtr *C.float
	var qDim C.uint32_t
	if len(query) > 0 {
		qPtr = (*C.float)(unsafe.Pointer(&query[0]))
		qDim = C.uint32_t(len(query))
	}
	var cText *C.char
	if queryText != "" {
		cText = C.CString(queryText)
		defer C.free(unsafe.Pointer(cText))
	}
	labels := make([]C.uint64_t, k)
	scores := make([]C.float, k)
	var count C.size_t
	rc := C.epzero_store_search_hybrid(
		s.ptr, qPtr, qDim, cText,
		C.size_t(k), C.uint32_t(ef),
		C.double(vecWeight), C.double(textWeight), C.double(rrfK),
		&labels[0], &scores[0], &count,
	)
	if rc != C.EPZERO_OK {
		return nil, lastError("epzero_store_search_hybrid failed", rc)
	}
	n := int(count)
	out := make([]Hit, n)
	for i := 0; i < n; i++ {
		out[i] = Hit{Label: uint64(labels[i]), Score: float32(scores[i])}
	}
	return out, nil
}

// MetadataJSON returns the stored metadata JSON for label.
func (s *Store) MetadataJSON(label uint64) (string, error) {
	if s.ptr == nil {
		return "", errors.New("epzero: store closed")
	}
	raw := C.epzero_store_get_metadata_json(s.ptr, C.uint64_t(label))
	if raw == nil {
		return "", lastError("epzero_store_get_metadata_json failed", C.EPZERO_ERR_NOT_FOUND)
	}
	defer C.epzero_string_free(raw)
	return C.GoString(raw), nil
}

// Count returns the number of live documents in the store.
func (s *Store) Count() int {
	if s.ptr == nil {
		return 0
	}
	return int(C.epzero_store_count(s.ptr))
}

// Flush fsyncs pending WAL records.
func (s *Store) Flush() error {
	if s.ptr == nil {
		return errors.New("epzero: store closed")
	}
	if rc := C.epzero_store_flush(s.ptr); rc != C.EPZERO_OK {
		return lastError("epzero_store_flush failed", rc)
	}
	return nil
}

// Compact rewrites snapshots and truncates WAL files.
func (s *Store) Compact() error {
	if s.ptr == nil {
		return errors.New("epzero: store closed")
	}
	if rc := C.epzero_store_compact(s.ptr); rc != C.EPZERO_OK {
		return lastError("epzero_store_compact failed", rc)
	}
	return nil
}

// HealthJSON returns a JSON report summarizing store health and in-degree stats.
func (s *Store) HealthJSON() (string, error) {
	if s.ptr == nil {
		return "", errors.New("epzero: store closed")
	}
	raw := C.epzero_store_health_json(s.ptr)
	if raw == nil {
		return "", lastError("epzero_store_health_json failed", C.EPZERO_ERR_INTERNAL)
	}
	defer C.epzero_string_free(raw)
	return C.GoString(raw), nil
}

// Close closes and frees the store handle.
func (s *Store) Close() {
	if s.ptr != nil {
		C.epzero_store_close(s.ptr)
		s.ptr = nil
	}
}
