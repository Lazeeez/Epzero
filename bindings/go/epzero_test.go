package epzero

import (
	"encoding/json"
	"path/filepath"
	"testing"
)

func TestVersionAndStandaloneIndex(t *testing.T) {
	if CAPIVersion() != 1 {
		t.Fatalf("expected C API version 1, got %d", CAPIVersion())
	}
	if Version() == "" {
		t.Fatal("expected non-empty Version()")
	}

	idx, err := NewIndex(4, MetricCosine, 128, 16, 100)
	if err != nil {
		t.Fatalf("NewIndex failed: %v", err)
	}
	defer idx.Close()

	vecs := map[uint64][]float32{
		10: {1, 0, 0, 0},
		20: {0, 1, 0, 0},
		30: {0, 0, 1, 0},
	}
	for id, v := range vecs {
		if err := idx.Add(id, v); err != nil {
			t.Fatalf("Add(%d) failed: %v", id, err)
		}
	}
	if idx.Size() != 3 {
		t.Fatalf("expected size 3, got %d", idx.Size())
	}

	hits, err := idx.Search([]float32{0.98, 0.05, 0, 0}, 2, 32)
	if err != nil {
		t.Fatalf("Search failed: %v", err)
	}
	if len(hits) == 0 || hits[0].Label != 10 {
		t.Fatalf("expected top hit 10, got %+v", hits)
	}

	statsRaw, err := idx.InDegreeStatsJSON()
	if err != nil {
		t.Fatalf("InDegreeStatsJSON failed: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal([]byte(statsRaw), &parsed); err != nil {
		t.Fatalf("invalid stats JSON %q: %v", statsRaw, err)
	}

	if _, err := idx.RepairTail(2, 32); err != nil {
		t.Fatalf("RepairTail failed: %v", err)
	}

	savePath := filepath.Join(t.TempDir(), "idx.epz")
	if err := idx.Save(savePath); err != nil {
		t.Fatalf("Save failed: %v", err)
	}

	reloaded, err := LoadIndex(savePath, 4)
	if err != nil {
		t.Fatalf("LoadIndex failed: %v", err)
	}
	defer reloaded.Close()
	if reloaded.Size() != 3 {
		t.Fatalf("reloaded size mismatch: %d", reloaded.Size())
	}
}

func TestInvalidBatchLeavesStoreUnchanged(t *testing.T) {
	store, err := OpenStore(t.TempDir(), 4, MetricCosine, 64, 16, 100, SyncAlways, true)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	labels := []uint64{1, 2}
	vectors := []float32{1, 0, 0, 0, 0, 1, 0, 0}
	if store.UpsertBatch(labels, nil, 0, nil, nil) == nil ||
		store.UpsertBatch(labels, vectors, 4, []string{"one"}, nil) == nil ||
		store.UpsertBatch(labels, vectors, 4, nil, []string{"{}"}) == nil ||
		store.UpsertBatch(nil, vectors, 4, nil, nil) == nil {
		t.Fatal("accepted inconsistent input")
	}
	if store.Count() != 0 {
		t.Fatal("invalid batch wrote rows")
	}
	if err := store.UpsertBatch(labels, vectors, 4, nil, nil); err != nil {
		t.Fatal(err)
	}
}

func TestDurableHybridStoreLifecycle(t *testing.T) {
	dir := t.TempDir()
	store, err := OpenStore(dir, 4, MetricCosine, 64, 16, 100, SyncAlways, true)
	if err != nil {
		t.Fatalf("OpenStore failed: %v", err)
	}

	if err := store.Upsert(1, []float32{1, 0, 0, 0}, "checkout error ERR_DML_OOM_4096", `{"file":"VramBudgetRouter.cs"}`); err != nil {
		t.Fatalf("Upsert 1 failed: %v", err)
	}
	if err := store.Upsert(2, []float32{0.95, 0.3, 0, 0}, "general architecture overview", `{"file":"arch.md"}`); err != nil {
		t.Fatalf("Upsert 2 failed: %v", err)
	}
	if err := store.Flush(); err != nil {
		t.Fatalf("Flush failed: %v", err)
	}

	hits, err := store.SearchHybrid([]float32{0.95, 0.3, 0, 0}, "ERR_DML_OOM_4096", 2, 32, 1.0, 2.0, 60.0)
	if err != nil {
		t.Fatalf("SearchHybrid failed: %v", err)
	}
	if len(hits) == 0 || hits[0].Label != 1 {
		t.Fatalf("expected BM25 boost to rank label 1 first, got %+v", hits)
	}

	meta, err := store.MetadataJSON(1)
	if err != nil || meta != `{"file":"VramBudgetRouter.cs"}` {
		t.Fatalf("unexpected metadata %q err=%v", meta, err)
	}

	health, err := store.HealthJSON()
	if err != nil || health == "" {
		t.Fatalf("HealthJSON failed: %v", err)
	}
	store.Close()

	// Reopen and verify WAL recovery + compaction + removal
	reopened, err := OpenStore(dir, 4, MetricCosine, 64, 16, 100, SyncBatch, true)
	if err != nil {
		t.Fatalf("Reopen failed: %v", err)
	}
	defer reopened.Close()
	if reopened.Count() != 2 {
		t.Fatalf("expected 2 recovered docs, got %d", reopened.Count())
	}
	if err := reopened.Remove(2); err != nil {
		t.Fatalf("Remove failed: %v", err)
	}
	if err := reopened.Compact(); err != nil {
		t.Fatalf("Compact failed: %v", err)
	}
	if reopened.Count() != 1 {
		t.Fatalf("expected 1 doc after compact, got %d", reopened.Count())
	}

	// Verify batch upsert in a single C FFI call
	batchErr := reopened.UpsertBatch(
		[]uint64{10, 11},
		[]float32{0, 0, 1, 0, 0, 0, 0, 1},
		4,
		[]string{"batch doc alpha", "batch doc beta ERR_BATCH_99"},
		[]string{`{"batch":1}`, `{"batch":2}`},
	)
	if batchErr != nil {
		t.Fatalf("UpsertBatch failed: %v", batchErr)
	}
	if reopened.Count() != 3 {
		t.Fatalf("expected 3 docs after UpsertBatch, got %d", reopened.Count())
	}
	bhits, err := reopened.SearchHybrid([]float32{0, 0, 0, 1}, "ERR_BATCH_99", 2, 32, 1.0, 2.0, 60.0)
	if err != nil || len(bhits) == 0 || bhits[0].Label != 11 {
		t.Fatalf("expected label 11 from UpsertBatch hybrid search, got %+v err=%v", bhits, err)
	}
}
