package epzero

import (
	"os"
	"os/exec"
	"testing"
)

// Run with EPZERO_SQLITE_EXT pointing at an independently built SQLite extension.
func TestSQLiteInteroperability(t *testing.T) {
	ext := os.Getenv("EPZERO_SQLITE_EXT")
	if ext == "" {
		t.Skip("set EPZERO_SQLITE_EXT for the SQLite round trip")
	}
	dir := t.TempDir()
	open := func() *Store {
		t.Helper()
		s, err := OpenStore(dir, 4, MetricCosine, 0, 16, 200, SyncAlways, true)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	const label = 1<<40 + 7
	s := open()
	err := s.UpsertBatch([]uint64{label, 2}, []float32{1, 0, 0, 0, 0, 1, 0, 0}, 4,
		[]string{"first", "second"}, []string{`{"city":"東京"}`, `{"city":"福岡"}`})
	s.Close()
	if err != nil {
		t.Fatal(err)
	}

	// Keep the extension's native library separate from the Go process.
	cmd := exec.Command("python3", "-I", "-c", `
import json, sqlite3, sys
db = sqlite3.connect(":memory:")
db.enable_load_extension(True)
db.load_extension(sys.argv[1])
count = db.execute("SELECT epzero_open('docs', ?, 4, 'cosine', 1)", (sys.argv[2],)).fetchone()[0]
assert count == 2, count
hits = json.loads(db.execute("SELECT epzero_search('docs', '[1,0,0,0]', 2, 32)").fetchone()[0])
label = (1 << 40) + 7
assert hits[0]["id"] == label, hits
db.execute("SELECT epzero_upsert('docs', ?, '[0,0,1,0]', 'replacement', ?)", (label, '{"city":"大阪"}'))
db.execute("SELECT epzero_compact('docs')")
db.execute("SELECT epzero_close('docs')")
db.close()
`, ext, dir)
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH=")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("SQLite: %v\n%s", err, out)
	}

	s = open()
	defer s.Close()
	if s.Count() != 2 {
		t.Fatalf("unexpected count after replacement: %d", s.Count())
	}
	for id, want := range map[uint64]string{label: `{"city":"大阪"}`, 2: `{"city":"福岡"}`} {
		got, err := s.MetadataJSON(id)
		if err != nil || got != want {
			t.Fatalf("metadata for %d: %q, %v", id, got, err)
		}
	}
	hits, err := s.SearchDense([]float32{0, 0, 1, 0}, 2, 32)
	if err != nil || len(hits) != 2 || hits[0].Label != label || hits[0].Score != 0 {
		t.Fatalf("expected exact match after replacement, got %+v, %v", hits, err)
	}
}
