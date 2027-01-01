//go:build integration

// End-to-end test against real epzero-node processes:
//
//	EPZERO_NODE_BIN=/path/to/epzero-node go test -tags integration ./router -v
package router

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"math/rand"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"syscall"
	"testing"
	"time"
)

const dim = 32

type proc struct {
	name, addr, dir string
	cmd             *exec.Cmd
}

func freePort(t *testing.T) int {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port
}

func (p *proc) start(t *testing.T, bin, tokenFile string) {
	p.cmd = exec.Command(bin, "--listen", p.addr, "--name", p.name, "--data", p.dir, "--dim", fmt.Sprint(dim),
		"--metric", "l2", "--max", "20000", "--token-file", tokenFile, "--sync", "always")
	p.cmd.Stderr = os.Stderr
	if err := p.cmd.Start(); err != nil {
		t.Fatal(err)
	}
}

func (p *proc) kill() {
	p.cmd.Process.Signal(syscall.SIGKILL)
	p.cmd.Wait()
}

func randomVectors(n int, seed int64) [][]float32 {
	rng := rand.New(rand.NewSource(seed))
	centers := make([][]float32, 16)
	for i := range centers {
		centers[i] = make([]float32, dim)
		for d := range centers[i] {
			centers[i][d] = float32(rng.NormFloat64())
		}
	}
	out := make([][]float32, n)
	for i := range out {
		c := centers[rng.Intn(len(centers))]
		out[i] = make([]float32, dim)
		for d := range out[i] {
			out[i][d] = c[d] + 0.3*float32(rng.NormFloat64())
		}
	}
	return out
}

func l2(a, b []float32) float32 {
	var s float32
	for i := range a {
		d := a[i] - b[i]
		s += d * d
	}
	return s
}

func exactTopK(data map[uint64][]float32, q []float32, k int) []uint64 {
	type pair struct {
		label uint64
		d     float32
	}
	all := make([]pair, 0, len(data))
	for l, v := range data {
		all = append(all, pair{l, l2(q, v)})
	}
	sort.Slice(all, func(i, j int) bool { return all[i].d < all[j].d })
	out := make([]uint64, 0, k)
	for i := 0; i < k && i < len(all); i++ {
		out = append(out, all[i].label)
	}
	return out
}

func waitFor(t *testing.T, what string, timeout time.Duration, ok func() bool) {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if ok() {
			return
		}
		time.Sleep(200 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func TestClusterFailoverAndRecovery(t *testing.T) {
	bin := os.Getenv("EPZERO_NODE_BIN")
	if bin == "" {
		t.Skip("set EPZERO_NODE_BIN to the epzero-node binary")
	}
	base := t.TempDir()
	tokenFile := filepath.Join(base, "token")
	os.WriteFile(tokenFile, []byte("test-token\n"), 0o600)

	procs := make([]*proc, 3)
	var nodes []NodeConfig
	for i := range procs {
		p := &proc{name: fmt.Sprintf("node%d", i+1), addr: fmt.Sprintf("127.0.0.1:%d", freePort(t)),
			dir: filepath.Join(base, fmt.Sprintf("node%d", i+1))}
		p.start(t, bin, tokenFile)
		defer p.kill()
		procs[i] = p
		nodes = append(nodes, NodeConfig{Name: p.name, Addr: p.addr})
	}

	r, err := New(Config{Nodes: nodes, Dim: dim, Token: "test-token", StatePath: filepath.Join(base, "router.json"),
		HealthInterval: 200 * time.Millisecond, Logger: slog.New(slog.NewTextHandler(os.Stderr, nil))})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go r.Run(ctx)
	waitFor(t, "all replicas in sync", 20*time.Second, func() bool {
		for _, s := range r.View().Shards {
			if !s.ReplicaInSync {
				return false
			}
		}
		return true
	})

	// Load 3,000 vectors.
	vectors := randomVectors(4000, 1)
	data := map[uint64][]float32{}
	upsert := func(lo, hi int) *WriteResult {
		var labels []uint64
		var flat []float32
		for i := lo; i < hi; i++ {
			labels = append(labels, uint64(i))
			flat = append(flat, vectors[i]...)
			data[uint64(i)] = vectors[i]
		}
		res, err := r.Upsert(ctx, labels, flat)
		if err != nil {
			t.Fatalf("upsert %d..%d: %v", lo, hi, err)
		}
		return res
	}
	for lo := 0; lo < 3000; lo += 250 {
		if res := upsert(lo, lo+250); !res.Replicated {
			t.Fatalf("healthy cluster write was not replicated")
		}
	}

	recall := func() float64 {
		queries := randomVectors(50, 7)
		hits := 0
		for _, q := range queries {
			res, err := r.Search(ctx, q, 10, 128)
			if err != nil {
				t.Fatal(err)
			}
			truth := map[uint64]bool{}
			for _, l := range exactTopK(data, q, 10) {
				truth[l] = true
			}
			for _, h := range res.Hits {
				if truth[h.Label] {
					hits++
				}
			}
		}
		return float64(hits) / float64(len(queries)*10)
	}
	if got := recall(); got < 0.95 {
		t.Fatalf("recall %.3f before failure", got)
	}

	// Kill node2 without warning. Every shard still has a copy, so searches stay complete.
	victim := procs[1]
	victim.kill()
	// Marking the node down and promoting its replicas are separate steps a few milliseconds apart, so
	// wait for the failover itself: checking the primaries right after "down" raced the promotion on CI.
	waitFor(t, "node2 marked down and its shards failed over", 10*time.Second, func() bool {
		if r.isUp("node2") {
			return false
		}
		for _, s := range r.View().Shards {
			if s.Primary == "node2" {
				return false
			}
		}
		return true
	})
	if got := recall(); got < 0.95 {
		t.Fatalf("recall %.3f with a node down", got)
	}
	// A quorum write (epzero-router's default) is refused for the shards that lost a copy, before the
	// primary applies it.
	refused := false
	for label := uint64(900000); label < 900012; label++ {
		if _, err := r.UpsertWith(ctx, []uint64{label}, vectors[0], WriteConcernQuorum); errors.Is(err, ErrInsufficientISR) {
			refused = true
			break
		} else if err != nil {
			t.Fatalf("quorum write: %v", err)
		}
		if err := func() error { _, err := r.Remove(ctx, label); return err }(); err != nil {
			t.Fatal(err)
		}
	}
	if !refused {
		t.Fatal("no quorum write was refused with a node down")
	}
	// Writes that accept one copy keep working.
	upsert(3000, 3500)

	// Bring it back: it recovers from its log, rejoins as a replica and catches up.
	victim.start(t, bin, tokenFile)
	waitFor(t, "node2 back and every replica in sync", 60*time.Second, func() bool {
		if !r.isUp("node2") {
			return false
		}
		for _, s := range r.View().Shards {
			if !s.ReplicaInSync || s.ReplicaLSN != s.PrimaryLSN {
				return false
			}
		}
		return true
	})
	upsert(3500, 4000)
	if got := recall(); got < 0.95 {
		t.Fatalf("recall %.3f after recovery", got)
	}

	// Nothing acknowledged was lost: every label is its own nearest neighbour.
	for label := uint64(0); label < 4000; label += 97 {
		res, err := r.Search(ctx, data[label], 1, 64)
		if err != nil || len(res.Hits) == 0 || res.Hits[0].Label != label || math.Abs(float64(res.Hits[0].Distance)) > 1e-4 {
			t.Fatalf("label %d missing after failover/recovery: %+v %v", label, res, err)
		}
	}
	// Shard sizes come from the periodic status poll, so allow one refresh.
	waitFor(t, "status to report all 4000 vectors", 5*time.Second, func() bool {
		var total uint64
		for _, s := range r.View().Shards {
			total += s.Vectors
		}
		return total == 4000
	})
	t.Logf("events:\n%v", r.View().Events)
}

func TestSidecarWalCrashRecoveryAndCompact(t *testing.T) {
	bin := os.Getenv("EPZERO_NODE_BIN")
	if bin == "" {
		t.Skip("set EPZERO_NODE_BIN to the epzero-node binary")
	}
	base := t.TempDir()
	tokenFile := filepath.Join(base, "token")
	os.WriteFile(tokenFile, []byte("test-token\n"), 0o600)

	procs := make([]*proc, 3)
	var nodes []NodeConfig
	for i := range procs {
		p := &proc{name: fmt.Sprintf("node%d", i+1), addr: fmt.Sprintf("127.0.0.1:%d", freePort(t)),
			dir: filepath.Join(base, fmt.Sprintf("node%d", i+1))}
		p.start(t, bin, tokenFile)
		defer p.kill()
		procs[i] = p
		nodes = append(nodes, NodeConfig{Name: p.name, Addr: p.addr})
	}

	r, err := New(Config{Nodes: nodes, Dim: dim, Token: "test-token", StatePath: filepath.Join(base, "router.json"),
		HealthInterval: 200 * time.Millisecond, Logger: slog.New(slog.NewTextHandler(os.Stderr, nil))})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go r.Run(ctx)
	waitFor(t, "all replicas in sync", 20*time.Second, func() bool {
		for _, s := range r.View().Shards {
			if !s.ReplicaInSync {
				return false
			}
		}
		return true
	})

	// Reconcile the same replica repeatedly as happens on overlapping node-up
	// events. Poll the actual node instead of accepting a cached router status.
	sh := r.View().Shards[0]
	replica := r.nodes[sh.Replica].client
	for i := 0; i < 32; i++ {
		if err := replica.Assign(ctx, Assignment{Shard: sh.ID, Epoch: sh.Epoch, Role: RoleReplica, Peer: r.nodes[sh.Primary].cfg.Addr}); err != nil {
			t.Fatal(err)
		}
	}
	waitFor(t, "replica after repeated assignment", 20*time.Second, func() bool {
		status, err := replica.Status(ctx)
		if err != nil {
			return false
		}
		for _, copy := range status.Shards {
			if copy.Shard == sh.ID {
				return copy.InSync && copy.Epoch == sh.Epoch
			}
		}
		return false
	})

	// Upsert sparse and binary items across all shards; verify sidecars.wal records them.
	sparseItems := []SparseItem{
		{Label: 101, Indices: []uint32{1, 5, 9}, Values: []float32{2.0, 1.0, 0.5}},
		{Label: 102, Indices: []uint32{2, 6, 10}, Values: []float32{1.5, 3.0, 0.5}},
		{Label: 103, Indices: []uint32{3, 7, 11}, Values: []float32{1.0, 1.0, 4.0}},
	}
	if res, err := r.UpsertSparse(ctx, sparseItems); err != nil || !res.Replicated {
		t.Fatalf("UpsertSparse: res=%+v err=%v", res, err)
	}

	binVecs := randomVectors(3, 99)
	flatBin := make([]float32, 0, 3*dim)
	for _, v := range binVecs {
		flatBin = append(flatBin, v...)
	}
	if res, err := r.UpsertBinary(ctx, []uint64{101, 102, 103}, flatBin); err != nil || !res.Replicated {
		t.Fatalf("UpsertBinary: res=%+v err=%v", res, err)
	}

	// Confirm sidecars.wal is non-empty on disk (append-only WAL active, not full snapshot rewrite).
	walFiles, _ := filepath.Glob(filepath.Join(base, "node*", "shard-*", "sidecars.wal"))
	nonEmptyWals := 0
	for _, f := range walFiles {
		if info, err := os.Stat(f); err == nil && info.Size() > 0 {
			nonEmptyWals++
		}
	}
	if nonEmptyWals == 0 {
		t.Fatalf("expected non-empty sidecars.wal files after sidecar writes, found %v", walFiles)
	}

	// Crash node2 with SIGKILL, verify failover + search survives, then restart node2 to replay sidecars.wal.
	procs[1].kill()
	waitFor(t, "node2 down and failed over", 10*time.Second, func() bool {
		if r.isUp("node2") {
			return false
		}
		for _, s := range r.View().Shards {
			if s.Primary == "node2" {
				return false
			}
		}
		return true
	})

	spRes, err := r.SearchSparse(ctx, []uint32{3, 7, 11}, []float32{1.0, 1.0, 4.0}, 3, nil)
	if err != nil || len(spRes.Hits) == 0 || spRes.Hits[0].Label != 103 {
		t.Fatalf("SearchSparse during outage: res=%+v err=%v", spRes, err)
	}
	binRes, err := r.SearchBinary(ctx, binVecs[1], 3, 64, nil)
	if err != nil || len(binRes.Hits) == 0 || binRes.Hits[0].Label != 102 {
		t.Fatalf("SearchBinary during outage: res=%+v err=%v", binRes, err)
	}

	// Append torn garbage to node2's sidecars.wal before restarting it to verify torn-tail recovery.
	node2Wals, _ := filepath.Glob(filepath.Join(procs[1].dir, "shard-*", "sidecars.wal"))
	for _, wf := range node2Wals {
		f, err := os.OpenFile(wf, os.O_WRONLY|os.O_APPEND, 0o644)
		if err == nil {
			f.Write([]byte{0x7f, 0x00, 0x00, 0x00, 0xde, 0xad})
			f.Close()
		}
	}

	procs[1].start(t, bin, tokenFile)
	waitFor(t, "node2 rejoined and replicas in sync", 30*time.Second, func() bool {
		if !r.isUp("node2") {
			return false
		}
		for _, s := range r.View().Shards {
			if !s.ReplicaInSync {
				return false
			}
		}
		return true
	})

	// Remove label 103 (logs SIDECAR_REMOVE) and compact all shards (checkpoints snapshots + truncates sidecars.wal).
	if _, err := r.Remove(ctx, 103); err != nil {
		t.Fatalf("Remove 103: %v", err)
	}
	if _, err := r.Compact(ctx, -1, 0, false); err != nil {
		t.Fatalf("Compact: %v", err)
	}

	spRes, err = r.SearchSparse(ctx, []uint32{3, 7, 11}, []float32{1.0, 1.0, 4.0}, 3, nil)
	if err != nil {
		t.Fatalf("SearchSparse after remove+compact: %v", err)
	}
	for _, h := range spRes.Hits {
		if h.Label == 103 {
			t.Fatalf("label 103 still present in sparse index after remove+compact")
		}
	}
	spRes, err = r.SearchSparse(ctx, []uint32{2, 6, 10}, []float32{1.5, 3.0, 0.5}, 3, nil)
	if err != nil || len(spRes.Hits) == 0 || spRes.Hits[0].Label != 102 {
		t.Fatalf("SearchSparse for 102 after compact: res=%+v err=%v", spRes, err)
	}
}
