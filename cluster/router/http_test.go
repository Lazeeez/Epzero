//go:build !js

package router

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// The HTTP layer's validation and auth, without any data nodes (the router connects lazily).
func newTestRouter(t *testing.T) http.Handler {
	t.Helper()
	r, err := New(Config{
		Nodes: []NodeConfig{{Name: "a", Addr: "127.0.0.1:1"}, {Name: "b", Addr: "127.0.0.1:2"}},
		Dim:   4,
		Token: "secret",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	return r.Handler()
}

func post(h http.Handler, path, body, token string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestWritesNeedTheToken(t *testing.T) {
	h := newTestRouter(t)
	for _, path := range []string{"/v1/upsert", "/v1/remove", "/v1/chaos/crash"} {
		for _, token := range []string{"", "wrong", "secre", "secret2"} {
			if rec := post(h, path, `{}`, token); rec.Code != http.StatusUnauthorized {
				t.Errorf("%s with token %q: got %d, want 401", path, token, rec.Code)
			}
		}
	}
}

func TestUpsertRejectsMisshapenVectors(t *testing.T) {
	h := newTestRouter(t)
	cases := map[string]string{
		// 3 + 5 values = 8 = 2 x 4: the total is right, each vector is wrong.
		"mismatched lengths": `{"labels":[1,2],"vectors":[[1,2,3],[1,2,3,4,5]]}`,
		"wrong dimension":    `{"labels":[1],"vectors":[[1,2,3]]}`,
		"count mismatch":     `{"labels":[1,2],"vectors":[[1,2,3,4]]}`,
		"empty":              `{"labels":[],"vectors":[]}`,
		"not json":           `{"labels":`,
	}
	for name, body := range cases {
		if rec := post(h, "/v1/upsert", body, "secret"); rec.Code != http.StatusBadRequest {
			t.Errorf("%s: got %d, want 400 (%s)", name, rec.Code, rec.Body.String())
		}
	}
}

func TestSearchRejectsWrongDimensionAndOversizedBodies(t *testing.T) {
	h := newTestRouter(t)
	if rec := post(h, "/v1/search", `{"vector":[1,2,3],"k":10}`, ""); rec.Code == http.StatusOK {
		t.Errorf("wrong dimension accepted")
	}
	huge := `{"vector":[` + strings.Repeat("1,", 1<<20) + `1]}` // > the 1 MiB body limit
	if rec := post(h, "/v1/search", huge, ""); rec.Code != http.StatusBadRequest {
		t.Errorf("oversized body: got %d, want 400", rec.Code)
	}
}

func TestAdminAndMultiModalAuthAndValidation(t *testing.T) {
	h := newTestRouter(t)
	// Admin & multi-modal write endpoints must enforce bearer token auth.
	getReq := httptest.NewRequest(http.MethodGet, "/v1/admin/health", nil)
	getRec := httptest.NewRecorder()
	h.ServeHTTP(getRec, getReq)
	if getRec.Code != http.StatusUnauthorized {
		t.Errorf("GET /v1/admin/health without token: got %d, want 401", getRec.Code)
	}
	// Missing "Bearer " prefix must be rejected even if the raw token matches.
	rawReq := httptest.NewRequest(http.MethodPost, "/v1/admin/compact", strings.NewReader(`{}`))
	rawReq.Header.Set("Authorization", "secret")
	rawRec := httptest.NewRecorder()
	h.ServeHTTP(rawRec, rawReq)
	if rawRec.Code != http.StatusUnauthorized {
		t.Errorf("missing Bearer prefix: got %d, want 401", rawRec.Code)
	}
	for _, path := range []string{
		"/v1/admin/compact",
		"/v1/admin/retrain-nav",
		"/v1/admin/refine-links",
		"/v1/sparse/upsert",
		"/v1/multivector/upsert",
		"/v1/binary/upsert",
	} {
		if rec := post(h, path, `{}`, ""); rec.Code != http.StatusUnauthorized {
			t.Errorf("%s without token: got %d, want 401", path, rec.Code)
		}
	}
	// Empty POST bodies on admin endpoints must not fail with 400 EOF.
	for _, path := range []string{"/v1/admin/compact", "/v1/admin/retrain-nav", "/v1/admin/refine-links"} {
		if rec := post(h, path, "", "secret"); rec.Code == http.StatusBadRequest {
			t.Errorf("%s with empty body returned 400: %s", path, rec.Body.String())
		}
	}
	// Invalid write_concern rejected with 400.
	if rec := post(h, "/v1/upsert", `{"labels":[1],"vectors":[[1,2,3,4]],"write_concern":"bogus"}`, "secret"); rec.Code != http.StatusBadRequest {
		t.Errorf("bad write_concern: got %d, want 400", rec.Code)
	}
	// Empty sparse / multivector searches rejected with 400.
	if rec := post(h, "/v1/sparse/search", `{"indices":[1],"values":[1,2]}`, ""); rec.Code != http.StatusBadRequest {
		t.Errorf("mismatched sparse query: got %d, want 400", rec.Code)
	}
	if rec := post(h, "/v1/multivector/search", `{"num_tokens":2,"query_tokens":[1,2,3]}`, ""); rec.Code != http.StatusBadRequest {
		t.Errorf("bad multivector query: got %d, want 400", rec.Code)
	}
	if rec := post(h, "/v1/binary/search", `{"vector":[1,2,3]}`, ""); rec.Code != http.StatusBadRequest {
		t.Errorf("wrong-dim binary query: got %d, want 400", rec.Code)
	}
	if _, err := DialGRPC(NodeConfig{Name: "x", Addr: "127.0.0.1:1", TLSCA: "/nonexistent/ca.pem"}); err == nil {
		t.Errorf("DialGRPC with missing TLSCA should fail")
	}
}

func TestRawProtoWireCodecsRoundTrip(t *testing.T) {
	// Verify protobuf3 wire encoding/decoding for HealthReply and WriteReply.
	var b []byte
	b = appendU64(b, 1, 1234)
	b = appendU64(b, 2, 56)
	h, err := decodeHealthReply(b)
	if err != nil || h.Live != 1234 || h.Deleted != 56 {
		t.Fatalf("decodeHealthReply: got %+v err=%v", h, err)
	}
	var wb []byte
	wb = appendU64(wb, 1, 99)
	wb = appendBool(wb, 2, true)
	lsn, rep, err := decodeWriteReply(wb)
	if err != nil || lsn != 99 || !rep {
		t.Fatalf("decodeWriteReply: got lsn=%d rep=%v err=%v", lsn, rep, err)
	}
}

type stubNode struct {
	mu      sync.Mutex
	status  NodeStatus
	assigns []Assignment
}

func (s *stubNode) Status(context.Context) (*NodeStatus, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cp := s.status
	cp.Shards = append([]ShardStatus(nil), s.status.Shards...)
	return &cp, nil
}
func (s *stubNode) Assign(_ context.Context, a Assignment) error {
	s.mu.Lock()
	s.assigns = append(s.assigns, a)
	s.mu.Unlock()
	return nil
}
func (s *stubNode) Search(context.Context, int, []float32, int, int) (*ShardReply, error) {
	return &ShardReply{}, nil
}
func (s *stubNode) Upsert(context.Context, int, uint64, []uint64, []float32) (bool, error) {
	return true, nil
}
func (s *stubNode) Remove(context.Context, int, uint64, uint64) (bool, error) { return true, nil }
func (s *stubNode) Crash(context.Context, string) error                       { return nil }
func (s *stubNode) Close() error                                              { return nil }

func TestCheckReconcilesRoleAndEpochDrift(t *testing.T) {
	stubs := map[string]*stubNode{
		"a": {status: NodeStatus{StartedUnixMs: 1000, Shards: []ShardStatus{
			{Shard: 0, Role: RolePrimary, Epoch: 1},
			{Shard: 1, Role: RoleReplica, Epoch: 1},
		}}},
		"b": {status: NodeStatus{StartedUnixMs: 1000, Shards: []ShardStatus{
			{Shard: 0, Role: RoleReplica, Epoch: 1},
			{Shard: 1, Role: RolePrimary, Epoch: 1},
		}}},
	}
	r, err := New(Config{
		Nodes: []NodeConfig{{Name: "a", Addr: "a"}, {Name: "b", Addr: "b"}},
		Dim:   4,
		Dial:  func(nc NodeConfig) (Node, error) { return stubs[nc.Name], nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	r.leading.Store(true)
	ctx := context.Background()
	r.checkAll(ctx) // marks both up and runs initial reconcile
	stubs["a"].mu.Lock()
	stubs["a"].assigns = nil
	// Simulate a dropped Assign on node "a": shard 0 drifted to stale epoch / wrong role.
	stubs["a"].status.Shards = []ShardStatus{
		{Shard: 0, Role: RoleReplica, Epoch: 0},
		{Shard: 1, Role: RoleReplica, Epoch: 1},
	}
	stubs["a"].mu.Unlock()

	r.check(ctx, r.nodes["a"])

	stubs["a"].mu.Lock()
	got := len(stubs["a"].assigns)
	stubs["a"].mu.Unlock()
	if got == 0 {
		t.Fatal("expected check() to reconcile drifted shard role/epoch on node a")
	}
}
