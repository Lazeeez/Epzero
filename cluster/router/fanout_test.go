//go:build !js

package router

import (
	"context"
	"errors"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type fanoutNode struct {
	stubNode
	active  atomic.Int32
	maximum atomic.Int32
	fail    atomic.Bool
}

func (s *fanoutNode) Search(_ context.Context, shard int, _ []float32, k, ef int) (*ShardReply, error) {
	n := s.active.Add(1)
	defer s.active.Add(-1)
	for prev := s.maximum.Load(); n > prev; prev = s.maximum.Load() {
		if s.maximum.CompareAndSwap(prev, n) {
			break
		}
	}
	time.Sleep(time.Millisecond)
	if shard == 1 && s.fail.Load() {
		return nil, errors.New("offline")
	}
	return &ShardReply{Hits: []NodeHit{{Label: uint64(32 - shard), Distance: 1}, {Label: uint64(100 + shard), Distance: 2}}}, nil
}

func TestBoundedFanoutAndCompleteResults(t *testing.T) {
	node := &fanoutNode{}
	r, err := New(Config{
		Nodes: []NodeConfig{{Name: "a", Addr: "a"}, {Name: "b", Addr: "b"}},
		Dim:   2, Shards: 32, SearchFanout: 3, Consistency: Strong,
		Dial: func(NodeConfig) (Node, error) { return node, nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	r.leading.Store(true)
	r.checkAll(context.Background())
	query := []float32{1, 0}
	result, err := r.Search(context.Background(), query, 3, 32)
	if err != nil {
		t.Fatal(err)
	}
	if node.maximum.Load() > 3 || len(result.Hits) != 3 || result.Partial || len(result.Shards) != 32 {
		t.Fatalf("fanout=%d result=%+v", node.maximum.Load(), result)
	}
	for i, hit := range result.Hits {
		if hit.Label != uint64(i+1) {
			t.Fatalf("unstable ordering: %+v", result.Hits)
		}
	}
	node.fail.Store(true)
	res := post(r.Handler(), "/v1/search", `{"vector":[1,0],"require_complete":true}`, "")
	if res.Code != http.StatusServiceUnavailable {
		t.Fatalf("status %d %s", res.Code, res.Body.String())
	}
	res = post(r.Handler(), "/v1/search", `{"vector":[1,0]}`, "")
	if res.Code != http.StatusOK || !strings.Contains(res.Body.String(), `"partial":true`) {
		t.Fatal(res.Body.String())
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err = r.Search(ctx, query, 1, 64); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
