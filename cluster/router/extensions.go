package router

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"
)

// ErrUnsupported indicates a data node implementation (such as the in-memory simulator) does not
// implement an optional maintenance or multi-modal RPC capability.
var ErrUnsupported = errors.New("unsupported by node implementation")

// ShardHealth mirrors epzero.v1.HealthReply for one shard copy.
type ShardHealth struct {
	Shard            int     `json:"shard"`
	Node             string  `json:"node,omitempty"`
	Live             uint64  `json:"live"`
	Deleted          uint64  `json:"deleted"`
	Growth           float32 `json:"growth"`
	NavVarianceBuilt float32 `json:"nav_variance_built"`
	NavVarianceNow   float32 `json:"nav_variance_now"`
	CodeError        float32 `json:"code_error"`
	Advice           string  `json:"advice,omitempty"`
	Error            string  `json:"error,omitempty"`
}

// SparseItem is one sparse vector (SPLADE / BGE-M3 / BM42) routed by label.
type SparseItem struct {
	Label   uint64    `json:"label"`
	Indices []uint32  `json:"indices"`
	Values  []float32 `json:"values"`
}

// MultiVectorItem is one ColBERT / ColPali token-bag document routed by label.
type MultiVectorItem struct {
	Label     uint64    `json:"label"`
	NumTokens int       `json:"num_tokens"`
	Tokens    []float32 `json:"tokens"`
}

// MaintenanceNode is an optional capability interface implemented by gRPC data nodes.
type MaintenanceNode interface {
	Health(ctx context.Context, shard, threads int) (*ShardHealth, error)
	Compact(ctx context.Context, shard int, epoch uint64, threads int, shrink bool) (uint64, error)
	RetrainNav(ctx context.Context, shard int, epoch uint64, navDim, threads int) (uint64, error)
	RefineLinks(ctx context.Context, shard int, epoch uint64, ef int, first uint64, around bool, threads int) (uint64, error)
}

// MultiModalNode is an optional capability interface for sparse, ColBERT multi-vector, and binary shard RPCs.
type MultiModalNode interface {
	UpsertSparse(ctx context.Context, shard int, epoch uint64, items []SparseItem) (bool, error)
	SearchSparse(ctx context.Context, shard int, indices []uint32, values []float32, k int, allowed []uint64) (*ShardReply, error)
	UpsertMultiVector(ctx context.Context, shard int, epoch uint64, items []MultiVectorItem) (bool, error)
	SearchMultiVector(ctx context.Context, shard int, numTokens int, queryTokens []float32, k, candidateDocs int, allowed []uint64) (*ShardReply, error)
	UpsertBinary(ctx context.Context, shard int, epoch uint64, labels []uint64, vectors []float32) (bool, error)
	SearchBinary(ctx context.Context, shard int, query []float32, k, ef int, allowed []uint64) (*ShardReply, error)
}

// ClusterHealth collects online index health diagnostics from every shard's primary.
func (r *Router) ClusterHealth(ctx context.Context, threads int) ([]ShardHealth, error) {
	r.mu.RLock()
	shards := append([]ShardMap(nil), r.shards...)
	r.mu.RUnlock()

	out := make([]ShardHealth, len(shards))
	var wg sync.WaitGroup
	for i, s := range shards {
		wg.Add(1)
		go func(i int, s ShardMap) {
			defer wg.Done()
			h := ShardHealth{Shard: s.ID, Node: s.Primary}
			if !r.isUp(s.Primary) {
				h.Error = "primary down"
				out[i] = h
				return
			}
			mn, ok := r.nodes[s.Primary].client.(MaintenanceNode)
			if !ok {
				h.Error = ErrUnsupported.Error()
				out[i] = h
				return
			}
			cctx, cancel := context.WithTimeout(ctx, 10*time.Second)
			defer cancel()
			rep, err := mn.Health(cctx, s.ID, threads)
			if err != nil {
				h.Error = err.Error()
				out[i] = h
				return
			}
			rep.Shard = s.ID
			rep.Node = s.Primary
			out[i] = *rep
		}(i, s)
	}
	wg.Wait()
	return out, nil
}

// Compact triggers online tombstone compaction on a specific shard (-1 = all shards).
func (r *Router) Compact(ctx context.Context, shard, threads int, shrink bool) (map[int]uint64, error) {
	targets, err := r.targetShards(shard)
	if err != nil {
		return nil, err
	}
	removed := map[int]uint64{}
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup
	for _, s := range targets {
		wg.Add(1)
		go func(s ShardMap) {
			defer wg.Done()
			mn, ok := r.nodes[s.Primary].client.(MaintenanceNode)
			if !ok {
				mu.Lock()
				if firstErr == nil {
					firstErr = fmt.Errorf("shard %d: %w", s.ID, ErrUnsupported)
				}
				mu.Unlock()
				return
			}
			cctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
			defer cancel()
			n, err := mn.Compact(cctx, s.ID, s.Epoch, threads, shrink)
			mu.Lock()
			defer mu.Unlock()
			if err != nil && firstErr == nil {
				firstErr = fmt.Errorf("shard %d: %w", s.ID, err)
				return
			}
			removed[s.ID] = n
		}(s)
	}
	wg.Wait()
	return removed, firstErr
}

// RetrainNav refits SQ8 principal directions in place on a specific shard (-1 = all shards).
func (r *Router) RetrainNav(ctx context.Context, shard, navDim, threads int) (map[int]uint64, error) {
	targets, err := r.targetShards(shard)
	if err != nil {
		return nil, err
	}
	lsns := map[int]uint64{}
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup
	for _, s := range targets {
		wg.Add(1)
		go func(s ShardMap) {
			defer wg.Done()
			mn, ok := r.nodes[s.Primary].client.(MaintenanceNode)
			if !ok {
				mu.Lock()
				if firstErr == nil {
					firstErr = fmt.Errorf("shard %d: %w", s.ID, ErrUnsupported)
				}
				mu.Unlock()
				return
			}
			cctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
			defer cancel()
			lsn, err := mn.RetrainNav(cctx, s.ID, s.Epoch, navDim, threads)
			mu.Lock()
			defer mu.Unlock()
			if err != nil && firstErr == nil {
				firstErr = fmt.Errorf("shard %d: %w", s.ID, err)
				return
			}
			lsns[s.ID] = lsn
		}(s)
	}
	wg.Wait()
	return lsns, firstErr
}

// RefineLinks repairs arrival bias / reconnects graph links on a specific shard (-1 = all shards).
func (r *Router) RefineLinks(ctx context.Context, shard, ef int, first uint64, around bool, threads int) (map[int]uint64, error) {
	targets, err := r.targetShards(shard)
	if err != nil {
		return nil, err
	}
	updated := map[int]uint64{}
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup
	for _, s := range targets {
		wg.Add(1)
		go func(s ShardMap) {
			defer wg.Done()
			mn, ok := r.nodes[s.Primary].client.(MaintenanceNode)
			if !ok {
				mu.Lock()
				if firstErr == nil {
					firstErr = fmt.Errorf("shard %d: %w", s.ID, ErrUnsupported)
				}
				mu.Unlock()
				return
			}
			cctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
			defer cancel()
			n, err := mn.RefineLinks(cctx, s.ID, s.Epoch, ef, first, around, threads)
			mu.Lock()
			defer mu.Unlock()
			if err != nil && firstErr == nil {
				firstErr = fmt.Errorf("shard %d: %w", s.ID, err)
				return
			}
			updated[s.ID] = n
		}(s)
	}
	wg.Wait()
	return updated, firstErr
}

// UpsertSparse routes sparse vectors by label hash to each shard's primary.
func (r *Router) UpsertSparse(ctx context.Context, items []SparseItem) (*WriteResult, error) {
	if len(items) == 0 {
		return nil, errors.New("items must be non-empty")
	}
	groups := map[int][]SparseItem{}
	for _, it := range items {
		if len(it.Indices) != len(it.Values) {
			return nil, fmt.Errorf("label %d: indices and values length mismatch", it.Label)
		}
		sid := ShardOf(it.Label, r.cfg.Shards)
		groups[sid] = append(groups[sid], it)
	}
	res := &WriteResult{Replicated: true}
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup
	for sid, batch := range groups {
		wg.Add(1)
		go func(sid int, batch []SparseItem) {
			defer wg.Done()
			rep, err := r.writeToPrimary(ctx, sid, func(cctx context.Context, client Node, epoch uint64) (bool, error) {
				mm, ok := client.(MultiModalNode)
				if !ok {
					return false, fmt.Errorf("%w: %w", ErrRejected, ErrUnsupported)
				}
				return mm.UpsertSparse(cctx, sid, epoch, batch)
			})
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				if firstErr == nil {
					firstErr = fmt.Errorf("shard %d: %w", sid, err)
				}
				return
			}
			res.Written += len(batch)
			res.Replicated = res.Replicated && rep
		}(sid, batch)
	}
	wg.Wait()
	return res, firstErr
}

// SearchSparse fans out a sparse inner-product query to every shard and merges top-k hits.
func (r *Router) SearchSparse(ctx context.Context, indices []uint32, values []float32, k int, allowed []uint64) (*SearchResult, error) {
	if len(indices) != len(values) || len(indices) == 0 {
		return nil, errors.New("indices and values must be non-empty and equal length")
	}
	start := time.Now()
	r.mu.RLock()
	shards := append([]ShardMap(nil), r.shards...)
	r.mu.RUnlock()

	result := &SearchResult{Shards: make([]ShardTiming, len(shards))}
	hits := make([][]Hit, len(shards))
	var wg sync.WaitGroup
	for i, s := range shards {
		wg.Add(1)
		go func(i int, s ShardMap) {
			defer wg.Done()
			timing := ShardTiming{Shard: s.ID, Node: s.Primary, Role: "primary"}
			if !r.isUp(s.Primary) {
				timing.Error = "primary down"
				result.Shards[i] = timing
				return
			}
			mm, ok := r.nodes[s.Primary].client.(MultiModalNode)
			if !ok {
				timing.Error = ErrUnsupported.Error()
				result.Shards[i] = timing
				return
			}
			cctx, cancel := context.WithTimeout(ctx, 5*time.Second)
			defer cancel()
			t := time.Now()
			rep, err := mm.SearchSparse(cctx, s.ID, indices, values, k, allowed)
			if err != nil {
				timing.Error = err.Error()
				result.Shards[i] = timing
				return
			}
			timing.NodeUs = rep.Micros
			timing.RoundMs = float64(time.Since(t).Microseconds()) / 1000
			result.Shards[i] = timing
			for _, h := range rep.Hits {
				hits[i] = append(hits[i], Hit{Label: h.Label, Distance: h.Distance, Shard: s.ID})
			}
		}(i, s)
	}
	wg.Wait()
	return finalizeMultiModalSearch(result, hits, k, start)
}

// UpsertMultiVector routes ColBERT multi-vector documents by label hash to each shard's primary.
func (r *Router) UpsertMultiVector(ctx context.Context, items []MultiVectorItem) (*WriteResult, error) {
	if len(items) == 0 {
		return nil, errors.New("items must be non-empty")
	}
	groups := map[int][]MultiVectorItem{}
	for _, it := range items {
		if it.NumTokens <= 0 || len(it.Tokens) == 0 || len(it.Tokens)%it.NumTokens != 0 {
			return nil, fmt.Errorf("label %d: invalid num_tokens / tokens shape", it.Label)
		}
		sid := ShardOf(it.Label, r.cfg.Shards)
		groups[sid] = append(groups[sid], it)
	}
	res := &WriteResult{Replicated: true}
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup
	for sid, batch := range groups {
		wg.Add(1)
		go func(sid int, batch []MultiVectorItem) {
			defer wg.Done()
			rep, err := r.writeToPrimary(ctx, sid, func(cctx context.Context, client Node, epoch uint64) (bool, error) {
				mm, ok := client.(MultiModalNode)
				if !ok {
					return false, fmt.Errorf("%w: %w", ErrRejected, ErrUnsupported)
				}
				return mm.UpsertMultiVector(cctx, sid, epoch, batch)
			})
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				if firstErr == nil {
					firstErr = fmt.Errorf("shard %d: %w", sid, err)
				}
				return
			}
			res.Written += len(batch)
			res.Replicated = res.Replicated && rep
		}(sid, batch)
	}
	wg.Wait()
	return res, firstErr
}

// SearchMultiVector fans out a ColBERT MaxSim query to every shard and merges top-k hits.
func (r *Router) SearchMultiVector(ctx context.Context, numTokens int, queryTokens []float32, k, candidateDocs int, allowed []uint64) (*SearchResult, error) {
	if numTokens <= 0 || len(queryTokens) == 0 || len(queryTokens)%numTokens != 0 {
		return nil, errors.New("invalid num_tokens / query_tokens shape")
	}
	start := time.Now()
	r.mu.RLock()
	shards := append([]ShardMap(nil), r.shards...)
	r.mu.RUnlock()

	result := &SearchResult{Shards: make([]ShardTiming, len(shards))}
	hits := make([][]Hit, len(shards))
	var wg sync.WaitGroup
	for i, s := range shards {
		wg.Add(1)
		go func(i int, s ShardMap) {
			defer wg.Done()
			timing := ShardTiming{Shard: s.ID, Node: s.Primary, Role: "primary"}
			if !r.isUp(s.Primary) {
				timing.Error = "primary down"
				result.Shards[i] = timing
				return
			}
			mm, ok := r.nodes[s.Primary].client.(MultiModalNode)
			if !ok {
				timing.Error = ErrUnsupported.Error()
				result.Shards[i] = timing
				return
			}
			cctx, cancel := context.WithTimeout(ctx, 10*time.Second)
			defer cancel()
			t := time.Now()
			rep, err := mm.SearchMultiVector(cctx, s.ID, numTokens, queryTokens, k, candidateDocs, allowed)
			if err != nil {
				timing.Error = err.Error()
				result.Shards[i] = timing
				return
			}
			timing.NodeUs = rep.Micros
			timing.RoundMs = float64(time.Since(t).Microseconds()) / 1000
			result.Shards[i] = timing
			for _, h := range rep.Hits {
				hits[i] = append(hits[i], Hit{Label: h.Label, Distance: h.Distance, Shard: s.ID})
			}
		}(i, s)
	}
	wg.Wait()
	return finalizeMultiModalSearch(result, hits, k, start)
}

// UpsertBinary routes 32x bit-packed binary vectors by label hash to each shard's primary (and replicates).
func (r *Router) UpsertBinary(ctx context.Context, labels []uint64, vectors []float32) (*WriteResult, error) {
	if len(labels) == 0 || len(vectors) != len(labels)*r.cfg.Dim {
		return nil, fmt.Errorf("expected %d vector values for %d labels, got %d", len(labels)*r.cfg.Dim, len(labels), len(vectors))
	}
	type batch struct {
		labels  []uint64
		vectors []float32
	}
	groups := map[int]*batch{}
	for i, lbl := range labels {
		sid := ShardOf(lbl, r.cfg.Shards)
		g := groups[sid]
		if g == nil {
			g = &batch{}
			groups[sid] = g
		}
		g.labels = append(g.labels, lbl)
		g.vectors = append(g.vectors, vectors[i*r.cfg.Dim:(i+1)*r.cfg.Dim]...)
	}
	res := &WriteResult{Replicated: true}
	var mu sync.Mutex
	var firstErr error
	var wg sync.WaitGroup
	for sid, b := range groups {
		wg.Add(1)
		go func(sid int, b *batch) {
			defer wg.Done()
			rep, err := r.writeToPrimary(ctx, sid, func(cctx context.Context, client Node, epoch uint64) (bool, error) {
				mm, ok := client.(MultiModalNode)
				if !ok {
					return false, fmt.Errorf("%w: %w", ErrRejected, ErrUnsupported)
				}
				return mm.UpsertBinary(cctx, sid, epoch, b.labels, b.vectors)
			})
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				if firstErr == nil {
					firstErr = fmt.Errorf("shard %d: %w", sid, err)
				}
				return
			}
			res.Written += len(b.labels)
			res.Replicated = res.Replicated && rep
		}(sid, b)
	}
	wg.Wait()
	return res, firstErr
}

// SearchBinary fans out a sign-binarized Hamming HNSW query to every shard and merges top-k hits.
func (r *Router) SearchBinary(ctx context.Context, query []float32, k, ef int, allowed []uint64) (*SearchResult, error) {
	if len(query) != r.cfg.Dim {
		return nil, fmt.Errorf("query has %d dimensions, expected %d", len(query), r.cfg.Dim)
	}
	start := time.Now()
	r.mu.RLock()
	shards := append([]ShardMap(nil), r.shards...)
	r.mu.RUnlock()

	result := &SearchResult{Shards: make([]ShardTiming, len(shards))}
	hits := make([][]Hit, len(shards))
	var wg sync.WaitGroup
	for i, s := range shards {
		wg.Add(1)
		go func(i int, s ShardMap) {
			defer wg.Done()
			timing := ShardTiming{Shard: s.ID, Node: s.Primary, Role: "primary"}
			if !r.isUp(s.Primary) {
				timing.Error = "primary down"
				result.Shards[i] = timing
				return
			}
			mm, ok := r.nodes[s.Primary].client.(MultiModalNode)
			if !ok {
				timing.Error = ErrUnsupported.Error()
				result.Shards[i] = timing
				return
			}
			cctx, cancel := context.WithTimeout(ctx, 5*time.Second)
			defer cancel()
			t := time.Now()
			rep, err := mm.SearchBinary(cctx, s.ID, query, k, ef, allowed)
			if err != nil {
				timing.Error = err.Error()
				result.Shards[i] = timing
				return
			}
			timing.NodeUs = rep.Micros
			timing.RoundMs = float64(time.Since(t).Microseconds()) / 1000
			result.Shards[i] = timing
			for _, h := range rep.Hits {
				hits[i] = append(hits[i], Hit{Label: h.Label, Distance: h.Distance, Shard: s.ID})
			}
		}(i, s)
	}
	wg.Wait()
	return finalizeMultiModalSearch(result, hits, k, start)
}

func finalizeMultiModalSearch(result *SearchResult, hits [][]Hit, k int, start time.Time) (*SearchResult, error) {
	for i, sh := range hits {
		if result.Shards[i].Error != "" {
			result.Partial = true
		}
		result.Hits = append(result.Hits, sh...)
	}
	if len(result.Hits) == 0 && result.Partial {
		return nil, errors.New("no shard could answer")
	}
	sort.Slice(result.Hits, func(a, b int) bool { return result.Hits[a].Distance < result.Hits[b].Distance })
	if len(result.Hits) > k {
		result.Hits = result.Hits[:k]
	}
	result.TotalMs = float64(time.Since(start).Microseconds()) / 1000
	return result, nil
}

func (r *Router) targetShards(shard int) ([]ShardMap, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	if shard < 0 {
		return append([]ShardMap(nil), r.shards...), nil
	}
	if shard >= len(r.shards) {
		return nil, fmt.Errorf("shard %d out of range [0, %d)", shard, len(r.shards))
	}
	return []ShardMap{r.shards[shard]}, nil
}
