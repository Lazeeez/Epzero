//go:build !js

package router

import (
	"context"
	"fmt"

	pb "github.com/Lazeeez/Epzero/cluster/gen/epzerov1"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
)

// DialGRPC connects (lazily) to a data node over gRPC. It is the default Config.Dial.
func DialGRPC(nc NodeConfig) (Node, error) {
	creds := insecure.NewCredentials()
	if nc.TLSCA != "" {
		c, err := credentials.NewClientTLSFromFile(nc.TLSCA, nc.TLSServerName)
		if err != nil {
			return nil, fmt.Errorf("loading node TLS CA %q: %w", nc.TLSCA, err)
		}
		creds = c
	}
	opts := []grpc.DialOption{
		grpc.WithTransportCredentials(creds),
		grpc.WithDefaultCallOptions(grpc.MaxCallRecvMsgSize(256<<20), grpc.MaxCallSendMsgSize(256<<20)),
	}
	if nc.AuthToken != "" {
		header := "Bearer " + nc.AuthToken
		opts = append(opts, grpc.WithUnaryInterceptor(func(ctx context.Context, method string, req, reply any,
			cc *grpc.ClientConn, invoker grpc.UnaryInvoker, callOpts ...grpc.CallOption) error {
			ctx = metadata.AppendToOutgoingContext(ctx, "authorization", header)
			return invoker(ctx, method, req, reply, cc, callOpts...)
		}))
	}
	conn, err := grpc.NewClient(nc.Addr, opts...)
	if err != nil {
		return nil, err
	}
	return grpcNode{client: pb.NewNodeClient(conn), conn: conn}, nil
}

var defaultDial = DialGRPC

type grpcNode struct {
	client pb.NodeClient
	conn   *grpc.ClientConn
}

func (g grpcNode) invokeRaw(ctx context.Context, method string, req []byte) ([]byte, error) {
	out := &rawProtoMsg{}
	if err := g.conn.Invoke(ctx, method, &rawProtoMsg{data: req}, out, grpc.ForceCodec(rawProtoCodec{})); err != nil {
		return nil, err
	}
	return out.data, nil
}

func (g grpcNode) Status(ctx context.Context) (*NodeStatus, error) {
	reply, err := g.client.Status(ctx, &pb.StatusRequest{})
	if err != nil {
		return nil, err
	}
	status := &NodeStatus{StartedUnixMs: reply.StartedUnixMs, SIMD: reply.Simd}
	for _, s := range reply.Shards {
		status.Shards = append(status.Shards, ShardStatus{
			Shard: int(s.Shard), Role: Role(s.Role), Epoch: s.Epoch, LSN: s.Lsn, Vectors: s.Vectors, InSync: s.InSync,
		})
	}
	return status, nil
}

func (g grpcNode) Assign(ctx context.Context, a Assignment) error {
	_, err := g.client.Assign(ctx, &pb.AssignRequest{Shard: uint32(a.Shard), Epoch: a.Epoch, Role: pb.Role(a.Role), Peer: a.Peer})
	return err
}

func (g grpcNode) Search(ctx context.Context, shard int, query []float32, k, ef int) (*ShardReply, error) {
	reply, err := g.client.Search(ctx, &pb.SearchRequest{Shard: uint32(shard), Query: query, K: uint32(k), Ef: uint32(ef)})
	if err != nil {
		return nil, err
	}
	out := &ShardReply{Micros: reply.Micros, DistanceComputations: reply.DistanceComputations, Hits: make([]NodeHit, len(reply.Hits))}
	for i, h := range reply.Hits {
		out.Hits[i] = NodeHit{Label: h.Label, Distance: h.Distance}
	}
	return out, nil
}

// rpcWriteError marks the node's refusals, after which the write certainly did not happen.
func rpcWriteError(err error) error {
	switch status.Code(err) {
	case codes.FailedPrecondition, codes.NotFound, codes.InvalidArgument, codes.PermissionDenied:
		return fmt.Errorf("%w: %w", ErrRejected, err)
	}
	return err
}

func (g grpcNode) Upsert(ctx context.Context, shard int, epoch uint64, labels []uint64, vectors []float32) (bool, error) {
	reply, err := g.client.Upsert(ctx, &pb.UpsertRequest{Shard: uint32(shard), Epoch: epoch, Labels: labels, Vectors: vectors})
	if err != nil {
		return false, rpcWriteError(err)
	}
	return reply.Replicated, nil
}

func (g grpcNode) Remove(ctx context.Context, shard int, epoch uint64, label uint64) (bool, error) {
	reply, err := g.client.Remove(ctx, &pb.RemoveRequest{Shard: uint32(shard), Epoch: epoch, Label: label})
	if err != nil {
		return false, rpcWriteError(err)
	}
	return reply.Replicated, nil
}

func (g grpcNode) Crash(ctx context.Context, token string) error {
	_, err := g.client.Crash(ctx, &pb.CrashRequest{Token: token})
	return err
}

func (g grpcNode) Close() error {
	if g.conn == nil {
		return nil
	}
	return g.conn.Close()
}

func (g grpcNode) Health(ctx context.Context, shard, threads int) (*ShardHealth, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/Health", encodeHealthReq(uint32(shard), uint32(threads)))
	if err != nil {
		return nil, err
	}
	return decodeHealthReply(raw)
}

func (g grpcNode) Compact(ctx context.Context, shard int, epoch uint64, threads int, shrink bool) (uint64, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/Compact", encodeCompactReq(uint32(shard), epoch, uint32(threads), shrink))
	if err != nil {
		return 0, rpcWriteError(err)
	}
	return decodeSingleU64(raw, 1)
}

func (g grpcNode) RetrainNav(ctx context.Context, shard int, epoch uint64, navDim, threads int) (uint64, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/RetrainNav", encodeRetrainNavReq(uint32(shard), epoch, uint32(navDim), uint32(threads)))
	if err != nil {
		return 0, rpcWriteError(err)
	}
	return decodeSingleU64(raw, 1)
}

func (g grpcNode) RefineLinks(ctx context.Context, shard int, epoch uint64, ef int, first uint64, around bool, threads int) (uint64, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/RefineLinks", encodeRefineLinksReq(uint32(shard), epoch, uint32(ef), first, around, uint32(threads)))
	if err != nil {
		return 0, rpcWriteError(err)
	}
	return decodeSingleU64(raw, 1)
}

func (g grpcNode) UpsertSparse(ctx context.Context, shard int, epoch uint64, items []SparseItem) (bool, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/UpsertSparse", encodeUpsertSparseReq(uint32(shard), epoch, items))
	if err != nil {
		return false, rpcWriteError(err)
	}
	_, rep, err := decodeWriteReply(raw)
	return rep, err
}

func (g grpcNode) SearchSparse(ctx context.Context, shard int, indices []uint32, values []float32, k int, allowed []uint64) (*ShardReply, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/SearchSparse", encodeSearchSparseReq(uint32(shard), indices, values, uint32(k), allowed))
	if err != nil {
		return nil, err
	}
	return decodeSearchReply(raw)
}

func (g grpcNode) UpsertMultiVector(ctx context.Context, shard int, epoch uint64, items []MultiVectorItem) (bool, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/UpsertMultiVector", encodeUpsertMultiVectorReq(uint32(shard), epoch, items))
	if err != nil {
		return false, rpcWriteError(err)
	}
	_, rep, err := decodeWriteReply(raw)
	return rep, err
}

func (g grpcNode) SearchMultiVector(ctx context.Context, shard int, numTokens int, queryTokens []float32, k, candidateDocs int, allowed []uint64) (*ShardReply, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/SearchMultiVector", encodeSearchMultiVectorReq(uint32(shard), uint32(numTokens), queryTokens, uint32(k), uint32(candidateDocs), allowed))
	if err != nil {
		return nil, err
	}
	return decodeSearchReply(raw)
}

func (g grpcNode) UpsertBinary(ctx context.Context, shard int, epoch uint64, labels []uint64, vectors []float32) (bool, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/UpsertBinary", encodeUpsertBinaryReq(uint32(shard), epoch, labels, vectors))
	if err != nil {
		return false, rpcWriteError(err)
	}
	_, rep, err := decodeWriteReply(raw)
	return rep, err
}

func (g grpcNode) SearchBinary(ctx context.Context, shard int, query []float32, k, ef int, allowed []uint64) (*ShardReply, error) {
	raw, err := g.invokeRaw(ctx, "/epzero.v1.Node/SearchBinary", encodeSearchBinaryReq(uint32(shard), query, uint32(k), uint32(ef), allowed))
	if err != nil {
		return nil, err
	}
	return decodeSearchReply(raw)
}
