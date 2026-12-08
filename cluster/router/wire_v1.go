//go:build !js

package router

import (
	"fmt"
	"math"

	"google.golang.org/protobuf/encoding/protowire"
)

// rawProtoMsg carries pre-encoded protobuf3 wire bytes for gRPC methods added after the checked-in
// protoc stubs so epzero-router speaks exact protobuf3 wire format to epzero-node out of the box.
type rawProtoMsg struct {
	data []byte
}

type rawProtoCodec struct{}

func (rawProtoCodec) Name() string { return "proto" }

func (rawProtoCodec) Marshal(v any) ([]byte, error) {
	m, ok := v.(*rawProtoMsg)
	if !ok {
		return nil, fmt.Errorf("rawProtoCodec: unexpected marshal type %T", v)
	}
	return m.data, nil
}

func (rawProtoCodec) Unmarshal(data []byte, v any) error {
	m, ok := v.(*rawProtoMsg)
	if !ok {
		return fmt.Errorf("rawProtoCodec: unexpected unmarshal type %T", v)
	}
	m.data = append(m.data[:0], data...)
	return nil
}

func appendU32(b []byte, num protowire.Number, v uint32) []byte {
	if v == 0 {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.VarintType)
	return protowire.AppendVarint(b, uint64(v))
}

func appendU64(b []byte, num protowire.Number, v uint64) []byte {
	if v == 0 {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.VarintType)
	return protowire.AppendVarint(b, v)
}

func appendBool(b []byte, num protowire.Number, v bool) []byte {
	if !v {
		return b
	}
	b = protowire.AppendTag(b, num, protowire.VarintType)
	return protowire.AppendVarint(b, 1)
}

func appendPackedU32(b []byte, num protowire.Number, vals []uint32) []byte {
	if len(vals) == 0 {
		return b
	}
	var p []byte
	for _, v := range vals {
		p = protowire.AppendVarint(p, uint64(v))
	}
	b = protowire.AppendTag(b, num, protowire.BytesType)
	return protowire.AppendBytes(b, p)
}

func appendPackedU64(b []byte, num protowire.Number, vals []uint64) []byte {
	if len(vals) == 0 {
		return b
	}
	var p []byte
	for _, v := range vals {
		p = protowire.AppendVarint(p, v)
	}
	b = protowire.AppendTag(b, num, protowire.BytesType)
	return protowire.AppendBytes(b, p)
}

func appendPackedF32(b []byte, num protowire.Number, vals []float32) []byte {
	if len(vals) == 0 {
		return b
	}
	p := make([]byte, 0, len(vals)*4)
	for _, v := range vals {
		p = protowire.AppendFixed32(p, math.Float32bits(v))
	}
	b = protowire.AppendTag(b, num, protowire.BytesType)
	return protowire.AppendBytes(b, p)
}

func encodeHealthReq(shard, threads uint32) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendU32(b, 2, threads)
	return b
}

func decodeHealthReply(b []byte) (*ShardHealth, error) {
	out := &ShardHealth{}
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return nil, protowire.ParseError(n)
		}
		b = b[n:]
		switch {
		case num == 1 && typ == protowire.VarintType:
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.Live, b = v, b[m:]
		case num == 2 && typ == protowire.VarintType:
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.Deleted, b = v, b[m:]
		case num == 3 && typ == protowire.Fixed32Type:
			v, m := protowire.ConsumeFixed32(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.Growth, b = math.Float32frombits(v), b[m:]
		case num == 4 && typ == protowire.Fixed32Type:
			v, m := protowire.ConsumeFixed32(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.NavVarianceBuilt, b = math.Float32frombits(v), b[m:]
		case num == 5 && typ == protowire.Fixed32Type:
			v, m := protowire.ConsumeFixed32(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.NavVarianceNow, b = math.Float32frombits(v), b[m:]
		case num == 6 && typ == protowire.Fixed32Type:
			v, m := protowire.ConsumeFixed32(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.CodeError, b = math.Float32frombits(v), b[m:]
		case num == 7 && typ == protowire.BytesType:
			v, m := protowire.ConsumeString(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.Advice, b = v, b[m:]
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			b = b[m:]
		}
	}
	return out, nil
}

func encodeCompactReq(shard uint32, epoch uint64, threads uint32, shrink bool) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendU64(b, 2, epoch)
	b = appendU32(b, 3, threads)
	b = appendBool(b, 4, shrink)
	return b
}

func encodeRetrainNavReq(shard uint32, epoch uint64, navDim, threads uint32) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendU64(b, 2, epoch)
	b = appendU32(b, 3, navDim)
	b = appendU32(b, 4, threads)
	return b
}

func encodeRefineLinksReq(shard uint32, epoch uint64, ef uint32, first uint64, around bool, threads uint32) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendU64(b, 2, epoch)
	b = appendU32(b, 3, ef)
	b = appendU64(b, 4, first)
	b = appendBool(b, 5, around)
	b = appendU32(b, 6, threads)
	return b
}

func decodeSingleU64(b []byte, field protowire.Number) (uint64, error) {
	var out uint64
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return 0, protowire.ParseError(n)
		}
		b = b[n:]
		if num == field && typ == protowire.VarintType {
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return 0, protowire.ParseError(m)
			}
			out, b = v, b[m:]
		} else {
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return 0, protowire.ParseError(m)
			}
			b = b[m:]
		}
	}
	return out, nil
}

func decodeWriteReply(b []byte) (lsn uint64, replicated bool, err error) {
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return 0, false, protowire.ParseError(n)
		}
		b = b[n:]
		switch {
		case num == 1 && typ == protowire.VarintType:
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return 0, false, protowire.ParseError(m)
			}
			lsn, b = v, b[m:]
		case num == 2 && typ == protowire.VarintType:
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return 0, false, protowire.ParseError(m)
			}
			replicated, b = v != 0, b[m:]
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return 0, false, protowire.ParseError(m)
			}
			b = b[m:]
		}
	}
	return lsn, replicated, nil
}

func decodeSearchReply(b []byte) (*ShardReply, error) {
	out := &ShardReply{}
	for len(b) > 0 {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return nil, protowire.ParseError(n)
		}
		b = b[n:]
		switch {
		case num == 1 && typ == protowire.BytesType:
			raw, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			b = b[m:]
			var hit NodeHit
			for len(raw) > 0 {
				hn, ht, k := protowire.ConsumeTag(raw)
				if k < 0 {
					return nil, protowire.ParseError(k)
				}
				raw = raw[k:]
				switch {
				case hn == 1 && ht == protowire.VarintType:
					v, c := protowire.ConsumeVarint(raw)
					if c < 0 {
						return nil, protowire.ParseError(c)
					}
					hit.Label, raw = v, raw[c:]
				case hn == 2 && ht == protowire.Fixed32Type:
					v, c := protowire.ConsumeFixed32(raw)
					if c < 0 {
						return nil, protowire.ParseError(c)
					}
					hit.Distance, raw = math.Float32frombits(v), raw[c:]
				default:
					c := protowire.ConsumeFieldValue(hn, ht, raw)
					if c < 0 {
						return nil, protowire.ParseError(c)
					}
					raw = raw[c:]
				}
			}
			out.Hits = append(out.Hits, hit)
		case num == 2 && typ == protowire.VarintType:
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.Micros, b = v, b[m:]
		case num == 3 && typ == protowire.VarintType:
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			out.DistanceComputations, b = v, b[m:]
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			b = b[m:]
		}
	}
	return out, nil
}

func encodeUpsertSparseReq(shard uint32, epoch uint64, items []SparseItem) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendU64(b, 2, epoch)
	for _, it := range items {
		var sub []byte
		sub = appendU64(sub, 1, it.Label)
		sub = appendPackedU32(sub, 2, it.Indices)
		sub = appendPackedF32(sub, 3, it.Values)
		b = protowire.AppendTag(b, 3, protowire.BytesType)
		b = protowire.AppendBytes(b, sub)
	}
	return b
}

func encodeSearchSparseReq(shard uint32, indices []uint32, values []float32, k uint32, allowed []uint64) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendPackedU32(b, 2, indices)
	b = appendPackedF32(b, 3, values)
	b = appendU32(b, 4, k)
	b = appendPackedU64(b, 5, allowed)
	return b
}

func encodeUpsertMultiVectorReq(shard uint32, epoch uint64, items []MultiVectorItem) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendU64(b, 2, epoch)
	for _, it := range items {
		var sub []byte
		sub = appendU64(sub, 1, it.Label)
		sub = appendU32(sub, 2, uint32(it.NumTokens))
		sub = appendPackedF32(sub, 3, it.Tokens)
		b = protowire.AppendTag(b, 3, protowire.BytesType)
		b = protowire.AppendBytes(b, sub)
	}
	return b
}

func encodeSearchMultiVectorReq(shard uint32, numTokens uint32, queryTokens []float32, k, candidateDocs uint32, allowed []uint64) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendU32(b, 2, numTokens)
	b = appendPackedF32(b, 3, queryTokens)
	b = appendU32(b, 4, k)
	b = appendU32(b, 5, candidateDocs)
	b = appendPackedU64(b, 6, allowed)
	return b
}

func encodeUpsertBinaryReq(shard uint32, epoch uint64, labels []uint64, vectors []float32) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendU64(b, 2, epoch)
	b = appendPackedU64(b, 3, labels)
	b = appendPackedF32(b, 4, vectors)
	return b
}

func encodeSearchBinaryReq(shard uint32, query []float32, k, ef uint32, allowed []uint64) []byte {
	var b []byte
	b = appendU32(b, 1, shard)
	b = appendPackedF32(b, 2, query)
	b = appendU32(b, 3, k)
	b = appendU32(b, 4, ef)
	b = appendPackedU64(b, 5, allowed)
	return b
}
