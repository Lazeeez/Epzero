# Cluster quickstart (Docker Compose)

Spin up a complete local Epzero cluster in one command: **3 `epzero-node` data nodes** (primary + in-sync replica per shard with CRC32C WAL durability), **`etcd`** for router coordination, and **`epzero-router`** with `-min-isr 1` quorum writes and Bearer authentication enabled by default.

## 1. Start the cluster

From the repository root:

```sh
docker compose -f deploy/docker-compose.yml up --build
```

Default settings (override via environment variables):

| Variable | Default | Purpose |
| --- | --- | --- |
| `EPZERO_DIM` | `4` | Vector dimensionality (set to `384`, `768`, `1536`, etc. for real embeddings) |
| `EPZERO_METRIC` | `cosine` | Distance metric (`cosine`, `l2`, or `ip`) |
| `EPZERO_TOKEN` | `epzero-dev-token` | Shared Bearer token for HTTP writes, chaos, and inter-node gRPC auth |
| `EPZERO_HTTP_PORT` | `8080` | Host port exposed by `epzero-router` |

Check that the router and all 3 shards are healthy and in sync:

```sh
curl -s http://localhost:8080/healthz
curl -s http://localhost:8080/v1/cluster | jq .
```

Wait until every shard in `/v1/cluster` reports `"replica_in_sync": true`.

## 2. Upsert vectors (quorum-replicated)

Writes require the Bearer token and are replicated to each shard's in-sync backup before returning:

```sh
curl -s -X POST http://localhost:8080/v1/upsert \
  -H "Authorization: Bearer epzero-dev-token" \
  -H "Content-Type: application/json" \
  -d '{
    "labels": [1, 2, 3],
    "vectors": [
      [1.0, 0.0, 0.0, 0.0],
      [0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, 1.0, 0.0]
    ]
  }'
```

## 3. Search across all shards

```sh
curl -s -X POST http://localhost:8080/v1/search \
  -H "Content-Type: application/json" \
  -d '{"vector": [0.95, 0.05, 0.0, 0.0], "k": 2, "ef": 64}'
```

Label `1` is returned first with distance close to `0`.

## 4. Test live failover & automatic recovery

Crash `node2` (either via Docker or the cluster chaos endpoint):

```sh
docker compose -f deploy/docker-compose.yml stop node2
```

Check `/v1/cluster` — `epzero-router` detects the failure within seconds and promotes surviving replicas so reads continue serving all data without loss:

```sh
curl -s http://localhost:8080/v1/cluster | jq '.shards'
curl -s -X POST http://localhost:8080/v1/search \
  -H "Content-Type: application/json" \
  -d '{"vector": [0.95, 0.05, 0.0, 0.0], "k": 2, "ef": 64}'
```

With `-min-isr 1`, quorum writes to shards missing a replica are safely rejected until `node2` returns (you can still pass `"write_concern": "primary"` if you prefer availability over quorum).

Bring `node2` back and watch it replay its WAL and catch up automatically:

```sh
docker compose -f deploy/docker-compose.yml start node2
curl -s http://localhost:8080/v1/cluster | jq '.shards'
```

## 5. Clean up

```sh
docker compose -f deploy/docker-compose.yml down -v
```

See [Cluster consistency](consistency.md) and [Architecture](architecture.md#cluster) for details on epochs, hedging, and multi-router `etcd` deployments.

## Limit search fanout

Set `-search-fanout 8` to query at most eight shards at a time per dense
search. Zero keeps full parallelism. Hedged reads can contact two replicas
for one shard. Smaller fanout reduces peak outstanding requests but increases
latency for multi-wave searches. Ties merge by ascending label. To reject
partial answers, include `"require_complete": true` in a POST to
`/v1/search`. An unavailable shard yields HTTP 503 in that mode. Otherwise
check `partial` before treating the response as a full-catalog result.
This option controls coverage independently of read consistency.
