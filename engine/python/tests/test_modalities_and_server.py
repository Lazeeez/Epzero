"""End-to-end tests for SparseIndex, MultiVectorIndex, BinaryIndex, Metadata v2 (arrays/geo/trigrams),
4-bit compressed RaBitQ, payload-aware links, GPU API, and the EpzeroServer HTTP/REST server."""

import json
import urllib.error
import urllib.request

import numpy as np
import pytest

import epzero
from epzero.server import EpzeroServer


def _http_json(url: str, *, method: str = "GET", body: dict | None = None, api_key: str | None = None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_sparse_multivector_binary_roundtrip(tmp_path):
    # SparseIndex (Block-Max WAND)
    sp = epzero.SparseIndex()
    sp.add(10, np.array([1, 5, 9], dtype=np.uint32), np.array([1.5, 0.5, 2.0], dtype=np.float32))
    sp.add(20, np.array([1, 2], dtype=np.uint32), np.array([0.4, 3.0], dtype=np.float32))
    labels, scores = sp.search(np.array([1, 9], dtype=np.uint32), np.array([1.0, 1.0], dtype=np.float32), k=2)
    assert labels.tolist() == [10, 20]
    assert scores[0] == pytest.approx(3.5, abs=1e-4)
    sp_path = tmp_path / "sp.idx"
    sp.save(sp_path)
    assert len(epzero.SparseIndex.load(sp_path)) == 2

    # MultiVectorIndex (ColBERT MaxSim)
    mv = epzero.MultiVectorIndex(dim=8, metric="cosine", quantize_sq8=True)
    t1 = np.eye(8, dtype=np.float32)[:3]
    t2 = np.eye(8, dtype=np.float32)[4:7]
    mv.add(100, t1)
    mv.add(200, t2)
    lbls, sc = mv.search(t1[:2], k=2)
    assert lbls[0] == 100
    assert sc[0] == pytest.approx(2.0, abs=0.05)

    # BinaryIndex (32x bit-packed Hamming HNSW)
    bi = epzero.BinaryIndex(dim_bits=64)
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(50, 64)).astype(np.float32)
    bi.add_float(vecs)
    bl, bd = bi.search_float(vecs[7], k=3)
    assert int(bl[0, 0]) == 7
    assert float(bd[0, 0]) == 0.0


def test_metadata_v2_arrays_geo_trigram_and_payload_links(tmp_path):
    meta = epzero.Metadata()
    meta.enable_trigram_index("desc")
    assert meta.has_trigram_index("desc")
    meta.set(0, {"tags": ["rag", "gpu", "cpp"], "loc": {"lat": 33.7756, "lon": -84.3963}, "desc": "Fast Vector Engine"})
    meta.set(1, {"tags": ["rag", "python"], "loc": {"lat": 33.75, "lon": -84.39}, "desc": "Python Vector SDK"})
    meta.set(2, {"tags": ["sql"], "loc": {"lat": 37.77, "lon": -122.42}, "desc": "Relational Table"})

    assert meta.select({"tags": {"$contains_all": ["rag", "gpu"]}}).tolist() == [0]
    assert meta.select({"tags": {"$contains_any": ["python", "sql"]}}).tolist() == [1, 2]
    assert meta.select({"loc": {"$geo_radius": {"lat": 33.7756, "lon": -84.3963, "radius_m": 10000}}}).tolist() == [0, 1]
    assert meta.select({"desc": {"$contains": "vector", "$icase": True}}).tolist() == [0, 1]

    mpath = tmp_path / "meta.idx"
    meta.save(mpath)
    meta2 = epzero.Metadata.load(mpath)
    assert meta2.has_trigram_index("desc")
    assert meta2.get(0)["tags"] == ["rag", "gpu", "cpp"]

    # 4-bit compressed RaBitQ + add_int8 + payload links
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 64)).astype(np.float32)
    idx = epzero.Index(64, metric="l2", max_elements=200, quantization="rabitq", keep_vectors=False, code_bits=4)
    idx.train(x)
    idx.add(x)
    lbls, _ = idx.search(x[:5], k=1, ef=64)
    assert (lbls[:, 0] == np.arange(5)).sum() >= 4

    idx_i8 = epzero.Index(16, metric="cosine", max_elements=100)
    i8 = rng.integers(-120, 120, size=(100, 16), dtype=np.int8)
    idx_i8.add_int8(i8)
    edges = idx_i8.build_payload_links([list(range(0, 20)), list(range(20, 100))], m_per_node=4)
    assert edges > 0 and idx_i8.payload_link_count == edges


def test_gpu_api_contract():
    if not epzero.gpu_available():
        assert epzero.gpu_device_count() == 0
        with pytest.raises(RuntimeError, match="CUDA"):
            epzero.GpuIndex(16)
    else:
        assert epzero.gpu_device_count() >= 1
        info = epzero.gpu_device_info(0)
        assert info["total_vram_bytes"] > 0
        rng = np.random.default_rng(42)
        base = rng.normal(size=(256, 32)).astype(np.float32)
        g = epzero.GpuIndex(32, metric="l2", use_fp16=False)
        g.add(base)
        lbls, dists = g.search(base[:4], k=1)
        assert lbls[:, 0].tolist() == [0, 1, 2, 3]
        assert np.allclose(dists[:, 0], 0.0, atol=1e-4)

        cpu = epzero.Index(32, metric="l2", max_elements=256)
        cpu.add(base)
        gh = cpu.to_gpu(use_fp16=True)
        hl, _ = gh.search(base[:4], k=1, ef=64)
        assert (hl[:, 0] == np.arange(4)).sum() >= 3


def test_http_rest_server_end_to_end(tmp_path):
    api_key = "test-secret-token"
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0, api_key=api_key) as srv:
        # Unauthenticated health & OpenAPI
        st, health = _http_json(f"{srv.url}/healthz")
        assert st == 200 and health["status"] == "ok"
        st, spec = _http_json(f"{srv.url}/openapi.json")
        assert st == 200 and "/collections/{name}/search" in spec["paths"]

        # Auth enforced on /collections
        with pytest.raises(urllib.error.HTTPError) as exc:
            _http_json(f"{srv.url}/collections")
        assert exc.value.code == 401

        # Create multi-modal collection (dense + BM25 + SPLADE sparse + ColBERT MaxSim)
        st, created = _http_json(
            f"{srv.url}/collections",
            method="POST",
            api_key=api_key,
            body={"name": "docs", "dim": 4, "metric": "cosine", "text": True, "sparse": True, "multivector_dim": 4},
        )
        assert st == 201 and created["has_sparse"] and created["has_multivector"]

        # Upsert
        st, up = _http_json(
            f"{srv.url}/collections/docs/upsert",
            method="POST",
            api_key=api_key,
            body={
                "ids": ["d1", "d2"],
                "vectors": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
                "texts": ["cuda gpu vector search", "relational sql database"],
                "metadatas": [
                    {"tags": ["gpu", "rag"], "loc": {"lat": 33.77, "lon": -84.39}},
                    {"tags": ["sql"], "loc": {"lat": 37.77, "lon": -122.42}},
                ],
                "sparse_vectors": [
                    {"indices": [1, 7], "values": [2.0, 1.0]},
                    {"indices": [2, 9], "values": [1.5, 0.5]},
                ],
                "multivectors": [
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                    [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                ],
            },
        )
        assert st == 200 and up["upserted"] == 2

        # 3-way hybrid + MaxSim rerank + array filter
        st, res = _http_json(
            f"{srv.url}/collections/docs/search",
            method="POST",
            api_key=api_key,
            body={
                "mode": "hybrid",
                "k": 2,
                "vector": [1.0, 0.0, 0.0, 0.0],
                "text": "gpu vector",
                "sparse_query": {"indices": [1], "values": [1.0]},
                "query_tokens": [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                "where": {"tags": {"$contains_any": ["gpu", "sql"]}},
            },
        )
        assert st == 200 and res["hits"][0]["id"] == "d1"

        # Checkpoint & compact
        st, _ = _http_json(f"{srv.url}/collections/docs/checkpoint", method="POST", api_key=api_key)
        assert st == 200
        st, _ = _http_json(f"{srv.url}/collections/docs/compact", method="POST", api_key=api_key)
        assert st == 200

    # Reopen server from same data dir to verify persistence across restarts.
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0, api_key=api_key) as srv2:
        st, info = _http_json(f"{srv2.url}/collections/docs", api_key=api_key)
        assert st == 200 and info["count"] == 2 and info["has_sparse"] and info["has_multivector"]
