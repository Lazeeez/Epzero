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


@pytest.mark.parametrize("method,dtype", [("add_bits", np.uint8), ("add_float", np.float32), ("add_int8", np.int8)])
def test_binary_append_never_overwrites_a_live_label(tmp_path, method, dtype):
    index = epzero.BinaryIndex(8)
    index.add_bits(np.array([[0], [1], [2]], dtype=np.uint8))
    assert index.remove(1)
    shape = (1, 1 if method == "add_bits" else 8)
    getattr(index, method)(np.ones(shape, dtype=dtype))
    assert len(index) == 3 and 2 in index and 3 in index
    path = tmp_path / "bits"
    index.compact().save(path)
    restored = epzero.BinaryIndex.load(path)
    getattr(restored, method)(np.ones(shape, dtype=dtype))
    assert len(restored) == 4 and 4 in restored
    hits, distances = restored.search_bits(np.array([[2]], dtype=np.uint8), k=1)
    assert hits[0, 0] == 2 and distances[0, 0] == 0


def test_binary_concurrent_appends_allocate_distinct_labels():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    index = epzero.BinaryIndex(8)
    rows = np.arange(128, dtype=np.uint8).reshape(-1, 1)
    ready = Barrier(4)

    def append(batch):
        ready.wait(timeout=10)
        index.add_bits(batch, threads=1)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(append, np.split(rows, 4)))
    assert len(index) == len(rows)
    ids, distances = index.search_bits(rows, k=1)
    np.testing.assert_array_equal(np.sort(ids[:, 0]), np.arange(len(rows)))
    assert (distances == 0).all()


def test_binary_batch_filter_matches_individual_queries():
    rng = np.random.default_rng(951)
    x = rng.normal(size=(5000, 64)).astype(np.float32)
    packed = np.packbits(x > 0, axis=1, bitorder="little")
    index = epzero.BinaryIndex(64, M=4, ef_construction=16)
    index.add_bits(packed)
    assert index.remove(11)
    for allowed in (np.array([], dtype=np.int64), np.array([2, 2, 7, 11, 99999]), np.arange(4700)):
        ids, distances = index.search_bits(packed[:64], k=6, filter=allowed, threads=4)
        actual = index.search_float(x[:64], k=6, filter=allowed, threads=3)
        np.testing.assert_array_equal(actual[0], ids)
        np.testing.assert_array_equal(actual[1], distances)
        assert np.isin(ids, np.append(allowed, -1)).all() and not (ids == 11).any()
        for row in range(6):
            single = index.search_bits(packed[row], k=6, filter=allowed)
            np.testing.assert_array_equal(single[0][0], ids[row])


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

    # BinaryIndex (32x bit-packed Hamming HNSW) + parallel batch + filter + compact
    bi = epzero.BinaryIndex(dim_bits=64)
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(50, 64)).astype(np.float32)
    bi.add_float(vecs, threads=2)
    bl, bd = bi.search_float(vecs[7], k=3, threads=2)
    assert int(bl[0, 0]) == 7
    assert float(bd[0, 0]) == 0.0
    fbl, _ = bi.search_float(vecs[7], k=2, filter=[3, 7, 11])
    assert int(fbl[0, 0]) == 7
    assert bi.remove(7) and bi.deleted_count == 1
    bi_c = bi.compact()
    assert len(bi_c) == 49 and bi_c.deleted_count == 0

    # MultiVectorIndex HNSW centroid stage-1 (>= 128 docs) + compact
    mv_big = epzero.MultiVectorIndex(dim=8, metric="cosine")
    for i in range(140):
        toks = rng.normal(size=(3, 8)).astype(np.float32)
        if i == 131:
            toks[:] = np.eye(8, dtype=np.float32)[:3]
        mv_big.add(i, toks)
    assert mv_big.has_centroid_index
    sl, _ = mv_big.search(np.eye(8, dtype=np.float32)[:2], k=3, candidate_docs=20)
    assert int(sl[0]) == 131
    mv_c = mv_big.compact()
    assert len(mv_c) == 140 and mv_c.has_centroid_index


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
        # Remove, label-filter, and VRAM compact
        assert 0 in g and g.remove(0) and 0 not in g and g.deleted_count == 1
        fl, _ = g.search(base[2:3], k=2, filter=[1, 2, 3])
        assert int(fl[0, 0]) == 2
        assert g.compact() == 1 and g.deleted_count == 0 and g.slot_count == 255

        cpu = epzero.Index(32, metric="l2", max_elements=256)
        cpu.add(base)
        gh = cpu.to_gpu(use_fp16=True)
        hl, _ = gh.search(base[:4], k=1, ef=64)
        assert (hl[:, 0] == np.arange(4)).sum() >= 3
        # Wide ef > 256, label-filter, and GPU remove
        hl_wide, _ = gh.search(base[:4], k=1, ef=384)
        assert (hl_wide[:, 0] == np.arange(4)).sum() >= 3
        hf, _ = gh.search(base[10:11], k=2, ef=128, filter=[5, 10, 15])
        assert int(hf[0, 0]) == 10
        assert gh.remove(10) and 10 not in gh and gh.deleted_count == 1
        hf2, _ = gh.search(base[10:11], k=2, ef=128, filter=[5, 10, 15])
        assert 10 not in hf2[0].tolist()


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

    # Reopen the server and exercise metrics, the body limit and multimodal recovery.
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0, auth_token=api_key, max_body_bytes=4096) as srv2:
        st, info = _http_json(f"{srv2.url}/collections/docs", api_key=api_key)
        assert st == 200 and info["count"] == 2 and info["has_sparse"] and info["has_multivector"]

        # Prometheus /metrics endpoint
        with urllib.request.urlopen(f"{srv2.url}/metrics", timeout=10) as resp:
            metrics_txt = resp.read().decode("utf-8")
        assert "epzero_http_requests_total" in metrics_txt
        assert 'epzero_collection_documents{collection="docs"} 2' in metrics_txt

        # Oversized body -> 413 Payload Too Large
        with pytest.raises(urllib.error.HTTPError) as exc:
            _http_json(
                f"{srv2.url}/collections/docs/search",
                method="POST",
                api_key=api_key,
                body={"mode": "dense", "vector": [0.0] * 2000},
            )
        assert exc.value.code == 413

        # The third document has no checkpoint. All three modalities must replay together.
        st, up3 = _http_json(
            f"{srv2.url}/collections/docs/upsert",
            method="POST",
            api_key=api_key,
            body={
                "ids": ["d3"],
                "vectors": [[0.0, 0.0, 1.0, 0.0]],
                "texts": ["crash recovery wal test"],
                "sparse_vectors": [{"indices": [99], "values": [5.0]}],
                "multivectors": [[[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]],
            },
        )
        assert st == 200 and up3["count"] == 3
    wal_path = tmp_path / "srv" / "docs" / "docs.wal"
    assert wal_path.stat().st_size > 0
    with wal_path.open("ab") as f:
        f.write(b"\xff\x00\x00\x00\xde\xad")

    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0, api_key=api_key) as srv3:
        assert srv3.registry.get("docs").collection.recovery["docs_truncated_bytes"] == 6
        st, sres = _http_json(
            f"{srv3.url}/collections/docs/search",
            method="POST",
            api_key=api_key,
            body={"mode": "sparse", "k": 1, "sparse_query": {"indices": [99], "values": [1.0]}},
        )
        assert st == 200 and sres["hits"][0]["id"] == "d3"
        st, mres = _http_json(
            f"{srv3.url}/collections/docs/search",
            method="POST",
            api_key=api_key,
            body={"mode": "dense", "k": 1, "query_tokens": [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]},
        )
        assert st == 200 and mres["hits"][0]["id"] == "d3"


def test_multimodal_collection_and_text_v2(tmp_path):
    # 1. TextIndex v2: CJK bigrams, exact phrase, prefix*, fuzzy max_edits
    ti = epzero.TextIndex()
    ti.add([0, 1, 2], [
        "fast vector search engine 東京大学",
        "search engine for fast vector queries",
        "embedded database with fuzzy matching",
    ])
    lbls, _ = ti.search('"vector search"', k=5)
    assert lbls.tolist() == [0]
    lbls, _ = ti.search("東京大学", k=5)
    assert lbls.tolist()[0] == 0
    lbls, _ = ti.search("embed*", k=5)
    assert lbls.tolist() == [2]
    lbls, _ = ti.search("databse", k=5, max_edits=1)
    assert lbls.tolist() == [2]

    # 2. Standalone Collection.build with dense + text + sparse + multivector + binary
    rng = np.random.default_rng(123)
    vecs = rng.standard_normal((16, 64)).astype(np.float32)
    doc_ids = [f"doc-{i}" for i in range(16)]
    texts = [f"document number {i} {'vector search' if i == 3 else 'other text'}" for i in range(16)]
    sparse_vecs = [{"indices": [i + 1, 100], "values": [3.0, 0.5]} for i in range(16)]
    mvs = [rng.standard_normal((4, 8)).astype(np.float32) for _ in range(16)]
    col = epzero.Collection.build(
        doc_ids, vecs, texts=texts, sparse_vectors=sparse_vecs, multivectors=mvs, binary=True
    )
    assert col.sparse is not None and len(col.sparse) == 16
    assert col.multivector is not None and len(col.multivector) == 16
    assert col.binary is not None and len(col.binary) == 16

    # All retrieval modes + hybrid + stage-2 ColBERT rerank
    r_sp = col.retrieve(["q"], sparse_queries=[{"indices": [8], "values": [1.0]}], k=2, mode="sparse")
    assert r_sp["q"][0][0] == "doc-7"
    r_bin = col.retrieve(["q"], vectors=vecs[5:6], k=3, mode="binary")
    assert r_bin["q"][0][0] == "doc-5"
    r_mv = col.retrieve(["q"], multivector_queries=[mvs[9]], k=2, mode="multivector")
    assert r_mv["q"][0][0] == "doc-9"
    r_hyb = col.retrieve(
        ["q"],
        vectors=vecs[3:4],
        texts=['"vector search"'],
        sparse_queries=[{"indices": [4], "values": [2.0]}],
        multivector_queries=[mvs[3]],
        k=3,
        mode="hybrid",
    )
    assert r_hyb["q"][0][0] == "doc-3"

    # Snapshot save/load roundtrip preserves all modalities
    snap_dir = tmp_path / "snap"
    col.save(str(snap_dir))
    loaded = epzero.Collection.load(str(snap_dir))
    assert loaded.sparse is not None and len(loaded.sparse) == 16
    assert loaded.multivector is not None and len(loaded.multivector) == 16
    assert loaded.binary is not None and len(loaded.binary) == 16
    assert loaded.retrieve(["q"], sparse_queries=[{"indices": [8], "values": [1.0]}], k=1, mode="sparse")["q"][0][0] == "doc-7"

    # Durable Collection.open with all modalities + WAL replay on reopen
    dur_dir = tmp_path / "durable"
    with epzero.Collection.open(
        str(dur_dir), dim=64, metric="cosine", text=True, sparse=True, multivector_dim=8, binary=True
    ) as dcol:
        dcol.add(
            ["a", "b"],
            vecs[:2],
            texts=["alpha vector search", "beta storage"],
            sparse_vectors=[{"indices": [10], "values": [4.0]}, {"indices": [20], "values": [4.0]}],
            multivectors=[mvs[0], mvs[1]],
        )
        # Do NOT checkpoint() before closing — reopen must replay docs.wal cleanly!

    with epzero.Collection.open(str(dur_dir)) as dcol2:
        assert len(dcol2) == 2
        assert dcol2.sparse is not None and len(dcol2.sparse) == 2
        assert dcol2.multivector is not None and len(dcol2.multivector) == 2
        assert dcol2.binary is not None and len(dcol2.binary) == 2
        assert dcol2.retrieve(["q"], sparse_queries=[{"indices": [20], "values": [1.0]}], k=1, mode="sparse")["q"][0][0] == "b"
        assert dcol2.retrieve(["q"], multivector_queries=[mvs[0]], k=1, mode="multivector")["q"][0][0] == "a"
        assert dcol2.retrieve(["q"], vectors=vecs[1:2], k=1, mode="binary")["q"][0][0] == "b"
        dcol2.remove(["a"])
        dcol2.compact()
        assert len(dcol2) == 1 and len(dcol2.sparse) == 1 and len(dcol2.multivector) == 1 and len(dcol2.binary) == 1


def test_presets_and_concurrent_readers_writers():
    import concurrent.futures

    rng = np.random.default_rng(123)
    vecs = rng.standard_normal((1200, 256)).astype(np.float32)

    p_fast = epzero.plan(vecs, metric="cosine", preset="fast")
    assert p_fast.refine is False
    assert p_fast.fill_after is False

    p_stream = epzero.plan(vecs, metric="cosine", preset="streaming")
    assert p_stream.extra_backlinks == 2
    assert p_stream.refine is True

    p_hr = epzero.plan(vecs, metric="cosine", preset="high_recall")
    assert p_hr.M == 32

    # Non-blocking concurrent readers + writers, including crossing initial capacity boundary safely.
    idx = epzero.Index(dim=32, metric="l2", max_elements=350, M=12, ef_construction=64)
    init = rng.standard_normal((200, 32)).astype(np.float32)
    idx.add(init, labels=np.arange(200, dtype=np.uint64))

    def writer(tid: int, start: int):
        trng = np.random.default_rng(1000 + tid)
        batch = trng.standard_normal((100, 32)).astype(np.float32)
        idx.add(batch, labels=np.arange(start, start + 100, dtype=np.uint64))
        return 100

    def reader(tid: int):
        trng = np.random.default_rng(2000 + tid)
        q = trng.standard_normal((10, 32)).astype(np.float32)
        for _ in range(10):
            labels, dists = idx.search(q, k=5, ef=32)
            assert labels.shape == (10, 5)
            assert np.all(np.isfinite(dists)), f"non-finite dists: labels={labels} dists={dists}"
        return 10

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(writer, i, 200 + i * 100) for i in range(3)]
        futs += [pool.submit(reader, i) for i in range(3)]
        for f in futs:
            f.result()
    assert len(idx) == 500


def test_auto_maintain_and_shift_fallback_metrics(tmp_path):
    rng = np.random.default_rng(77)
    n, dim = 400, 128
    sub_a = np.zeros((n, dim), dtype=np.float32)
    sub_b = np.zeros((n, dim), dtype=np.float32)
    sub_a[:, :24] = rng.standard_normal((n, 24)).astype(np.float32) * 3.0
    sub_a[:, 24:] = rng.standard_normal((n, dim - 24)).astype(np.float32) * 0.03
    sub_b[:, 32:64] = rng.standard_normal((n, 32)).astype(np.float32) * 4.0
    sub_b[:, :32] = rng.standard_normal((n, 32)).astype(np.float32) * 0.03
    sub_b[:, 64:] = rng.standard_normal((n, dim - 64)).astype(np.float32) * 0.03

    idx = epzero.Index(dim=dim, metric="l2", max_elements=2 * n, M=16, ef_construction=80,
                       quantization="sq8", keep_vectors=True, nav_dim=32, nav_rotate=True, seed=7)
    idx.train(sub_a)
    idx.add(np.vstack([sub_a, sub_b]))

    # In-distribution queries should have ~0% fallback rate; orthogonal OOD queries should trigger fallback.
    _, _, st_id = idx.search_stats(sub_a[:20], k=5, ef=64, auto_shift_fallback=True)
    _, _, st_ood = idx.search_stats(sub_b[:20], k=5, ef=64, auto_shift_fallback=True)
    assert st_id["queries"] == 20 and st_id["shift_fallback_rate"] <= 0.10
    assert st_ood["queries"] == 20 and st_ood["shift_fallback_rate"] >= 0.80
    tr = idx.trace(sub_b[0], k=5, ef=64, auto_shift_fallback=True)
    assert tr["shift_fallback"] is True

    # Zero-knob auto_maintain: no-op when healthy, compacts + retrains when tombstones/drift cross thresholds.
    col = epzero.Collection.build([f"d{i}" for i in range(100)], sub_a[:100], metric="l2", recall=0.95)
    noop = col.maintain()
    assert noop["actions"] == []
    col.remove([f"d{i}" for i in range(25)])
    rep = col.maintain(tombstone_ratio=0.15)
    assert "compacted" in rep["actions"]
    assert col.index.deleted_count == 0


def test_metrics_time_every_route(tmp_path):
    """Search and write responses are timed from the request's start, per route, as a histogram."""
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        _http_json(f"{srv.url}/collections", method="POST", body={"name": "c", "dim": 4})
        vecs = np.eye(4, dtype=np.float32).tolist()
        _http_json(f"{srv.url}/collections/c/upsert", method="POST", body={"ids": list("abcd"), "vectors": vecs})
        for _ in range(3):
            status, out = _http_json(f"{srv.url}/collections/c/search", method="POST", body={"vector": vecs[0], "k": 2})
            assert status == 200 and out["hits"][0]["id"] == "a"
        with urllib.request.urlopen(f"{srv.url}/metrics", timeout=10) as resp:
            text = resp.read().decode("utf-8")
    rows = dict(line.rsplit(" ", 1) for line in text.splitlines() if line and not line.startswith("#"))
    assert rows['epzero_http_route_duration_seconds_count{route="search"}'] == "3"
    assert float(rows['epzero_http_route_duration_seconds_sum{route="search"}']) > 0
    assert rows['epzero_http_route_duration_seconds_bucket{route="search",le="+Inf"}'] == "3"
    assert rows['epzero_http_route_duration_seconds_count{route="upsert"}'] == "1"
    assert rows['epzero_http_route_duration_seconds_count{route="create"}'] == "1"
    assert float(rows["epzero_http_request_duration_seconds_sum"]) > 0
