"""Tests for zero-query in-degree diagnostics and zero-memory degree-aware bounded tail repair."""

from __future__ import annotations

import http.client
import json
import numpy as np
import pytest

import epzero
from epzero.server import EpzeroServer


def _make_data(n: int = 1200, dim: int = 32, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, dim), dtype=np.float32)


def _exact_indegree_map(index: epzero.Index) -> dict[int, int]:
    deg = {lbl: 0 for lbl in range(len(index))}
    for lbl in deg:
        for nbr in index.neighbors(lbl, 0):
            if nbr in deg:
                deg[nbr] += 1
    return deg


def test_index_in_degree_stats_and_repair_tail_invariants():
    data = _make_data(1200, 32, seed=11)
    for scope in ("recent_indeg", "recent_tail", "global_indeg"):
        idx = epzero.Index(dim=32, metric="l2", max_elements=1500, M=8, ef_construction=40, seed=11)
        idx.add(data, threads=1)

        stats_before = idx.in_degree_stats()
        assert stats_before["live"] == 1200
        assert stats_before["mean"] > 0.0
        assert stats_before["tail_ratio"] < 1.0  # incremental arrival starvation

        health = idx.health()
        assert "low_indeg_frac" in health
        assert "tail_indeg_ratio" in health
        assert health["low_indeg_frac"] == pytest.approx(stats_before["low_frac"])
        assert health["tail_indeg_ratio"] == pytest.approx(stats_before["tail_ratio"])

        mem_before = idx.memory_bytes
        deg_before = _exact_indegree_map(idx)

        tau = 4
        report = idx.repair_tail(
            budget_frac=0.10,
            scope=scope,
            backlinks_per_target=4,
            ef_repair=64,
            min_safe_indeg=tau,
            threads=2,
        )
        assert idx.memory_bytes == mem_before
        assert report["targets_repaired"] == 120
        assert report["edges_added_free"] + report["edges_replaced"] > 0
        assert report["tail_indeg_after"] >= report["tail_indeg_before"]
        if scope in ("recent_indeg", "recent_tail"):
            assert report["tail_indeg_after"] > report["tail_indeg_before"]

        deg_after = _exact_indegree_map(idx)
        for lbl, d0 in deg_before.items():
            d1 = deg_after[lbl]
            if d0 <= tau:
                assert d1 >= d0
            else:
                assert d1 >= tau

    with pytest.raises(ValueError):
        idx.repair_tail(scope="invalid_scope")
    with pytest.raises(ValueError):
        idx.repair_tail(budget_frac=1.5)


def test_database_and_collection_repair_tail_persists(tmp_path):
    data = _make_data(600, 16, seed=23)
    db_dir = tmp_path / "db"
    db = epzero.Database.open(str(db_dir), dim=16, metric="l2", max_elements=1000, M=8, ef_construction=40)
    db.upsert(data, np.arange(len(data), dtype=np.uint64), threads=1)

    before = db.in_degree_stats()
    rep = db.repair_tail(budget_frac=0.10, scope="recent_indeg", backlinks_per_target=4, ef_repair=64, threads=2)
    assert rep["targets_repaired"] == 60
    assert rep["tail_indeg_after"] > rep["tail_indeg_before"]
    after = db.in_degree_stats()
    assert after["tail_mean"] > before["tail_mean"]
    del db

    reopened = epzero.Database.open(str(db_dir), dim=16, metric="l2")
    persisted = reopened.in_degree_stats()
    assert persisted["tail_mean"] == pytest.approx(after["tail_mean"], rel=1e-6)
    del reopened

    col_dir = tmp_path / "col"
    with epzero.Collection.open(str(col_dir), dim=16, metric="l2") as col:
        ids = [f"d{i}" for i in range(len(data))]
        col.add(ids, data)
        col_before = col.in_degree_stats()
        col_rep = col.repair_tail(budget_frac=0.10, scope="recent_tail", ef_repair=64)
        assert col_rep["targets_repaired"] == 60
        assert col.in_degree_stats()["tail_mean"] > col_before["tail_mean"]


def test_auto_maintain_degree_aware_mode():
    rng = np.random.default_rng(7)
    base = rng.standard_normal((500, 16), dtype=np.float32)
    extra = rng.standard_normal((300, 16), dtype=np.float32)
    idx = epzero.build(base, metric="l2", M=8, ef_construction=40, recall=0.90, threads=2)
    idx.add(extra, recalibrate=False, threads=1)

    dry = epzero.auto_maintain(idx, repair_mode="degree_aware", dry_run=True, threads=2)
    assert dry["actions"] == []
    assert any(step["action"] == "repaired_tail" for step in dry["planned"])

    res = epzero.auto_maintain(idx, repair_mode="degree_aware", threads=2)
    assert "repaired_tail" in res["actions"]
    assert "repair_report" in res
    assert res["repair_report"]["targets_repaired"] > 0
    assert res["health_after"]["tail_indeg_ratio"] >= res["health_before"]["tail_indeg_ratio"]

    with pytest.raises(ValueError):
        epzero.auto_maintain(idx, repair_mode="unknown")


def test_server_repair_endpoint_and_metrics(tmp_path):
    data = _make_data(300, 16, seed=31)
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=15)

        def req(method, path, body=None):
            raw = None if body is None else json.dumps(body).encode()
            conn.request(method, path, raw, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            return resp.status, resp.read()

        status, raw = req("POST", "/collections", {"name": "docs", "dim": 16, "metric": "l2"})
        assert status == 201
        status, raw = req("POST", "/collections/docs/upsert", {
            "ids": [f"d{i}" for i in range(len(data))],
            "vectors": data.tolist(),
        })
        assert status == 200

        status, raw = req("POST", "/collections/docs/repair", {
            "budget_frac": 0.10,
            "scope": "recent_indeg",
            "backlinks_per_target": 4,
            "ef_repair": 64,
        })
        assert status == 200
        report = json.loads(raw)
        assert report["targets_repaired"] == 30
        assert report["tail_indeg_after"] >= report["tail_indeg_before"]

        status, raw = req("GET", "/openapi.json")
        assert status == 200
        spec = json.loads(raw)
        assert "/collections/{name}/repair" in spec["paths"]
        assert "Repair" in spec["components"]["schemas"]

        status, raw = req("GET", "/metrics")
        assert status == 200
        metrics_txt = raw.decode("utf-8")
        assert 'epzero_collection_low_indeg_frac{collection="docs"}' in metrics_txt
        assert 'epzero_collection_tail_indeg_ratio{collection="docs"}' in metrics_txt
