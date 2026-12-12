"""Retry-safe imports: a batch id applies a batch once, and refuses reuse for different contents."""
import json
import urllib.request

import numpy as np
import pytest

from epzero import Collection
from epzero.server import EpzeroServer


def _vectors(n, seed):
    return np.random.default_rng(seed).normal(size=(n, 4)).astype(np.float32)


@pytest.mark.parametrize("durable", [False, True])
def test_retried_batch_applies_once(tmp_path, durable):
    v = _vectors(3, 1)
    col = (Collection.open(tmp_path / "c", dim=4, text=True) if durable
           else Collection.build(["seed"], _vectors(1, 9), texts=["seed"], metric="l2", M=4, threads=1))
    with col:
        assert col.add(["a", "b"], v[:2], texts=["a", "b"], metadatas=[{"n": 1}, {"n": 2}], batch_id="req-1") is True
        col.update_metadata("a", {"n": 10})  # a later change the retry must not undo
        assert col.add(["a", "b"], v[:2], texts=["a", "b"], metadatas=[{"n": 1}, {"n": 2}], batch_id="req-1") is False
        assert col.get_metadata("a") == {"n": 10}
        with pytest.raises(ValueError, match="different contents"):
            col.add(["a", "b"], v[1:3], texts=["a", "b"], batch_id="req-1")
        assert col.add(["c"], v[2:3], texts=["c"]) is True  # no batch id: always applied
        with pytest.raises(ValueError):
            col.add(["d"], v[:1], texts=["d"], batch_id="")
        if durable:
            col.checkpoint()
            assert col.add(["e"], v[:1], texts=["e"], batch_id="req-2") is True
    if durable:  # ids survive a checkpoint (batches.json) and the journal tail
        with Collection.open(tmp_path / "c") as col:
            assert col.add(["a", "b"], v[:2], texts=["a", "b"], metadatas=[{"n": 1}, {"n": 2}], batch_id="req-1") is False
            assert col.add(["e"], v[:1], texts=["e"], batch_id="req-2") is False
            assert col.get_metadata("a") == {"n": 10} and len(col) == 4


def test_rest_upsert_retry_is_not_applied_twice(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        def post(path, body, headers=None):
            req = urllib.request.Request(f"{srv.url}{path}", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", **(headers or {})})
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.load(resp)
        post("/collections", {"name": "c", "dim": 4})
        body = {"ids": ["a"], "vectors": _vectors(1, 2).tolist()}
        assert post("/collections/c/upsert", body, {"Idempotency-Key": "k1"})["applied"] is True
        again = post("/collections/c/upsert", body, {"Idempotency-Key": "k1"})
        assert again["applied"] is False and again["upserted"] == 0 and again["count"] == 1
        assert post("/collections/c/upsert", {**body, "batch_id": "k2"})["applied"] is True


def test_snapshot_inventory_accepts_every_modality(tmp_path):
    v = _vectors(4, 3)
    col = Collection.build(list("abcd"), v, texts=list("abcd"), metric="l2", M=4, threads=1, binary=True, multivector_metric="cosine",
                           sparse_vectors=[([i], [1.0]) for i in range(4)], multivectors=[v[i:i + 1] for i in range(4)])
    col.save(tmp_path / "snap")
    col.save(tmp_path / "snap")
    inventory = Collection.snapshot_inventory(tmp_path / "snap")
    assert sum(1 for entry in inventory if entry["committed"]) == 1
    Collection.prune_snapshots(tmp_path / "snap", keep=1, dry_run=False)
    assert len(Collection.load(tmp_path / "snap")) == 4
