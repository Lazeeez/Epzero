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


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_checkpoint_verifies_retry_history_before_open(tmp_path, damage):
    root = tmp_path / "docs"
    with Collection.open(root, dim=4) as collection:
        for i in range(2):
            collection.add(["a"], _vectors(1, i), batch_id=f"batch-{i}")
            collection.checkpoint()
    ledger = root / json.loads((root / "durable.json").read_text())["batch_ledger"]["file"]
    if damage == "missing":
        ledger.unlink()
    else:
        ledger.write_text('{"version": 1, "batches": []}')
    with pytest.raises(ValueError, match="missing batches|checksum mismatch"):
        Collection.open(root)


def test_empty_and_concurrent_retries(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    with Collection.open(tmp_path, dim=4) as col:
        assert col.add([], _vectors(0, 1), batch_id="empty")
        with ThreadPoolExecutor(4) as workers:
            results = list(workers.map(lambda _: col.add(["a"], _vectors(1, 2), batch_id="one"), range(12)))
        assert sum(results) == 1
    with Collection.open(tmp_path) as col:
        assert not col.add([], _vectors(0, 1), batch_id="empty")
        assert not col.add(["a"], _vectors(1, 2), batch_id="one")


def test_interrupted_ledger_publish_preserves_retry_history(tmp_path, monkeypatch):
    import epzero.ir as ir

    original = ir._write_json_atomically

    def fail_manifest(path, payload):
        if str(path).endswith("durable.json"):
            raise OSError("simulated interruption")
        original(path, payload)

    with Collection.open(tmp_path, dim=4) as col:
        col.add(["a"], _vectors(1, 1), batch_id="old")
        col.checkpoint()
        col.add(["b"], _vectors(1, 2), batch_id="new")
        with monkeypatch.context() as m:
            m.setattr(ir, "_write_json_atomically", fail_manifest)
            with pytest.raises(OSError):
                col.checkpoint()
    with Collection.open(tmp_path) as col:
        assert len(col) == 2
        assert not col.add(["a"], _vectors(1, 1), batch_id="old")
        assert not col.add(["b"], _vectors(1, 2), batch_id="new")


@pytest.mark.parametrize("component", ["sparse", "multivector", "binary", "metadata"])
def test_incomplete_snapshot_cannot_be_opened_or_pruned(tmp_path, component):
    data = _vectors(2, 56)
    collection = Collection.build(["a", "b"], data, binary=True,
                                  multivectors=[row[None, :] for row in data],
                                  sparse_vectors=[([7], [1.0]), ([8], [1.0])],
                                  metadatas=[{"x": 1}, {"x": 2}])
    collection.save(tmp_path)
    collection.save(tmp_path)
    manifest = json.loads((tmp_path / "collection.json").read_bytes())
    (tmp_path / manifest["generation"] / (component + ".epzero")).unlink()
    with pytest.raises(ValueError, match="incomplete"):
        Collection.load(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        Collection.prune_snapshots(tmp_path, keep=1, dry_run=False)
    assert len(list(tmp_path.glob("generation-*"))) == 2
