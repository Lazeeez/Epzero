"""End-to-end tests for Database upgrades (filtered search, auto_grow, online compaction)
and crash-safe WAL-backed Collection.open() with rich metadata filtering and aggregations."""

import os
import struct

import numpy as np
import pytest

import epzero
from epzero import ir


def test_database_filtered_search_auto_grow_and_compact(tmp_path):
    rng = np.random.default_rng(7)
    dim = 24
    # Start with tiny capacity (16) and verify default auto_grow=True expands transparently.
    db_dir = str(tmp_path / "db")
    db = epzero.Database.open(db_dir, dim=dim, metric="cosine", max_elements=16, M=8, ef_construction=64)
    assert db.dim == dim
    assert db.capacity == 16

    vecs = rng.normal(size=(120, dim)).astype(np.float32)
    labels = np.arange(100, 220, dtype=np.int64)
    db.upsert(vecs, labels=labels, threads=2)
    assert len(db) == 120
    assert db.capacity >= 120
    assert 150 in db and 999 not in db

    stored = db.get_vector(150)
    assert stored is not None and stored.shape == (dim,)
    expected = vecs[50] / np.linalg.norm(vecs[50])
    np.testing.assert_allclose(stored, expected, atol=1e-5)
    assert db.get_vector(999) is None

    # Filtered search across strategies + empty filter.
    allowed = np.arange(100, 140, dtype=np.int64)
    for strat in ("auto", "exact", "inline", "two-hop"):
        got, dists = db.search(vecs[:5], k=5, ef=64, threads=2, filter=allowed, strategy=strat)
        assert got.shape == (5, 5)
        assert set(got.ravel().tolist()) <= set(allowed.tolist())
        assert np.all(np.isfinite(dists))

    empty_got, empty_dists = db.search(vecs[:2], k=3, filter=np.array([], dtype=np.int64))
    assert np.all(empty_got == -1)
    assert np.all(np.isinf(empty_dists))

    # Delete half, verify deleted_count, run online compaction, reopen and verify persistence.
    for lbl in range(160, 220):
        assert db.remove(lbl)
    assert len(db) == 60
    assert db.deleted_count == 60
    assert db.memory_bytes > 0

    removed = db.compact(threads=2, shrink_capacity=True)
    assert removed == 60
    assert len(db) == 60
    assert db.deleted_count == 0
    assert db.capacity == 60
    del db

    reopened = epzero.Database.open(db_dir, dim=dim, metric="cosine")
    assert len(reopened) == 60
    assert reopened.deleted_count == 0
    got, _ = reopened.search(vecs[:3], k=5, ef=64, filter=allowed)
    assert set(got.ravel().tolist()) <= set(allowed.tolist())


def test_database_auto_grow_false_rejects_overflow(tmp_path):
    rng = np.random.default_rng(1)
    db = epzero.Database.open(str(tmp_path / "fixed"), dim=8, max_elements=10, auto_grow=False)
    db.upsert(rng.normal(size=(10, 8)).astype(np.float32))
    with pytest.raises(ValueError, match="full"):
        db.upsert(rng.normal(size=(5, 8)).astype(np.float32))


def test_collection_metadata_build_save_load_and_pagination(tmp_path):
    assert epzero.Collection is ir.Collection
    rng = np.random.default_rng(42)
    dim = 16
    n = 40
    ids = [f"doc-{i:02d}" for i in range(n)]
    vecs = rng.normal(size=(n, dim)).astype(np.float32)
    texts = [f"vector engine document {i} {'alpha' if i % 2 == 0 else 'beta'}" for i in range(n)]
    metas = [{"group": "even" if i % 2 == 0 else "odd", "rank": i, "title": f"Item {i:02d}"} for i in range(n)]

    col = epzero.Collection.build(ids, vecs, texts=texts, metadatas=metas, metric="cosine")
    assert col.count() == n
    assert col.count({"group": "even"}) == 20
    assert dict(col.facets("group")) == {"even": 20, "odd": 20}
    assert col.stats("rank", {"group": "even"})["count"] == 20
    assert col.get_metadata("doc-02") == {"group": "even", "rank": 2, "title": "Item 02"}

    # Partial metadata update without touching vector/text.
    assert col.update_metadata("doc-02", {"priority": 99}, unset=["title"])
    assert col.get_metadata("doc-02") == {"group": "even", "rank": 2, "priority": 99}
    assert not col.update_metadata("missing", {"a": 1})

    # Filtered dense, keyword, and hybrid retrieval + pagination.
    q = vecs[0:1]
    where = {"$and": [{"group": "even"}, {"rank": {"$lt": 20}}]}
    for mode in ("dense", "keyword", "hybrid"):
        page_all = col.retrieve(["q0"], vectors=q if mode != "keyword" else None,
                                texts=["vector alpha"] if mode != "dense" else None,
                                k=6, mode=mode, where=where)["q0"]
        page_2 = col.retrieve(["q0"], vectors=q if mode != "keyword" else None,
                              texts=["vector alpha"] if mode != "dense" else None,
                              k=3, offset=3, mode=mode, where=where)["q0"]
        assert len(page_all) >= 4
        for doc_id, _ in page_all:
            idx = int(doc_id.split("-")[1])
            assert idx % 2 == 0 and idx < 20
        assert [d for d, _ in page_2] == [d for d, _ in page_all[3:6]]

    # Snapshot save + load preserves metadata and updated fields.
    snap = str(tmp_path / "snap")
    col.save(snap)
    loaded = epzero.Collection.load(snap)
    assert loaded.get_metadata("doc-02") == {"group": "even", "rank": 2, "priority": 99}
    assert loaded.count({"group": "odd"}) == 20


def test_durable_collection_wal_recovery_checkpoint_and_compact(tmp_path):
    rng = np.random.default_rng(123)
    dim = 16
    folder = str(tmp_path / "durable")
    vecs = rng.normal(size=(25, dim)).astype(np.float32)
    ids = [f"d{i}" for i in range(25)]
    texts = [f"epzero durable wal test item {i} {'special' if i < 5 else 'common'}" for i in range(25)]
    metas = [{"tier": "gold" if i < 5 else "silver", "score": float(i)} for i in range(25)]

    with epzero.Collection.open(folder, dim=dim, metric="cosine", text=True, max_elements=8) as col:
        assert col.is_durable
        col.add(ids[:15], vecs[:15], texts=texts[:15], metadatas=metas[:15])
        # Replace d0 with a new vector/text/metadata, remove d1, patch d2 metadata.
        col.add(["d0"], vecs[20:21], texts=["replaced zebra document"], metadatas=[{"tier": "platinum", "score": 100.0}])
        assert col.remove(["d1"]) == 1
        assert col.update_metadata("d2", {"patched": True}, unset=["score"])
        # Guard save() on durable collection.
        with pytest.raises(RuntimeError, match="checkpoint"):
            col.save(str(tmp_path / "other"))

    # Collection.load() rejects durable directory with clear guidance.
    with pytest.raises(ValueError, match="Collection.open"):
        epzero.Collection.load(folder)

    # Reopen WITHOUT prior checkpoint -> replays both vectors WAL and docs.wal!
    with epzero.Collection.open(folder) as col2:
        assert len(col2) == 14
        assert "d1" not in col2
        assert col2.get_metadata("d0") == {"tier": "platinum", "score": 100.0}
        assert col2.get_metadata("d2") == {"tier": "gold", "patched": True}
        assert col2.recovery["docs_replayed"] >= 3
        assert col2.recovery["docs_truncated_bytes"] == 0
        # Hybrid filtered search finds replaced d0.
        res = col2.retrieve(["q"], vectors=vecs[20:21], texts=["zebra"], k=3, mode="hybrid",
                            where={"tier": "platinum"})["q"]
        assert [d for d, _ in res] == ["d0"]

        # Add more docs, compact (which auto-checkpoints), and verify WAL truncated.
        col2.add(ids[15:20], vecs[15:20], texts=texts[15:20], metadatas=metas[15:20])
        stats = col2.compact(threads=2, shrink_capacity=True)
        assert stats["removed_tombstones"] >= 2
        assert os.path.getsize(os.path.join(folder, "docs.wal")) == 0

    # Reopen after checkpoint + compact.
    with epzero.Collection.open(folder) as col3:
        assert len(col3) == 19
        assert col3.recovery["docs_replayed"] == 0
        assert col3.index.deleted_count == 0
        assert col3.get_metadata("d0")["tier"] == "platinum"
        assert col3.count({"tier": {"$in": ["gold", "platinum"]}}) == 4


def test_durable_collection_torn_wal_and_crash_reconciliation(tmp_path):
    rng = np.random.default_rng(9)
    dim = 12
    folder = str(tmp_path / "crash")
    vecs = rng.normal(size=(10, dim)).astype(np.float32)

    with epzero.Collection.open(folder, dim=dim, metric="cosine", text=True) as col:
        col.add(["a", "b", "c"], vecs[:3], texts=["alpha", "beta", "gamma"],
                metadatas=[{"k": 1}, {"k": 2}, {"k": 3}])

    # 1) Append torn / corrupt bytes to docs.wal simulating mid-write crash.
    wal_path = os.path.join(folder, "docs.wal")
    with open(wal_path, "ab") as f:
        f.write(struct.pack("<II", 50, 0xDEADBEEF) + b"partial-corrupt")

    with epzero.Collection.open(folder) as col:
        assert len(col) == 3
        assert col.recovery["docs_truncated_bytes"] == 8 + len(b"partial-corrupt")
        assert set(col.get_metadata("a").items()) == {("k", 1)}

    # 2) Simulate crash between vectors upsert and docs.wal commit (uncommitted vector slot at _next_label).
    vec_db = epzero.Database.open(os.path.join(folder, "vectors"), dim=dim, metric="cosine")
    vec_db.upsert(vecs[4:5], labels=np.array([3], dtype=np.int64))
    del vec_db

    with epzero.Collection.open(folder) as col:
        assert len(col) == 3
        assert col.recovery["reconciled_uncommitted_vectors"] == 1
        assert 3 not in col.index
        # Subsequent add uses label >= 4 cleanly.
        col.add(["d"], vecs[5:6], texts=["delta"], metadatas=[{"k": 4}])
        assert len(col) == 4


def test_durable_collection_quantized_sq8_train_and_retrain_nav(tmp_path):
    rng = np.random.default_rng(77)
    dim = 32
    folder = str(tmp_path / "sq8_durable")
    vecs = rng.normal(size=(80, dim)).astype(np.float32)
    ids = [f"v{i}" for i in range(80)]

    with epzero.Collection.open(folder, dim=dim, metric="cosine", quantization="sq8", nav_dim=16) as col:
        col.train(vecs[:40], threads=2)
        col.add(ids[:40], vecs[:40])
        col.add(ids[40:], vecs[40:])
        col.retrain_nav(nav_dim=16, threads=2)
        col.save(folder)  # Same folder delegates to checkpoint()

    with epzero.Collection.open(folder) as col2:
        assert len(col2) == 80
        res = col2.retrieve(["q"], vectors=vecs[0:1], k=5, mode="dense")["q"]
        assert res[0][0] == "v0"


def test_durable_collection_exclusive_lock_auto_checkpoint_and_batch_meta(tmp_path):
    rng = np.random.default_rng(55)
    dim = 12
    folder = str(tmp_path / "locked_wal")
    vecs = rng.normal(size=(40, dim)).astype(np.float32)
    ids = [f"doc-{i}" for i in range(40)]
    texts = [f"auto checkpoint document payload {i} " + ("x" * 120) for i in range(40)]
    metas = [{"v": i, "tag": "init"} for i in range(40)]

    # Tiny checkpoint_mb (~1 KiB) forces automatic docs.wal checkpointing during writes.
    with epzero.Collection.open(folder, dim=dim, metric="cosine", text=True, checkpoint_mb=0.001) as col:
        # Second writer handle on the same durable directory is rejected immediately.
        with pytest.raises(RuntimeError, match="already open"):
            epzero.Collection.open(folder)

        col.set_extra_backlinks(4)
        col.add(ids[:20], vecs[:20], texts=texts[:20], metadatas=metas[:20])
        # Auto-checkpoint should have truncated docs.wal back to 0.
        assert os.path.getsize(os.path.join(folder, "docs.wal")) == 0

        # Batch metadata update in one WAL commit.
        n_updated = col.update_metadata_many(
            updates={"doc-0": {"tag": "vip", "rank": 1}, "doc-1": {"tag": "vip"}},
            unset={"doc-1": ["v"], "missing": ["v"]},
        )
        assert n_updated == 2

        # Health diagnostics, get_vector, and arrival-bias link refinement work on durable Collections.
        h = col.health(threads=2)
        assert h["live"] == 20 and h["deleted"] == 0
        v0 = col.get_vector("doc-0")
        assert v0 is not None and v0.shape == (dim,)
        assert col.get_vector("missing") is None
        assert col.refine_links(threads=2, ef=32, first=10, around=True) > 0

    # Lock is cleanly released on context exit; reopening succeeds and restores batch metadata.
    with epzero.Collection.open(folder) as col2:
        assert len(col2) == 20
        assert col2.get_metadata("doc-0") == {"v": 0, "tag": "vip", "rank": 1}
        assert col2.get_metadata("doc-1") == {"tag": "vip"}


def test_collection_to_durable_migration_and_snapshot_conflict_detection(tmp_path):
    rng = np.random.default_rng(88)
    dim = 16
    ids = [f"item-{i}" for i in range(30)]
    vecs = rng.normal(size=(30, dim)).astype(np.float32)
    texts = [f"migration keyword document {i} {'needle' if i == 7 else 'hay'}" for i in range(30)]
    metas = [{"cat": "special" if i == 7 else "regular", "num": i} for i in range(30)]

    # 1) Snapshot optimistic conflict detection (if_unmodified=True).
    snap_dir = str(tmp_path / "snap_conflict")
    c0 = epzero.Collection.build(ids[:15], vecs[:15], texts=texts[:15], metadatas=metas[:15])
    c0.save(snap_dir, if_unmodified=True)

    writer_a = epzero.Collection.load(snap_dir)
    writer_b = epzero.Collection.load(snap_dir)
    writer_a.add(ids[15:20], vecs[15:20], texts=texts[15:20], metadatas=metas[15:20])
    writer_a.save(snap_dir, if_unmodified=True)  # succeeds: matches loaded generation

    writer_b.add(ids[20:25], vecs[20:25], texts=texts[20:25], metadatas=metas[20:25])
    with pytest.raises(RuntimeError, match="modified by another writer"):
        writer_b.save(snap_dir, if_unmodified=True)

    # 2) Lossless migration from snapshot Collection into WAL-backed durable Collection.
    durable_dir = str(tmp_path / "migrated_durable")
    with writer_a.to_durable(durable_dir) as dur:
        assert dur.is_durable
        assert len(dur) == 20
        assert dur.get_metadata("item-7") == {"cat": "special", "num": 7}
        res = dur.retrieve(["q"], vectors=vecs[7:8], texts=["needle"], k=3, mode="hybrid",
                           where={"cat": "special"})["q"]
        assert [d for d, _ in res] == ["item-7"]
        dur.add(ids[25:30], vecs[25:30], texts=texts[25:30], metadatas=metas[25:30])

    with epzero.Collection.open(durable_dir) as dur2:
        assert len(dur2) == 25
        assert dur2.get_metadata("item-29") == {"cat": "regular", "num": 29}
        # Cannot overwrite existing durable folder with to_durable.
        with pytest.raises(FileExistsError):
            writer_a.to_durable(durable_dir)
