"""Recovery and read/write isolation with real indexes."""

import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pytest

import epzero
from epzero.ir import Collection


def test_automatic_database_labels_survive_compaction_and_replay(tmp_path):
    path = str(tmp_path / "db")
    db = epzero.Database.open(path, dim=2, metric="l2", max_elements=96)
    db.upsert(np.eye(2, dtype="f"), labels=[0, 2])
    db.upsert(np.array([[3, 3]], dtype="f"))
    assert len(db) == 3
    assert db.remove(0)
    db.compact()
    start = Barrier(4)

    def insert(i):
        start.wait(timeout=10)
        db.upsert(np.full((8, 2), i + 10, dtype="f"), threads=1)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(insert, range(4)))
    assert len(db) == 34
    del db
    gc.collect()
    db = epzero.Database.open(path, dim=2, metric="l2")
    assert len(db) == 34
    np.testing.assert_array_equal(db.get_vector(2), [0, 1])
    np.testing.assert_array_equal(db.get_vector(3), [3, 3])
    assert sorted(int(db.get_vector(i)[0]) for i in range(4, 36)) == sorted(list(range(10, 14)) * 8)


def test_dense_automatic_labels_with_concurrent_float_and_int8_batches():
    index = epzero.Index(2, max_elements=64)
    index.add(np.eye(2, dtype="f"), labels=[0, 2])
    ready = Barrier(4)

    def add(i):
        ready.wait(timeout=10)
        rows = np.full((8, 2), i + 1, dtype=np.int8)
        if i % 2:
            index.add_int8(rows, threads=1)
        else:
            index.add(rows.astype("f"), threads=1)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(add, range(4)))
    assert len(index) == 34
    assert all(i in index for i in range(2, 35))
    np.testing.assert_array_equal(index.get_vector(2), [0, 1])


def test_retrieval_shares_read_lock_and_excludes_mutations():
    rows = np.eye(2, dtype="f")
    col = Collection.build(["a", "b"], rows, metric="l2")
    index = col.index
    entered = Barrier(3)
    release = Event()
    attempted = Event()

    class PausedIndex:
        def __getattr__(self, name):
            return getattr(index, name)

        def search(self, *args, **kwargs):
            entered.wait(timeout=10)
            assert release.wait(timeout=10)
            return index.search(*args, **kwargs)

    col.index = PausedIndex()

    def remove():
        attempted.set()
        return col.remove(["a"])

    with ThreadPoolExecutor(3) as pool:
        readers = [pool.submit(col.retrieve, ["q"], rows[:1], k=1) for _ in range(2)]
        try:
            entered.wait(timeout=10)
            writer = pool.submit(remove)
            assert attempted.wait(timeout=10) and not writer.done()
        finally:
            release.set()
        assert all(task.result()["q"][0][0] == "a" for task in readers)
        assert writer.result() == 1
    assert "a" not in col
    with col._lock.read(), pytest.raises(RuntimeError, match="inside a read"):
        col.remove(["b"])
    assert col.remove(["b"]) == 1
