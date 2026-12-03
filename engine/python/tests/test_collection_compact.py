import numpy as np
import pytest

from epzero import ir


def test_compaction_preserves_labels_text_and_future_updates(tmp_path):
    vectors = np.eye(4, dtype=np.float32)
    collection = ir.Collection.build(["a", "b", "c", "d"], vectors,
        texts=["alpha", "beta", "gamma", "delta"], metric="l2", M=4)
    collection.add(["a"], vectors[[0]] * 2, texts=["replacement"])
    collection.remove(["b"])
    labels = collection._labels.copy()
    retired_slots = collection._next_label - len(collection)
    result = collection.compact()
    assert result["removed_tombstones"] == 2
    assert collection.index.deleted_count == 0 and len(collection.index) == 3
    assert collection._labels == labels and collection._next_label - len(collection) == retired_slots
    assert len(collection._ids) == len(collection)
    for doc, expected in (("a", vectors[0] * 2), ("c", vectors[2]), ("d", vectors[3])):
        np.testing.assert_array_equal(collection.index.get_vector(labels[doc]), expected)
    assert collection.retrieve(["q"], texts=["replacement"], mode="keyword", k=1)["q"][0][0] == "a"
    collection.save(tmp_path)
    loaded = ir.Collection.load(tmp_path)
    loaded.add(["b"], vectors[[1]], texts=["new beta"])
    loaded.add(["a"], vectors[[0]] * 3, texts=["latest"])
    assert len(loaded) == 4 and loaded.index.deleted_count == 1
    assert loaded.retrieve(["q"], vectors=vectors[[0]] * 3, k=1)["q"][0][0] == "a"
    loaded.save(tmp_path)
    assert len(ir.Collection.load(tmp_path)) == 4


def test_failed_compaction_keeps_original_graph():
    collection = ir.Collection.build(["a"], np.ones((1, 4), dtype=np.float32), metric="l2", M=4)
    native = collection.index
    class Failing:
        def __getattr__(self, name):
            return getattr(native, name)
        def compact(self, **kwargs):
            raise MemoryError("injected allocation failure")
    collection.index = Failing()
    original = collection.index
    with pytest.raises(MemoryError):
        collection.compact()
    assert collection.index is original
    assert collection.retrieve(["q"], vectors=np.ones((1, 4), dtype=np.float32), k=1)["q"][0][0] == "a"


def test_compact_empty_collection_can_grow_again(tmp_path):
    collection = ir.Collection.build(["a"], np.ones((1, 4), dtype=np.float32), metric="l2", M=4)
    collection.remove(["a"])
    assert collection.compact()["removed_tombstones"] == 1
    collection.save(tmp_path)
    loaded = ir.Collection.load(tmp_path)
    loaded.add(["new"], np.zeros((1, 4), dtype=np.float32))
    assert loaded.retrieve(["q"], vectors=np.zeros((1, 4), dtype=np.float32), k=1)["q"][0][0] == "new"


@pytest.mark.parametrize("threads", [0, -1, True, 1.5])
def test_invalid_compaction_threads(threads):
    collection = ir.Collection.build(["a"], np.ones((1, 4), dtype=np.float32), metric="l2", M=4)
    with pytest.raises(ValueError, match="positive integer"):
        collection.compact(threads=threads)
