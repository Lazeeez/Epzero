import numpy as np
import pytest

from epzero import Index, TextIndex, ir


@pytest.mark.parametrize("stemmer", ["none", "porter"])
def test_text_compaction_preserves_scores_options_and_empty_documents(tmp_path, stemmer):
    text = TextIndex(k1=1.7, b=0.3, stemmer=stemmer)
    labels = np.arange(900, dtype=np.int64)
    text.add(labels, [f"obsolete{i} common" for i in labels])
    for label in labels[:-3]:
        text.remove(int(label))
    text.add([2000, 2001, 2002], ["cats cats walking", "walking cat", ""])
    queries = ["obsolete899 common", "cats walking", "missing", "cat"]
    expected = [text.search(q, k=20) for q in queries]
    before = text.storage_stats
    compact = text.compact()
    assert compact.stemmer == stemmer
    assert 2002 in compact and len(compact) == 6
    stats = compact.storage_stats
    assert stats["document_slots"] == stats["documents"] == 6
    assert stats["terms"] == stats["live_terms"]
    assert stats["terms"] < before["terms"]
    assert text.storage_stats == before  # Copy API leaves the source unchanged.
    compact.save(tmp_path / "text.bin")
    loaded = TextIndex.load(tmp_path / "text.bin")
    for candidate in (compact, loaded):
        for query, (ids, scores) in zip(queries, expected):
            got_ids, got_scores = candidate.search(query, k=20)
            np.testing.assert_array_equal(got_ids, ids)
            np.testing.assert_array_equal(got_scores, scores)
    for label in (897, 898, 899, 2000, 2001, 2002):
        compact.remove(label)
    empty = compact.compact()
    assert all(value == 0 for value in empty.storage_stats.values())
    empty.add([3000], ["reborn"])
    assert empty.search("reborn")[0].tolist() == [3000]


def test_automatic_text_cleanup_reclaims_dead_vocabulary():
    text = TextIndex(stemmer="none")
    for cycle in range(4096):
        text.add([cycle % 8], [f"word{cycle} shared"])
    stats = text.storage_stats
    # Automatic cleanup triggers at 1024 slots and a dead-document majority.
    assert stats["documents"] == 8
    assert stats["document_slots"] < 1024
    assert stats["terms"] < 1025
    for cycle in range(4088, 4096):
        assert text.search(f"word{cycle}")[0].tolist() == [cycle % 8]


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip"])
@pytest.mark.parametrize("quantization", ["none", "sq8"])
def test_shrink_capacity_round_trip_preserves_vectors_and_can_grow(tmp_path, metric, quantization):
    data = np.random.default_rng(19).normal(size=(40, 8)).astype(np.float32)
    index = Index(dim=8, max_elements=4096, metric=metric, M=4, quantization=quantization)
    if quantization == "sq8":
        index.train(data)
    index.add(data)
    for label in range(37):
        index.remove(label)
    compact = index.compact(threads=1, shrink_capacity=True)
    assert compact.capacity == 3 and len(compact) == 3
    assert compact.memory_bytes < index.memory_bytes
    for label in range(37, 40):
        np.testing.assert_allclose(compact.get_vector(label), index.get_vector(label), atol=1e-6)
    compact.save(tmp_path / "index.bin")
    loaded = Index.load(tmp_path / "index.bin")
    assert loaded.capacity == 3
    loaded.add(data[:5], labels=np.arange(100, 105))
    assert all(label in loaded for label in range(100, 105))


def test_collection_text_failure_does_not_publish_graph_replacement():
    c = ir.Collection.build(["a", "b"], np.eye(2, dtype=np.float32), texts=["alpha", "beta"], M=4)
    c.remove(["b"])
    graph = c.index
    text = c.text
    class Failing:
        @property
        def storage_stats(self):
            return text.storage_stats
        def compact(self):
            raise MemoryError("injected text rebuild failure")
    c.text = Failing()
    with pytest.raises(MemoryError):
        c.compact(shrink_capacity=True)
    assert c.index is graph and c.index.deleted_count == 1


def test_empty_collection_shrink_and_regrow():
    c = ir.Collection.build(["a"], np.ones((1, 4), dtype=np.float32), texts=["old"], M=4)
    c.remove(["a"])
    c.compact(shrink_capacity=True)
    assert c.index.capacity == 1 and c.text.storage_stats["terms"] == 0
    c.add(["new"], np.ones((1, 4), dtype=np.float32), texts=["fresh"])
    assert c.retrieve(["q"], texts=["fresh"], mode="keyword")["q"][0][0] == "new"
