import numpy as np
import pytest

import epzero


@pytest.fixture
def meta():
    m = epzero.Metadata()
    m.set_many([1, 2, 3, 4], [
        {"source": "faq", "year": 2021, "public": True},
        {"source": "blog", "year": 2024, "score": 0.5},
        {"source": "faq", "year": 2024.0, "public": False},
        {"source": "docs", "score": 0.9},
    ])
    return m


def test_where_syntax(meta):
    assert meta.select({"source": "faq"}).tolist() == [1, 3]
    assert meta.select({"source": ["faq", "docs"]}).tolist() == [1, 3, 4]
    assert meta.select({"year": 2024}).tolist() == [2, 3]  # 2024 and 2024.0 are the same number
    assert meta.select({"source": "faq", "year": {"$gte": 2022}}).tolist() == [3]
    assert meta.select({"year": {"$gt": 2021, "$lt": 2030}}).tolist() == [2, 3]
    assert meta.select({"source": {"$ne": "faq"}}).tolist() == [2, 4]
    assert meta.select({"source": {"$nin": ["faq", "blog"]}}).tolist() == [4]
    assert meta.select({"score": {"$exists": True}}).tolist() == [2, 4]
    assert meta.select({"public": True}).tolist() == [1]  # a bool is not the integer 1 here
    assert meta.select({}).tolist() == [1, 2, 3, 4]
    assert meta.select({"nothing": "x"}).tolist() == []


def test_bad_filters(meta):
    with pytest.raises(ValueError, match="unknown filter operator"):
        meta.select({"year": {"$approx": 3}})
    with pytest.raises(ValueError, match="needs a number"):
        meta.select({"year": {"$gt": "2020"}})
    with pytest.raises(ValueError):
        meta.set(9, {"tags": ["a", 1]})  # mixed-type arrays are invalid
    with pytest.raises(ValueError):
        meta.set(9, {"nested": {"a": 1}})  # arbitrary dicts (non-geo) are invalid


def test_get_remove_save_load(meta, tmp_path):
    assert meta.get(2) == {"source": "blog", "year": 2024, "score": 0.5}
    assert meta.remove(2) and not meta.remove(2) and 2 not in meta and len(meta) == 3
    path = str(tmp_path / "meta.bin")
    meta.save(path)
    loaded = epzero.Metadata.load(path)
    assert loaded.select({"year": {"$gte": 2022}}).tolist() == [3]
    assert loaded.get(1) == {"source": "faq", "year": 2021, "public": True}


def test_filtered_search_matches_brute_force():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(5000, 32)).astype(np.float32)
    queries = rng.normal(size=(20, 32)).astype(np.float32)
    rows = [{"shop": f"s{i % 7}", "price": float(i % 100)} for i in range(5000)]
    meta = epzero.Metadata()
    meta.set_many(None, rows)
    index = epzero.Index(dim=32, max_elements=5000)
    index.add(base, threads=4)
    allowed = meta.select({"shop": ["s1", "s3"], "price": {"$lt": 40}})
    expected = [i for i, r in enumerate(rows) if r["shop"] in ("s1", "s3") and r["price"] < 40]
    assert allowed.tolist() == expected
    labels, _ = index.search(queries, k=10, ef=200, filter=index.filter(allowed))
    truth = np.array(expected)[np.argsort(((queries[:, None, :] - base[expected][None]) ** 2).sum(-1), axis=1)[:, :10]]
    recall = np.mean([len(set(l) & set(t)) / 10 for l, t in zip(labels, truth)])
    assert recall >= 0.95 and set(labels.ravel().tolist()) <= set(expected)


def test_prefix_contains_icase_missing_and_boolean_expr():
    m = epzero.Metadata()
    m.set_many([10, 20, 30, 40], [
        {"title": "Vector Search Engine", "tag": "db", "score": 10.0},
        {"title": "vector indexing guide", "tag": "guide", "score": 20.0},
        {"title": "Graph Algorithms", "tag": "db", "score": 30.0},
        {"title": "BM25 Keyword Ranking", "tag": "ir"},
    ])
    assert m.select({"title": {"$prefix": "Vector"}}).tolist() == [10]
    assert m.select({"title": {"$prefix": "vector", "$icase": True}}).tolist() == [10, 20]
    assert m.select({"title": {"$contains": "search", "$icase": True}}).tolist() == [10]
    assert m.select({"title": {"$contains": "Graph"}}).tolist() == [30]
    assert m.select({"score": {"$exists": False}}).tolist() == [40]
    assert m.select({"$or": [{"tag": "ir"}, {"score": {"$gte": 30}}]}).tolist() == [30, 40]
    assert m.select({"$not": {"tag": "db"}}).tolist() == [20, 40]
    assert m.select({
        "$and": [
            {"$or": [{"tag": "db"}, {"tag": "guide"}]},
            {"$not": {"score": {"$lt": 20}}},
        ]
    }).tolist() == [20, 30]
    assert m.count({"$or": [{"tag": "ir"}, {"tag": "guide"}]}) == 2


def test_patch_facets_and_stats():
    m = epzero.Metadata()
    m.set_many([1, 2, 3, 4], [
        {"cat": "a", "price": 10.0, "note": "keep"},
        {"cat": "a", "price": 20.0},
        {"cat": "b", "price": 30.0},
        {"cat": "c", "price": 40.0},
    ])
    m.patch(1, {"price": 15.0, "extra": True}, unset=["note"])
    assert m.get(1) == {"cat": "a", "price": 15.0, "extra": True}
    m.patch(99, {"cat": "z"})
    assert m.get(99) == {"cat": "z"}
    m.remove(99)

    facets = m.facets("cat")
    assert facets[0] == ("a", 2)
    assert dict(facets) == {"a": 2, "b": 1, "c": 1}
    assert len(m.facets("cat", limit=2)) == 2
    assert m.facets("cat", {"price": {"$gte": 20.0}}, limit=0) == [("a", 1), ("b", 1), ("c", 1)]

    st = m.stats("price")
    assert st["count"] == 4
    assert st["min"] == pytest.approx(15.0)
    assert st["max"] == pytest.approx(40.0)
    assert st["sum"] == pytest.approx(105.0)
    assert st["avg"] == pytest.approx(26.25)

    st_a = m.stats("price", {"cat": "a"})
    assert st_a["count"] == 2 and st_a["avg"] == pytest.approx(17.5)
    assert m.stats("price", {"cat": "none"})["count"] == 0


def test_indexed_prefix_icase_cache_invalidation_and_mixed_types():
    m = epzero.Metadata()
    m.set_many(list(range(500)), [
        {"path": ("Docs/" if i % 5 == 0 else ("docs/" if i % 5 == 1 else "Blog/")) + f"p{i}"}
        for i in range(500)
    ])
    m.set(999, {"path": 123})  # non-string in the same field

    assert len(m.select({"path": {"$prefix": "Docs/"}})) == 100
    assert len(m.select({"path": {"$prefix": "DOCS/", "$icase": True}})) == 200
    assert m.select({"path": {"$eq": "DOCS/P5", "$icase": True}}).tolist() == [5]
    # Negated prefix matches non-string values in the field as well.
    neg = m.select({"$not": {"path": {"$prefix": "docs/", "$icase": True}}})
    assert 999 in neg.tolist() and len(neg) == 301

    # Mutations must invalidate the lazy case-folded index.
    m.patch(5, {"path": "Other/p5"})
    m.remove(1)
    m.set(700, {"path": "dOcS/p700"})
    ic = m.select({"path": {"$prefix": "docs/", "$icase": True}}).tolist()
    assert len(ic) == 199 and 5 not in ic and 1 not in ic and 700 in ic
