"""Seeded model-based test: a Collection against a plain dictionary model.

A random sequence of adds, replacements, removals, metadata patches, rejected batches, checkpoints,
compactions and close/reopen cycles must leave the Collection agreeing with the model after every
step: membership, vectors, metadata, filtered counts, and each document being the top hit for its own
dense vector, keyword and sparse term (a stale label from a replacement would take that slot).
"""
import random

import numpy as np
import pytest

from epzero import Collection

DIM = 8
POOL = [f"d{i}" for i in range(40)]
GROUPS = 4


def _sparse_term(doc):
    return 1000 + POOL.index(doc)


class Model:
    def __init__(self):
        self.docs = {}  # id -> (vector, metadata, sparse weight)

    def snapshot(self):
        return {d: (v.copy(), dict(m), w) for d, (v, m, w) in self.docs.items()}


def _fresh(rng, nprng):
    vec = nprng.standard_normal(DIM).astype(np.float32)
    meta = {"g": rng.randrange(GROUPS), "v": rng.randrange(1000)}
    return vec, meta, float(rng.uniform(0.5, 5.0))


MV_DIM = 4
CONFIGS = {"text-sparse": {}, "all-modalities": {"binary": True, "multivector_dim": MV_DIM, "multivector_metric": "cosine"}}


def _tokens(doc):
    """Two unit tokens per document, fixed by its id, so its own tokens are its best MaxSim match."""
    g = np.random.default_rng(POOL.index(doc) + 77).standard_normal((2, MV_DIM)).astype(np.float32)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def _open(folder, config=None):
    if config is not None:
        # A tiny checkpoint threshold makes automatic checkpoints happen inside the sequence too.
        return Collection.open(folder, dim=DIM, metric="l2", text=True, sparse=True, sync="always",
                               checkpoint_mb=0.01, M=8, ef_construction=64, **config)
    return Collection.open(folder)


def _check(col, model, *, full):
    assert len(col) == len(model.docs)
    for doc in POOL:
        assert (doc in col) == (doc in model.docs), doc
    for doc, (vec, meta, _) in model.docs.items():
        np.testing.assert_allclose(col.get_vector(doc), vec, rtol=1e-6, atol=1e-6)
        assert col.get_metadata(doc) == meta, doc
    for g in range(GROUPS):
        expected = sum(1 for _, m, _ in model.docs.values() if m["g"] == g)
        assert col.count({"g": g}) == expected, g
    if not full or not model.docs:
        return
    docs = sorted(model.docs)
    vectors = np.stack([model.docs[d][0] for d in docs])
    dense = col.retrieve(docs, vectors=vectors, k=1, mode="dense", ef=200)
    keyword = col.retrieve(docs, texts=[f"tok{d}" for d in docs], k=1, mode="keyword")
    sparse = col.retrieve(docs, sparse_queries=[([_sparse_term(d)], [1.0]) for d in docs], k=1, mode="sparse")
    if col.multivector is not None:
        mv = col.retrieve(docs, multivector_queries=[_tokens(d) for d in docs], k=1, mode="multivector")
        for doc in docs:
            assert [hit for hit, _ in mv[doc]] == [doc], ("multivector", doc, mv[doc])
    if col.binary is not None:
        binary = col.retrieve(docs, vectors=vectors, k=len(POOL), mode="binary")
        for doc in docs:
            hits = [hit for hit, _ in binary[doc]]
            assert set(hits) <= set(docs) and doc in hits, ("binary", doc, hits)
    for doc in docs:
        assert [hit for hit, _ in dense[doc]] == [doc], ("dense", doc, dense[doc])
        assert [hit for hit, _ in keyword[doc]] == [doc], ("keyword", doc, keyword[doc])
        assert [hit for hit, _ in sparse[doc]] == [doc], ("sparse", doc, sparse[doc])
    # A shared term reaches every live document and nothing else.
    shared = col.retrieve(["q"], texts=["shared"], k=len(POOL), mode="keyword")["q"]
    assert sorted(hit for hit, _ in shared) == docs
    grouped = col.retrieve(["q"], vectors=vectors[:1], k=len(POOL), mode="dense", ef=200, where={"g": 0})["q"]
    assert sorted(hit for hit, _ in grouped) == sorted(d for d in docs if model.docs[d][1]["g"] == 0)


def _add(col, model, rng, nprng):
    ids = rng.sample(POOL, rng.randint(1, 4))
    items = [_fresh(rng, nprng) for _ in ids]
    invalid = rng.random() < 0.15
    metas = [dict(m) for _, m, _ in items]
    if invalid:
        metas[rng.randrange(len(metas))] = {"g": 0, "v": 2**100}
    before = model.snapshot()
    args = dict(texts=[f"tok{d} shared" for d in ids], metadatas=metas,
                sparse_vectors=[([_sparse_term(d), 1], [w, 0.1]) for d, (_, _, w) in zip(ids, items)])
    if col.multivector is not None:
        args["multivectors"] = [_tokens(d) for d in ids]
    if invalid:
        with pytest.raises((ValueError, TypeError, RuntimeError, OverflowError)):
            col.add(ids, np.stack([v for v, _, _ in items]), **args)
        assert model.snapshot().keys() == before.keys()
        return
    col.add(ids, np.stack([v for v, _, _ in items]), **args)
    for doc, item in zip(ids, items):
        model.docs[doc] = item


def _remove(col, model, rng):
    ids = rng.sample(POOL, rng.randint(1, 3))
    assert col.remove(ids) == sum(1 for d in ids if d in model.docs)
    for doc in ids:
        model.docs.pop(doc, None)


def _patch(col, model, rng):
    ids = rng.sample(POOL, rng.randint(1, 3))
    updates = {d: {"v": rng.randrange(1000)} for d in ids}
    if rng.random() < 0.2 and any(d in model.docs for d in ids):
        bad = next(d for d in ids if d in model.docs)
        updates[bad] = {"v": 2**100}
        with pytest.raises((ValueError, TypeError, RuntimeError, OverflowError)):
            col.update_metadata_many(updates)
        return
    changed = col.update_metadata_many(updates)
    assert changed == sum(1 for d in ids if d in model.docs)
    for doc, upd in updates.items():
        if doc in model.docs:
            model.docs[doc][1].update(upd)


@pytest.mark.parametrize("config", sorted(CONFIGS))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_durable_collection_matches_model(tmp_path, seed, config):
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    model = Model()
    col = _open(tmp_path, CONFIGS[config])
    try:
        for step in range(160):
            r = rng.random()
            if r < 0.45:
                _add(col, model, rng, nprng)
            elif r < 0.62:
                _remove(col, model, rng)
            elif r < 0.75:
                _patch(col, model, rng)
            elif r < 0.82:
                col.checkpoint()
            elif r < 0.88:
                col.compact()
            else:
                col.close()
                col = _open(tmp_path)
            _check(col, model, full=step % 8 == 0)
        col.close()
        col = _open(tmp_path)
        _check(col, model, full=True)
    finally:
        col.close()


@pytest.mark.parametrize("seed", [4, 5])
def test_in_memory_collection_matches_model(tmp_path, seed):
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    model = Model()
    first = _fresh(rng, nprng)
    col = Collection.build(["d0"], first[0][None, :], texts=["tokd0 shared"], metadatas=[dict(first[1])],
                           metric="l2", M=8, threads=1)
    model.docs["d0"] = first
    for step in range(160):
        r = rng.random()
        if r < 0.5:
            ids = rng.sample(POOL, rng.randint(1, 4))
            items = [_fresh(rng, nprng) for _ in ids]
            col.add(ids, np.stack([v for v, _, _ in items]), texts=[f"tok{d} shared" for d in ids],
                    metadatas=[dict(m) for _, m, _ in items])
            for doc, item in zip(ids, items):
                model.docs[doc] = item
        elif r < 0.7:
            _remove(col, model, rng)
        elif r < 0.85:
            _patch(col, model, rng)
        elif r < 0.92:
            col.compact()
        else:
            col.save(tmp_path / f"snap{step}")
            col = Collection.load(tmp_path / f"snap{step}")
        assert len(col) == len(model.docs)
        for doc, (vec, meta, _) in model.docs.items():
            np.testing.assert_allclose(col.get_vector(doc), vec, rtol=1e-6, atol=1e-6)
            assert col.get_metadata(doc) == meta
        if step % 10 == 0 and model.docs:
            docs = sorted(model.docs)
            keyword = col.retrieve(docs, texts=[f"tok{d}" for d in docs], k=1, mode="keyword")
            dense = col.retrieve(docs, vectors=np.stack([model.docs[d][0] for d in docs]), k=1, mode="dense", ef=200)
            for doc in docs:
                assert [h for h, _ in keyword[doc]] == [doc]
                assert [h for h, _ in dense[doc]] == [doc]
