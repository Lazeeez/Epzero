"""Actual Epzero adapter against the pinned upstream VIBE API; synthetic correctness only."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

UPSTREAM = Path(os.environ.get("VIBE_TEST_ROOT", "build/vibe-public-submission-20261202")).resolve()
if not UPSTREAM.is_dir():
    pytest.skip(f"upstream VIBE checkout not present at {UPSTREAM}", allow_module_level=True)
sys.path.insert(0, str(UPSTREAM))
from vibe.algorithms.epzero.module import Epzero
from vibe.runner import run_individual_query
import epzero


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "normalized", "ip"])
@pytest.mark.parametrize(("rows", "encoding"), [(320, "none"), (1280, "sq8")])
def test_upstream_runner_and_exact_neighbors(metric, rows, encoding):
    pytest.importorskip("numba")
    rng = np.random.default_rng(721)
    x = rng.normal(size=(rows,16)).astype(np.float32)
    q = rng.normal(size=(6,16)).astype(np.float32)
    if metric == "normalized":
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        q /= np.linalg.norm(q,axis=1,keepdims=True)
    original = x.copy()
    algo = Epzero(metric,16,100)
    algo.fit(x)
    np.testing.assert_array_equal(x,original)
    algo.set_query_arguments(rows)
    attrs, results = run_individual_query(algo,x,q,metric,10,1,False)
    assert attrs['epzero_version'] == epzero.__version__
    plan = json.loads(attrs['epzero_plan'])
    assert attrs['epzero_build_threads'] == attrs['epzero_query_threads'] == 1
    assert plan['seed'] == attrs['epzero_build_seed'] == 42
    assert plan['quantization'] == encoding
    from vibe.distance import metrics
    recalls = []
    for query, (_, pairs) in zip(q,results):
        labels = [p[0] for p in pairs]
        assert len(labels) == len(set(labels)) == 10
        assert all(0 <= i < len(x) for i in labels)
        truth = set(np.argsort(metrics[metric].distance(query,x))[:10])
        recalls.append(len(truth.intersection(labels))/10)
    assert np.mean(recalls) >= .95
    assert 'prefetch' in str(algo) and 'rerank' in str(algo)


def test_ood_learning_is_bounded_separate_and_does_not_leak_to_next_fit(monkeypatch):
    rng = np.random.default_rng(64)
    x = rng.normal(size=(160,8)).astype(np.float32)
    learn = rng.normal(size=(1200,8)).astype(np.float32)
    original = learn.copy()
    calls = []
    native = epzero.build
    def record(data, **kw):
        calls.append(kw)
        return native(data,**kw)
    monkeypatch.setattr(epzero,'build',record)
    algo = Epzero('euclidean',8,80)
    algo.fit_ood(x,learn,np.zeros((1200,100),dtype=np.int64))
    expected = np.sort(np.random.default_rng(0).choice(1200,1000,replace=False))
    np.testing.assert_array_equal(calls[0]['queries'],learn[expected])
    np.testing.assert_array_equal(learn,original)
    assert algo.get_additional()['epzero_learning_queries'] == 1000
    assert calls[0]['threads'] == 1 and calls[0]['seed'] == 42
    algo.fit(x)
    assert calls[1]['queries'] is None
    assert algo.get_additional()['epzero_learning_queries'] == 0
    algo.set_query_arguments(1)
    assert len(algo.query(x[0],10)) == 10


def test_plan_metadata_survives_hdf5(tmp_path):
    h5py = pytest.importorskip("h5py")
    x = np.random.default_rng(91).normal(size=(80,8)).astype(np.float32)
    algo = Epzero('euclidean',8,40); algo.fit(x)
    with h5py.File(tmp_path/'attrs.hdf5','w') as out:
        out.attrs.update(algo.get_additional())
        out.attrs['name'] = str(algo)
    with h5py.File(tmp_path/'attrs.hdf5','r') as saved:
        assert json.loads(saved.attrs['epzero_plan'])['M'] == 8
