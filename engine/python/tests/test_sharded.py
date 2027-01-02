import json

import numpy as np
import pytest

import epzero
from epzero.shard_cli import main


def vectors():
    return np.random.default_rng(991).normal(size=(320, 24)).astype("f")


def test_cli_snapshot_lifecycle(tmp_path, capsys):
    data = str(tmp_path / "x.npy")
    np.save(data, vectors())
    folder = str(tmp_path / "store")

    def run(*args):
        assert main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    original = run("build", folder, data, "--budget-mib", "32")["generation"]
    assert run("verify", folder)["rows"] == 320
    assert run("calibrate", folder, data, "--k", "1")["measurements"]
    changed = run("repartition", folder, "--rows-per-shard", "100")
    assert changed["shards"] == 4
    assert run("activate", folder, original, "--expected-generation", changed["generation"])["shards"] == 1
    assert main(["verify", folder, "--generation", "../bad"]) == 1


@pytest.mark.parametrize("compression", ["none", "sq8"])
def test_streamed_search_and_calibration(tmp_path, compression):
    x = vectors()
    np.save(tmp_path / "source.npy", x)
    index = epzero.ShardedIndex.build(tmp_path / "graph", np.load(tmp_path / "source.npy", mmap_mode="r"),
                                      rows_per_shard=109, quantization=compression, threads=2)
    assert index.shards == 3 and len(index) == 320
    assert index.verify()["rows"] == 320
    queries = x[::31]
    expected = np.argsort(((queries[:, None] - x) ** 2).sum(axis=2), axis=1)
    ids, distances = index.search(queries, k=7, exact=True, workers=2)
    np.testing.assert_array_equal(ids, expected[:, :7])
    assert (distances[:, 0] == 0).all()
    ids, distances = index.search(x[[300]], k=5, filter=[-1, 300, 2, 2, 177, 500], workers=3)
    assert ids[0, 0] == 300 and set(ids[0, :3]) == {2, 177, 300}
    assert (ids[0, 3:] == -1).all() and np.isinf(distances[0, 3:]).all()
    assert (index.search(queries, filter=[])[0] == -1).all()
    plan = index.calibrate(queries, k=5, target=0.95)
    assert plan["measurements"]
    assert plan["search"].get("exact") or plan["measurements"][-1]["recall"] >= 0.95
    assert index.search(queries, k=5, **plan["search"])[0].shape == (len(queries), 5)


def test_rebuild_interruption_and_verified_rollback(tmp_path):
    x = vectors()
    first = epzero.ShardedIndex.build(tmp_path, x, rows_per_shard=100)
    bad = x.copy()
    bad[-1, 1] = np.nan
    with pytest.raises(ValueError, match="invalid vectors"):
        epzero.ShardedIndex.build(tmp_path, bad, rows_per_shard=100)
    assert epzero.ShardedIndex.open(tmp_path).generation == first.generation
    latest = epzero.ShardedIndex.build(tmp_path, x[::-1], rows_per_shard=170)
    assert first.search(x[:1], exact=True)[0][0, 0] == 0
    assert latest.search(x[:1], exact=True)[0][0, 0] == len(x) - 1
    with pytest.raises(RuntimeError, match="changed"):
        first.activate(expected_generation=first.generation)
    first.activate(expected_generation=latest.generation)
    assert epzero.ShardedIndex.open(tmp_path).generation == first.generation
    with (tmp_path / latest.generation / "0.epz").open("r+b") as f:
        f.write(b"oops")
    with pytest.raises(ValueError, match="checksum mismatch"):
        latest.activate(expected_generation=first.generation)
    assert epzero.ShardedIndex.open(tmp_path).generation == first.generation


def test_online_repartition_preserves_pinned_readers(tmp_path):
    x = vectors()[:311]
    original = epzero.ShardedIndex.build(tmp_path, x, rows_per_shard=108)
    expected = original.search(x[::5], k=7, exact=True)
    split = original.repartition(69)
    assert split.shards == 5
    with pytest.raises(RuntimeError, match="changed"):
        original.repartition(120)
    merged = split.repartition(200, threads=2)
    assert merged.shards == 2
    for view in (original, split, merged, epzero.ShardedIndex.open(tmp_path)):
        actual = view.search(x[::5], k=7, exact=True)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1])
    with pytest.raises(KeyError):
        original._load(0).get_vectors(np.array([0, len(x)]))


def test_budget_and_mapped_search(tmp_path):
    x = vectors()
    with pytest.raises(ValueError, match="budget"):
        epzero.ShardedIndex.build(tmp_path, x, memory_bytes=1)
    if epzero.__edition__ == "pro":
        index = epzero.ShardedIndex.build(tmp_path, x, mapped=True, rows_per_shard=200, quantization="sah4")
        assert index.verify()["shards"] == 2
        assert index.search(x[-1:], k=1, exact=True)[0].item() == len(x) - 1
    else:
        with pytest.raises(ValueError, match="Pro"):
            epzero.ShardedIndex.build(tmp_path, x, mapped=True)
