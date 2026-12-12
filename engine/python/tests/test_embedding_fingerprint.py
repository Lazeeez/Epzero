"""The embedding fingerprint: which model and conventions produced a collection's vectors."""
import json
import urllib.request

import numpy as np
import pytest

from epzero import Collection
from epzero.server import EpzeroServer

MODEL = {"model": "nomic-embed-text-v1.5", "revision": "abc123", "normalize": True, "query_prefix": "search_query: "}


def test_durable_fingerprint_is_kept_checked_and_adopted(tmp_path):
    with Collection.open(tmp_path / "c", dim=2, embedding=MODEL) as col:
        assert col.embedding == dict(sorted(MODEL.items()))
        col.add(["a"], [[1, 0]])
        col.checkpoint()
    with Collection.open(tmp_path / "c") as col:  # no fingerprint given: no check, the stored one is reported
        assert col.embedding == dict(sorted(MODEL.items()))
    with Collection.open(tmp_path / "c", embedding=dict(MODEL)) as col:
        assert "a" in col
    with pytest.raises(ValueError, match="revision"):
        Collection.open(tmp_path / "c", embedding={**MODEL, "revision": "def456"})
    with Collection.open(tmp_path / "c") as col:  # the rejected open left the folder usable
        assert len(col) == 1 and col.embedding["revision"] == "abc123"

    with Collection.open(tmp_path / "legacy", dim=2) as col:
        col.add(["a"], [[1, 0]])
        assert col.embedding is None
    with Collection.open(tmp_path / "legacy", embedding=MODEL) as col:
        assert col.embedding["model"] == MODEL["model"]
    with pytest.raises(ValueError, match="model"):
        Collection.open(tmp_path / "legacy", embedding={**MODEL, "model": "other"})


@pytest.mark.parametrize("bad", [{}, {"model": ["list"]}, {"dimension": 3}, {"x": float("nan")}, "model-name"])
def test_invalid_fingerprints_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        Collection.open(tmp_path / "c", dim=2, embedding=bad)
    with pytest.raises(ValueError):
        Collection.build(["a"], np.eye(2, dtype=np.float32)[:1], embedding=bad)


def test_in_memory_fingerprint_survives_save_load_and_to_durable(tmp_path):
    col = Collection.build(["a", "b"], np.eye(2, dtype=np.float32), embedding={**MODEL, "dimension": 2})
    col.save(tmp_path / "snap")
    loaded = Collection.load(tmp_path / "snap")
    assert loaded.embedding == col.embedding and loaded.embedding["dimension"] == 2
    with loaded.to_durable(tmp_path / "durable") as durable:
        assert durable.embedding == col.embedding
    with pytest.raises(ValueError):
        Collection.open(tmp_path / "durable", embedding=MODEL)  # differs: no dimension key


def test_rest_reports_the_fingerprint(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        body = json.dumps({"name": "c", "dim": 2, "embedding": MODEL}).encode()
        req = urllib.request.Request(f"{srv.url}/collections", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert json.load(resp)["embedding"]["model"] == MODEL["model"]
        with urllib.request.urlopen(f"{srv.url}/collections/c", timeout=10) as resp:
            assert json.load(resp)["embedding"] == dict(sorted(MODEL.items()))
