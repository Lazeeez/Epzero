import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest

from epzero import collection_ids as codec, ir

FIXTURES = Path(__file__).parent / "data"


@pytest.mark.parametrize("layout", ["legacy", "v1"])
def test_released_components_load_and_upgrade_without_rewriting_old_files(tmp_path, layout):
    source = FIXTURES / "collection-released-0.6.0"
    provenance = json.loads((source / "provenance.json").read_text())
    for name, digest in provenance["files"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == digest
    folder = tmp_path / "collection"
    shutil.copytree(source / layout, folder)
    old_files = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    collection = ir.Collection.load(folder)
    assert collection._ids == {2: "c", 3: "d", 4: "a"} and collection._next_label == 5
    assert collection.retrieve(["q"], vectors=np.array([[2, 0, 0, 0]], dtype=np.float32), k=1)["q"][0][0] == "a"
    assert collection.retrieve(["q"], texts=["replacement"], mode="keyword", k=1)["q"][0][0] == "a"
    collection.add(["new"], np.array([[0, 1, 0, 0]], dtype=np.float32), texts=["newword"])
    collection.save(folder)
    manifest = json.loads((folder / "collection.json").read_text())
    assert manifest["version"] == 2
    payload = json.loads((folder / manifest["generation"] / "ids.json").read_text())
    assert payload == {"next_label": 6, "documents": [[2, "c"], [3, "d"], [4, "a"], [5, "new"]]}
    for path, data in old_files.items():
        if path.name != "collection.json":
            assert path.read_bytes() == data
    loaded = ir.Collection.load(folder)
    assert loaded._labels == collection._labels and loaded._next_label == 6
    assert len(ir.Collection.snapshot_inventory(folder)) == (2 if layout == "v1" else 1)


@pytest.mark.parametrize("layout", ["legacy", "v1"])
@pytest.mark.parametrize("publication", ["before", "after"])
def test_process_exit_during_format_migration(tmp_path, layout, publication):
    folder = tmp_path / "collection"
    shutil.copytree(FIXTURES / "collection-released-0.6.0" / layout, folder)
    script = '''
import os, sys
import numpy as np
import epzero
epzero.__path__.insert(0, sys.argv[3])
from epzero import ir
collection = ir.Collection.load(sys.argv[1])
collection.add(["a"], np.array([[3, 0, 0, 0]], dtype=np.float32), texts=["newvalue"])
replace = ir.os.replace
def publish(source, target):
    if sys.argv[2] == "after":
        replace(source, target)
    os._exit(23)
ir.os.replace = publish
collection.save(sys.argv[1])
'''
    child = subprocess.run([sys.executable, "-c", script, str(folder), publication, str(Path(ir.__file__).parent)],
                           capture_output=True, text=True, timeout=30)
    assert child.returncode == 23, child.stdout + child.stderr
    loaded = ir.Collection.load(folder)
    assert loaded._next_label == (6 if publication == "after" else 5)
    word = "newvalue" if publication == "after" else "replacement"
    assert loaded.retrieve(["q"], texts=[word], mode="keyword", k=1)["q"][0][0] == "a"
    if publication == "after":
        assert json.loads((folder / "collection.json").read_text())["version"] == 2
    elif layout == "v1":
        assert json.loads((folder / "collection.json").read_text())["version"] == 1
    else:
        assert not (folder / "collection.json").exists()
    loaded.add(["after-restart"], np.array([[0, 1, 0, 0]], dtype=np.float32), texts=["recovered"])
    loaded.save(folder)
    assert "after-restart" in ir.Collection.load(folder)


@pytest.mark.parametrize("payload", [
    [], {}, {"documents": []}, {"next_label": 1}, {"next_label": 1, "documents": [], "extra": 1},
    {"next_label": True, "documents": []}, {"next_label": 1.0, "documents": []},
    {"next_label": -1, "documents": []}, {"next_label": codec.LABEL_LIMIT + 1, "documents": []},
    {"next_label": 1, "documents": {}}, {"next_label": 1, "documents": [None]},
    {"next_label": 1, "documents": [[0]]}, {"next_label": 1, "documents": [[0, "a", "extra"]]},
    {"next_label": 1, "documents": [[True, "a"]]}, {"next_label": 1, "documents": [[0.0, "a"]]},
    {"next_label": 1, "documents": [[-1, "a"]]}, {"next_label": 1, "documents": [[1, "a"]]},
    {"next_label": 1, "documents": [[0, None]]}, {"next_label": 1, "documents": [[0, 123]]},
    {"next_label": 2, "documents": [[0, "a"], [0, "b"]]},
    {"next_label": 2, "documents": [[0, "a"], [1, "a"]]},
])
def test_invalid_v2_metadata_rejected(payload):
    with pytest.raises(ValueError, match="collection"):
        codec.decode(payload, 2)


def test_duplicate_json_fields_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        json.loads('{"next_label":1,"next_label":2,"documents":[]}', object_pairs_hook=codec.unique_object)


@pytest.mark.parametrize("fault", ["wrong-vector-label", "wrong-text-label", "counter-behind-native-history"])
def test_metadata_must_match_both_native_components(tmp_path, fault):
    c = ir.Collection.build(["a", "b", "c", "d"], np.eye(4, dtype=np.float32),
                            texts=["alpha", "beta", "gamma", "delta"], metric="l2", M=4)
    if fault == "counter-behind-native-history":
        c.remove(["a", "b", "c", "d"])
    c.save(tmp_path)
    folder = tmp_path / json.loads((tmp_path / "collection.json").read_text())["generation"]
    metadata = json.loads((folder / "ids.json").read_text())
    if fault == "wrong-vector-label":
        metadata["documents"][0][0] = 9
        metadata["next_label"] = 10
    elif fault == "wrong-text-label":
        text = ir.TextIndex.load(str(folder / "text.epzero"))
        text.remove(0)
        text.add(np.array([9], dtype=np.int64), ["wrong"])
        text.save(str(folder / "text.epzero"))
    else:
        metadata["next_label"] = 1
    (folder / "ids.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="collection"):
        ir.Collection.load(tmp_path)


def test_last_int64_label_round_trip_then_exhaustion_is_atomic(tmp_path):
    c = ir.Collection.build(["a"], np.ones((1, 4), dtype=np.float32), metric="l2", M=4)
    c._next_label = codec.LABEL_LIMIT - 1
    c.add(["last"], np.zeros((1, 4), dtype=np.float32))
    assert c._labels["last"] == codec.LABEL_LIMIT - 1
    c.compact()
    c.save(tmp_path)
    c = ir.Collection.load(tmp_path)
    assert c._next_label == codec.LABEL_LIMIT
    assert c.retrieve(["q"], vectors=np.zeros((1, 4), dtype=np.float32), k=1)["q"][0][0] == "last"
    before = dict(c._ids)
    with pytest.raises(OverflowError, match="exhausted"):
        c.add(["a"], np.zeros((1, 4), dtype=np.float32))
    assert c._ids == before and c.index.deleted_count == 0


def test_failed_reservation_survives_restart_without_label_reuse(tmp_path):
    c = ir.Collection.build(["a"], np.ones((1, 4), dtype=np.float32), metric="l2", M=4)
    native = c.index
    class Failing:
        def __getattr__(self, name):
            return getattr(native, name)
        def add(self, data, labels):
            native.add(data[:1], labels=labels[:1])
            raise RuntimeError("injected")
    c.index = Failing()
    with pytest.raises(RuntimeError, match="injected"):
        c.add(["a", "new"], np.zeros((2, 4), dtype=np.float32))
    c.index = native
    assert c._ids == {0: "a"} and c._next_label == 3
    c.save(tmp_path)
    c = ir.Collection.load(tmp_path)
    c.add(["a", "new"], np.zeros((2, 4), dtype=np.float32))
    assert c._labels == {"a": 3, "new": 4}


def test_generated_format_seeds_and_randomized_history_round_trip():
    seeds = list((FIXTURES / "collection-metadata").glob("*.json"))
    assert {path.name for path in seeds} == {"valid-v1.json", "valid-v2.json", "empty-exhausted-v2.json"}
    for path in seeds:
        version = 1 if path.name == "valid-v1.json" else 2
        live, next_label = codec.decode(json.loads(path.read_text()), version)
        assert codec.decode(codec.encode(live, next_label), 2) == (live, next_label)
    rng = random.Random(20261202)
    # The oracle tracks document IDs -> last allocated label, separately from the codec's representation.
    documents, allocated = {}, 0
    for step in range(3000):
        name = f"doc-{rng.randrange(23)}"
        if rng.randrange(4) == 0:
            documents.pop(name, None)
        else:
            documents[name] = allocated
            allocated += 1
        if step % 17 == 0:
            rows = [[label, doc] for doc, label in documents.items()]
            rng.shuffle(rows)
            value = json.loads(json.dumps({"next_label": allocated, "documents": rows}))
            live, counter = codec.decode(value, 2)
            assert {doc: label for label, doc in live.items()} == documents and counter == allocated
            assert len(live) <= 23
            if rows:
                bad = copy.deepcopy(value)
                bad["documents"].append(bad["documents"][0])
                with pytest.raises(ValueError):
                    codec.decode(bad, 2)
