import json
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pytest

from epzero import ir, snapshots


@pytest.fixture
def collection():
    return ir.Collection.build(["a", "b", "c", "d"], np.eye(4, dtype=np.float32),
                               texts=["alpha", "beta", "gamma", "delta"], metric="l2", M=4)


def test_cleanup_preview_and_retention(collection, tmp_path):
    for _ in range(4):
        collection.save(tmp_path)
    current = json.loads((tmp_path / "collection.json").read_text())["generation"]
    inventory = ir.Collection.snapshot_inventory(tmp_path)
    assert len(inventory) == 4 and sum(e["committed"] for e in inventory) == 1
    preview = ir.Collection.prune_snapshots(tmp_path)
    assert preview["dry_run"] and len(preview["generations"]) == 2 and preview["bytes"] > 0
    assert current not in preview["generations"]
    assert len(ir.Collection.snapshot_inventory(tmp_path)) == 4
    removed = ir.Collection.prune_snapshots(tmp_path, dry_run=False)
    assert removed["generations"] == preview["generations"]
    assert len(ir.Collection.snapshot_inventory(tmp_path)) == 2
    assert len(ir.Collection.load(tmp_path)) == 4


def test_cleanup_preserves_legacy_files_and_other_directories(collection, tmp_path):
    collection.save(tmp_path)
    (tmp_path / "ids.json").write_text("legacy")
    (tmp_path / "user-data").mkdir()
    orphan = tmp_path / ("generation-" + "a" * 32)
    orphan.mkdir()
    (orphan / "vectors.epzero").write_bytes(b"incomplete")
    result = ir.Collection.prune_snapshots(tmp_path, keep=1, dry_run=False)
    assert result["generations"] == [orphan.name]
    assert not orphan.exists()
    assert (tmp_path / "ids.json").read_text() == "legacy"
    assert (tmp_path / "user-data").is_dir()


@pytest.mark.parametrize("fault", ["unexpected-file", "nested-directory", "missing-current-file", "invalid-manifest"])
def test_cleanup_preflight_refuses_unsafe_state(collection, tmp_path, fault):
    collection.save(tmp_path)
    collection.save(tmp_path)
    entries = ir.Collection.snapshot_inventory(tmp_path)
    current = next(tmp_path / e["generation"] for e in entries if e["committed"])
    old = next(tmp_path / e["generation"] for e in entries if not e["committed"])
    if fault == "unexpected-file":
        (old / "user-notes.txt").write_text("keep me")
    elif fault == "nested-directory":
        (old / "subfolder").mkdir()
    elif fault == "missing-current-file":
        (current / "vectors.epzero").unlink()
    else:
        (tmp_path / "collection.json").write_text('{}')
    with pytest.raises(ValueError):
        ir.Collection.prune_snapshots(tmp_path, keep=1, dry_run=False)
    assert (old / "vectors.epzero").exists()


def test_cleanup_rejects_linked_generation(collection, tmp_path):
    collection.save(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "vectors.epzero").write_bytes(b"keep")
    link = tmp_path / ("generation-" + "b" * 32)
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks require platform privileges")
    with pytest.raises(ValueError, match="regular directory"):
        ir.Collection.prune_snapshots(tmp_path, keep=1, dry_run=False)
    assert (outside / "vectors.epzero").read_bytes() == b"keep"


def test_partial_cleanup_failure_preserves_committed_snapshot(collection, tmp_path, monkeypatch):
    collection.save(tmp_path)
    collection.save(tmp_path)
    original = Path.unlink
    count = 0
    def fail_after_one(path, *args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("injected cleanup interruption")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", fail_after_one)
    with pytest.raises(OSError, match="interruption"):
        ir.Collection.prune_snapshots(tmp_path, keep=1, dry_run=False)
    assert len(ir.Collection.load(tmp_path)) == 4
    monkeypatch.setattr(Path, "unlink", original)
    ir.Collection.prune_snapshots(tmp_path, keep=1, dry_run=False)
    assert len(ir.Collection.snapshot_inventory(tmp_path)) == 1


def test_wrapper_read_waits_for_update(collection):
    started, finish, observed = threading.Event(), threading.Event(), threading.Event()
    native = collection.index
    errors = []
    class BlockingIndex:
        def __getattr__(self, name):
            return getattr(native, name)
        def add(self, *args, **kwargs):
            started.set()
            assert finish.wait(5)
            return native.add(*args, **kwargs)
    collection.index = BlockingIndex()
    def update():
        try:
            collection.add(["a"], np.array([[2, 0, 0, 0]], dtype=np.float32), texts=["updated"])
        except BaseException as error:
            errors.append(error)
    def read():
        try:
            assert collection.retrieve(["q"], texts=["updated"], mode="keyword", k=1)["q"][0][0] == "a"
            observed.set()
        except BaseException as error:
            errors.append(error)
    writer = threading.Thread(target=update)
    reader = threading.Thread(target=read)
    writer.start()
    try:
        assert started.wait(5)
        reader.start()
        assert not observed.wait(.1)
    finally:
        finish.set()
        writer.join(5)
        if reader.ident is not None:
            reader.join(5)
    assert not writer.is_alive() and not reader.is_alive()
    assert not errors and observed.is_set()


def test_cleanup_waits_for_reader_in_another_process(collection, tmp_path):
    collection.save(tmp_path)
    collection.save(tmp_path)
    script = '''
import sys
import epzero
epzero.__path__.insert(0, sys.argv[2])
from epzero.snapshots import folder_lock
with folder_lock(sys.argv[1]):
    print("locked", flush=True)
    sys.stdin.readline()
'''
    child = subprocess.Popen([sys.executable, "-c", script, str(tmp_path), str(Path(ir.__file__).parent)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    finished = threading.Event()
    errors = []
    def clean():
        try:
            ir.Collection.prune_snapshots(tmp_path, keep=1, dry_run=False)
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()
    thread = threading.Thread(target=clean)
    try:
        assert child.stdout.readline().strip() == "locked"
        thread.start()
        assert not finished.wait(.15)
        child.communicate("release\n", timeout=5)
        assert finished.wait(5)
        assert child.returncode == 0 and not errors
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()
        if thread.ident is not None:
            thread.join(5)
    assert len(ir.Collection.load(tmp_path)) == 4


@pytest.mark.parametrize("keep", [0, -1, True, 1.5])
def test_invalid_retention(keep, tmp_path):
    with pytest.raises(ValueError):
        ir.Collection.prune_snapshots(tmp_path, keep=keep)
