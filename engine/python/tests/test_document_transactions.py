"""Document publication, legacy recovery and the REST write contract."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import zlib

import numpy as np
import pytest

from epzero import Collection, Database, EpzeroServer, MultiVectorIndex, SparseIndex, ir


def _record(payload):
    raw = json.dumps(payload).encode()
    return struct.pack("<II", len(raw), zlib.crc32(raw)) + raw


def test_journal_is_lazy_and_accounts_for_torn_tail(tmp_path):
    path = tmp_path / "test.wal"
    first = _record({"seq": 1})
    second = _record({"seq": 2})
    path.write_bytes(first + second + struct.pack("<II", 0xffffffff, 0))
    reader = ir._WalReader(path)
    records = iter(reader)
    assert next(records) == {"seq": 1}
    assert (reader.count, reader.valid_bytes) == (1, len(first))
    assert list(records) == [{"seq": 2}]
    assert (reader.count, reader.valid_bytes, reader.truncated_bytes) == (2, len(first + second), 8)


def test_replace_and_retire_one_frame_with_durable_retry(tmp_path):
    batch = dict(doc_ids=["a"], vectors=[[1, 1]], texts=["current"], batch_id="update")
    with Collection.open(str(tmp_path), dim=2, text=True) as col:
        col.add(["a", "b", "keep"], [[1, 0], [0, 1], [1, 1]], texts=["old", "tail", "unrelated"])
        with pytest.raises(TypeError, match="retire_ids"):
            col.add(**batch, retire_ids="b")
        with pytest.raises(ValueError, match="disjoint"):
            col.add(**batch, retire_ids=["a"])
        with pytest.raises(ValueError, match="finite"):
            col.add(["a"], [[float("nan"), 1]], texts=["invalid"], retire_ids=["b"])
        assert "a" in col and "b" in col
        assert col.add(**batch, retire_ids=["b", "missing", "b"])
        assert len(list(ir._WalReader(tmp_path / "docs.wal"))) == 2
    with Collection.open(str(tmp_path)) as col:
        assert "a" in col and "b" not in col and "keep" in col
        assert not col.retrieve(["q"], texts=["tail"], mode="keyword", k=3)["q"]
        col.add(["b"], [[0, 1]], texts=["reintroduced"])
        assert not col.add(**batch, retire_ids=["missing", "b"])
        with pytest.raises(ValueError, match="different contents"):
            col.add(**batch, retire_ids=["keep"])
        assert "b" in col and "keep" in col


def test_corrupt_complete_frame_preserves_later_writes(tmp_path):
    with Collection.open(str(tmp_path), dim=2) as col:
        col.add(["a"], [[1, 0]])
        col.add(["b"], [[0, 1]])
        col.add(["c"], [[1, 1]])
    path = tmp_path / "docs.wal"
    original = path.read_bytes()
    damaged = bytearray(original)
    offset = 8 + struct.unpack_from("<I", original)[0]
    damaged[offset + 4] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match=f"checksum mismatch at byte {offset}"):
        Collection.open(str(tmp_path))
    assert path.read_bytes() == damaged
    path.write_bytes(original)
    with Collection.open(str(tmp_path)) as col:
        assert all(key in col for key in ("a", "b", "c"))


def _post(server, path, body):
    req = urllib.request.Request(server.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


@pytest.mark.parametrize("durable", [False, True])
def test_rejected_batch_preserves_all_rows(tmp_path, durable):
    ids, vectors = ["a", "b"], np.eye(2, dtype=np.float32)
    metadata = [{"v": 1, "tags": ["original"]}, {"v": 1}]
    if durable:
        col = Collection.open(tmp_path, dim=2, text=True)
        col.add(ids, vectors, texts=ids, metadatas=metadata)
    else:
        col = Collection.build(ids, vectors, texts=ids, metadatas=metadata, M=4, threads=1)
    with col:
        initial = (tmp_path / "docs.wal").read_bytes() if durable else None
        for invalid in ({"v": 2**100}, {"place": {"lat": 91, "lon": 0}}, {"mixed": [1, "x"]}):
            with pytest.raises((ValueError, TypeError, RuntimeError, OverflowError)):
                col.update_metadata_many({"a": {"v": 2}, "b": invalid}, unset={"a": ["tags"]})
            with pytest.raises((ValueError, TypeError, RuntimeError, OverflowError)):
                col.add(["a", "new"], vectors[::-1], texts=["wrong", "new"], metadatas=[{}, invalid])
            assert [col.get_metadata(doc) for doc in ids] == metadata
            np.testing.assert_equal(col.get_vector("a"), vectors[0])
            assert "new" not in col and len(col.index) == 2
            if durable:
                assert (tmp_path / "docs.wal").read_bytes() == initial
    if durable:
        with Collection.open(tmp_path) as reopened:
            assert [reopened.get_metadata(doc) for doc in ids] == metadata
            assert reopened.update_metadata_many({"missing": {}, "b": {"v": 3}}, {"a": ["tags"]}) == 2
        with Collection.open(tmp_path) as reopened:
            assert [reopened.get_metadata(doc) for doc in ids] == [{"v": 1}, {"v": 3}]


@pytest.mark.parametrize("operation", ["replace", "patch", "delete"])
@pytest.mark.parametrize("failure", ["short_write", "fsync"])
def test_journal_io_error_allows_retry(tmp_path, monkeypatch, operation, failure):
    with Collection.open(tmp_path, dim=2) as col:
        col.add(["keep"], [[1, 0]], metadatas=[{"v": 1}])
        wal = tmp_path / "docs.wal"
        before = wal.read_bytes()
        fd = col._wal_fd
        write, sync = os.write, os.fsync
        fired = False

        def short_write(current, data):
            nonlocal fired
            if current == fd:
                if fired:
                    raise OSError("injected write failure")
                fired = True
                return write(current, data[:5])
            return write(current, data)

        def fail_sync(current):
            nonlocal fired
            if current == fd and not fired:
                fired = True
                raise OSError("injected sync failure")
            return sync(current)

        def change():
            if operation == "replace":
                col.add(["keep"], [[0, 1]], metadatas=[{"v": 2}])
            elif operation == "patch":
                col.update_metadata("keep", {"v": 2})
            else:
                assert col.remove(["keep", "keep", "absent"]) == 1

        with monkeypatch.context() as patch:
            patch.setattr(os, "write" if failure == "short_write" else "fsync",
                          short_write if failure == "short_write" else fail_sync)
            with pytest.raises(OSError, match="injected"):
                change()
        assert fired and wal.read_bytes() == before
        assert len(col.index) == 1 and col.get_metadata("keep") == {"v": 1}
        np.testing.assert_array_equal(col.get_vector("keep"), [1, 0])
        change()
    with Collection.open(tmp_path) as reopened:
        if operation == "delete":
            assert "keep" not in reopened and len(reopened.index) == 0
        else:
            assert reopened.get_metadata("keep") == {"v": 2}
            expected = [0, 1] if operation == "replace" else [1, 0]
            np.testing.assert_array_equal(reopened.get_vector("keep"), expected)


@pytest.mark.parametrize("phase", ["before", "after"])
def test_process_exit_at_document_commit(tmp_path, phase):
    with Collection.open(tmp_path, dim=2, text=True, sparse=True, multivector_dim=2, binary=True) as col:
        col.add(["a"], [[1, 0]], texts=["original"], metadatas=[{"v": 1}],
                sparse_vectors=[([1], [10])], multivectors=[[[1, 0]]])
        col.checkpoint()
    program = """
import os, sys
from epzero import Collection
col = Collection.open(sys.argv[1])
append = col._append_wal
def stop(payload):
    if sys.argv[2] == "after":
        append(payload)
    os._exit(73)
col._append_wal = stop
col.add(["a", "b"], [[0, 1], [1, 0]], texts=["current", "second"], metadatas=[{"v": 2}, {}],
        sparse_vectors=[([2], [1]), None], multivectors=[[[0, 1]], None])
"""
    assert subprocess.run([sys.executable, "-c", program, str(tmp_path), phase], timeout=30).returncode == 73
    for _ in range(2):
        with Collection.open(tmp_path) as col:
            current = phase == "after"
            assert ("b" in col) == current and len(col.index) == (2 if current else 1)
            assert col.get_metadata("a") == {"v": 2 if current else 1}
            q = [[0, 1]] if current else [[1, 0]]
            np.testing.assert_array_equal(col.get_vector("a"), q[0])
            assert col.retrieve(["q"], mode="keyword", texts=["current" if current else "original"], k=1)["q"][0][0] == "a"
            assert col.retrieve(["q"], mode="sparse", sparse_queries=[([2 if current else 1], [1])], k=1)["q"][0][0] == "a"
            assert col.retrieve(["q"], mode="multivector", multivector_queries=[q], k=1)["q"][0][0] == "a"
            assert col._labels["a"] in col.binary
            col.checkpoint()


def test_recovery_with_gap_and_closed_handle(tmp_path):
    with Collection.open(tmp_path, dim=2) as closed:
        closed.add(["a"], [[1, 0]])
    with Collection.open(tmp_path) as owner:
        with pytest.raises(RuntimeError, match="closed"):
            closed.add(["foreign"], [[0, 1]])
        assert "foreign" not in owner
    db = Database.open(tmp_path / "vectors", dim=2)
    db.upsert([[0, 1]], labels=[10])
    del db
    with Collection.open(tmp_path) as col:
        assert col.recovery["reconciled_uncommitted_vectors"] == 1 and col.index.live_labels() == [0]
        col.add(["b"], [[0, 1]])
        assert col._labels["b"] > 10


def test_closed_collection_releases_folder_for_removal(tmp_path):
    folder = tmp_path / "docs"
    with Collection.open(folder, dim=2) as col:
        col.add(["a"], [[0, 1]])
    # Keep the closed Python object alive, as a with-statement does for its caller.
    shutil.rmtree(folder)
    with pytest.raises(RuntimeError, match="closed"):
        col.remove(["a"])
    with Collection.open(folder, dim=4) as fresh:
        assert fresh.index.dim == 4 and len(fresh) == 0


@pytest.mark.parametrize("failure", ["retire", "checkpoint"])
def test_committed_change_is_recoverable_after_cleanup_error(tmp_path, monkeypatch, failure):
    with Collection.open(tmp_path, dim=2, text=True, sparse=True) as col:
        col.add(["a"], [[1, 0]], texts=["original"], sparse_vectors=[([1], [10])])
        col.checkpoint()
        with monkeypatch.context() as patch:
            if failure == "retire":
                col_index = col.index

                class InterruptedRetirement:
                    def __getattr__(self, field):
                        return getattr(col_index, field)

                    def remove(self, label):
                        raise OSError("interrupted vector retirement")

                patch.setattr(col, "index", InterruptedRetirement())
            else:
                publish = ir._write_json_atomically

                def interrupt(path, payload):
                    if Path(path).name == "durable.json":
                        raise OSError("interrupted checkpoint publication")
                    publish(path, payload)

                patch.setattr(ir, "_write_json_atomically", interrupt)
                col._checkpoint_bytes = 1
            with pytest.raises(OSError, match="document change committed"):
                col.add(["a"], [[0, 1]], texts=["current"], sparse_vectors=[([2], [1])])
            with pytest.raises(OSError, match="reopen"):
                col.remove(["a"])
    with Collection.open(tmp_path) as col:
        assert len(col.index) == len(col.sparse) == len(col) == 1
        np.testing.assert_array_equal(col.get_vector("a"), [0, 1])
        assert col.retrieve(["q"], mode="keyword", texts=["current"], k=1)["q"][0][0] == "a"
        assert col.retrieve(["q"], mode="sparse", sparse_queries=[([2], [1])], k=1)["q"] == [("a", 1.)]


@pytest.mark.parametrize("missing", ["docs.snapshot.json", "sparse.epzero", "docs.wal", "vectors/CHECKPOINT"])
def test_incomplete_checkpoint_preserves_existing_vectors(tmp_path, missing):
    with Collection.open(tmp_path, dim=2, sparse=True) as col:
        col.add(["a"], [[1, 0]], sparse_vectors=[([1], [1])])
        col.checkpoint()
    path = tmp_path / missing
    saved = path.read_bytes()
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        Collection.open(tmp_path)
    path.write_bytes(saved)
    with Collection.open(tmp_path) as col:
        assert col.index.live_labels() == col.sparse.live_labels() == [0]
        np.testing.assert_array_equal(col.get_vector("a"), [1, 0])


def test_missing_initial_document_journal_preserves_vector_journal(tmp_path):
    with Collection.open(tmp_path, dim=2) as col:
        col.add(["a"], [[1, 0]])
    wal = tmp_path / "docs.wal"
    saved = wal.read_bytes()
    wal.unlink()
    with pytest.raises(ValueError, match="missing docs.wal"):
        Collection.open(tmp_path)
    wal.write_bytes(saved)
    with Collection.open(tmp_path) as col:
        assert "a" in col and len(col.index) == 1


@pytest.mark.parametrize("rollback_reached_disk", [False, True])
def test_uncertain_wal_sync_defers_to_reopen(tmp_path, monkeypatch, rollback_reached_disk):
    with Collection.open(tmp_path, dim=2) as col:
        col.add(["keep"], [[1, 0]], metadatas=[{"v": 1}])
        fd, sync, truncate = col._wal_fd, os.fsync, os.ftruncate

        def fail_sync(handle):
            if handle == fd:
                raise OSError("sync unavailable")
            return sync(handle)

        def rollback(handle, length):
            if handle == fd and not rollback_reached_disk:
                raise OSError("truncate unavailable")
            return truncate(handle, length)

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fail_sync)
            patch.setattr(os, "ftruncate", rollback)
            with pytest.raises(OSError, match="outcome is uncertain"):
                col.add(["keep"], [[0, 1]], metadatas=[{"v": 2}])
            with pytest.raises(OSError, match="reopen"):
                col.remove(["keep"])
    with Collection.open(tmp_path) as col:
        assert len(col.index) == len(col) == 1
        assert col.get_metadata("keep") == {"v": 1 if rollback_reached_disk else 2}
        np.testing.assert_array_equal(col.get_vector("keep"), [1, 0] if rollback_reached_disk else [0, 1])


@pytest.mark.parametrize("ambiguous", [False, True])
def test_recover_legacy_rejected_replacement(tmp_path, ambiguous):
    with Collection.open(tmp_path, dim=2) as col:
        col.add(["old"], [[1, 0]], metadatas=[{"v": 1}])
        col.checkpoint()
    frame = _record({"op": "add", "seq": 2, "labels": [1], "ids": ["old"], "replaced": [0],
                     "metadatas": [{"v": 2**100}]})
    (tmp_path / "docs.wal").write_bytes(frame)
    if ambiguous:
        db = Database.open(tmp_path / "vectors", dim=2)
        db.upsert([[0, 1]], labels=[1])
        del db
        for _ in range(2):
            with pytest.raises(ValueError, match="sequence 2"):
                Collection.open(tmp_path)
        db = Database.open(tmp_path / "vectors", dim=2)
        assert set(db.live_labels()) == {0, 1} and (tmp_path / "docs.wal").read_bytes() == frame
    else:
        with Collection.open(tmp_path) as col:
            assert col.recovery["rejected_legacy_metadata_adds"] == 1
            assert col.get_metadata("old") == {"v": 1}
            np.testing.assert_array_equal(col.get_vector("old"), [1, 0])
            col.add(["old"], [[0, 1]], metadatas=[{"v": 2}])
        with Collection.open(tmp_path) as col:
            assert col.get_metadata("old") == {"v": 2}
            col.checkpoint()
        with Collection.open(tmp_path) as col:
            assert col.recovery["rejected_legacy_metadata_adds"] == 0


def test_rest_replacement_and_rejected_mixed_batch(tmp_path):
    with EpzeroServer(str(tmp_path), port=0) as srv:
        assert _post(srv, "/collections", {"name": "plain", "dim": 2})[0] == 201
        assert _post(srv, "/collections/plain/upsert", {
            "ids": ["bad"], "vectors": [[1, 0]], "sparse_vectors": [{"indices": [1], "values": [1]}],
        })[0] == 400
        assert _post(srv, "/collections", {"name": "docs", "dim": 2, "metric": "l2",
                                           "sparse": True, "multivector_dim": 2})[0] == 201
        upsert = "/collections/docs/upsert"
        for weight, token in ((10, [4, 0]), (1, [1, 1])):
            assert _post(srv, upsert, {"ids": ["a"], "vectors": [[0, 1]],
                         "sparse_vectors": [{"indices": [1], "values": [weight]}], "multivectors": [[token]]})[0] == 200
        for bad in ({"sparse_vectors": []},
                    {"sparse_vectors": [None, {"indices": [1, 1], "values": [3e38, 3e38]}]},
                    {"multivectors": [[[1, 0]], [[1, 2, 3]]]},
                    {"metadatas": [{}, {"v": 2**100}]}):
            assert _post(srv, upsert, {"ids": ["a", "b"], "vectors": [[1, 0], [0, 1]], **bad})[0] == 400
    assert not (tmp_path / "docs" / "sidecars.wal").exists()
    with EpzeroServer(str(tmp_path), port=0) as srv:
        assert len(srv.registry.get("plain").collection) == 0
        for query, score in (({"mode": "sparse", "sparse_query": {"indices": [1], "values": [1]}}, 1),
                             ({"mode": "dense", "query_tokens": [[1, 0]]}, 2**-0.5)):
            status, res = _post(srv, "/collections/docs/search", {**query, "k": 1})
            assert status == 200 and [h["id"] for h in res["hits"]] == ["a"]
            assert res["hits"][0]["score"] == pytest.approx(score)
        assert _post(srv, upsert, {"ids": ["a"], "vectors": [[1, 0]]})[0] == 200
    with Collection.open(tmp_path / "docs") as col:
        assert len(col) == 1 and len(col.sparse) == len(col.multivector) == 0


def test_interrupted_legacy_sidecar_import_is_retryable(tmp_path, monkeypatch):
    folder = tmp_path / "docs"
    with Collection.open(folder, dim=2, metric="l2") as col:
        col.add(["a", "b"], np.eye(2))
        col.checkpoint()
        col.add(["a"], [[0, 1]])  # label 2 replaces label 0
    legacy = {"sparse": True, "multivector_dim": 2, "multivector_sq8": True}
    (folder / "server_meta.json").write_text(json.dumps(legacy))
    sp, mv = SparseIndex(), MultiVectorIndex(2, quantize_sq8=True)
    for label in (0, 1):
        sp.add(label, [1], [10])
        mv.add(label, [[1, 0]])
    sp.save(folder / "sparse.epzero")
    mv.save(folder / "multivector.epzero")
    wal = _record({"op": "sparse_add", "label": 2, "indices": [1], "values": [1]})
    wal += _record({"op": "mv_add", "label": 2, "tokens": [[0, 1]]})
    wal += _record({"op": "sparse_remove", "label": 1}) + _record({"op": "mv_remove", "label": 1}) + b"torn"
    (folder / "sidecars.wal").write_bytes(wal)
    original = ir._save_native_snapshot

    def interrupt(index, path):
        if Path(path).name == "multivector.epzero":
            raise OSError("injected migration failure")
        original(index, path)

    with monkeypatch.context() as patch:
        patch.setattr(ir, "_save_native_snapshot", interrupt)
        with pytest.raises(OSError, match="migration"):
            Collection.open(folder)
    assert not json.loads((folder / "durable.json").read_text())["sparse"]
    with Collection.open(folder) as col:
        assert col.recovery["legacy_server_sidecars"]["records"] == 4
        assert col.recovery["legacy_server_sidecars"]["ignored_tail_bytes"] == 4
        assert col.sparse.live_labels() == col.multivector.live_labels() == [2]
        assert col.multivector.metric == "cosine" and col.multivector.quantize_sq8
        assert col.multivector.score(2, [[0, 1]]) == pytest.approx(1, abs=1e-4)
        col.remove(["a"])
    with Collection.open(folder) as col:
        assert "legacy_server_sidecars" not in col.recovery
        assert "b" in col and len(col.sparse) == len(col.multivector) == 0
    assert (folder / "sidecars.wal").read_bytes() == wal
