"""Information retrieval with Epzero: collections keyed by document id, dense, keyword (BM25) and hybrid
retrieval, TREC run files, relevance judgements and the standard measures.

    from epzero import ir

    collection = ir.Collection.build(doc_ids, vectors, texts=texts, metric="cosine")
    run = collection.retrieve(query_ids, vectors=query_vectors, texts=query_texts, k=100, mode="hybrid")
    ir.write_run(run, "run.txt", tag="epzero-hybrid")          # TREC format, for CLEF, TREC or BEIR
    print(ir.evaluate(run, ir.read_qrels("qrels.txt")))         # nDCG@10, R@100, MAP, MRR@10

Runs are ranked by score (ties by document id, descending) and nDCG uses linear gains. By default,
every query with at least one relevant judgment is scored; evaluate also supports judged and explicit
query populations. A query missing from the run scores 0.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import uuid
import zlib
from collections import OrderedDict
from functools import wraps
from contextlib import contextmanager
from threading import Condition, get_ident
from collections.abc import Iterable, Sequence

import numpy as np

from . import auto
from . import snapshots
from . import collection_ids
from ._core import BinaryIndex, Database, Index, Metadata, MultiVectorIndex, SparseIndex, TextIndex, fuse_rankings


def _parse_sparse_item(item) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(item, dict):
        idx = np.ascontiguousarray(item["indices"], dtype=np.uint32)
        val = np.ascontiguousarray(item["values"], dtype=np.float32)
    else:
        raw_idx, raw_val = item
        idx = np.ascontiguousarray(raw_idx, dtype=np.uint32)
        val = np.ascontiguousarray(raw_val, dtype=np.float32)
    if idx.ndim != 1 or val.ndim != 1 or len(idx) != len(val):
        raise ValueError("each sparse vector must have 1-D indices and values of equal length")
    if not np.isfinite(val).all():
        raise ValueError("sparse vector weights must be finite")
    return idx, val


def _canonical_embedding(value, dim: int) -> dict | None:
    """The embedding fingerprint as stored: a flat dict of JSON scalars, e.g. {"model": ..., "revision": ...,
    "normalize": True, "document_prefix": ..., "query_prefix": ..., "chunking": ...}. Vectors of the same
    dimension from another model are not comparable, which the dimension alone cannot detect."""
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError("embedding must be a non-empty dict, e.g. {'model': ..., 'revision': ...}")
    out = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError("embedding keys must be non-empty strings")
        if item is not None and type(item) not in (str, int, float, bool):
            raise ValueError(f"embedding[{key!r}] must be a string, number, boolean or None")
        if isinstance(item, float) and not np.isfinite(item):
            raise ValueError(f"embedding[{key!r}] must be finite")
        out[key] = item
    if "dimension" in out and out["dimension"] != dim:
        raise ValueError(f"embedding dimension {out['dimension']} does not match the vectors' {dim}")
    return dict(sorted(out.items()))


# The most recent batch ids a collection remembers for retries (Collection.add's batch_id).
_BATCH_ID_LIMIT = 65_536


def _read_batches(root: str, cfg: dict) -> OrderedDict[str, str]:
    # Legacy checkpoints predate the ledger. Once a checkpoint names one,
    # opening an incomplete backup must fail before vector recovery starts.
    ref = cfg.get("batch_ledger")
    if "batch_ledger" in cfg:
        if not isinstance(ref, dict) or ref.get("file") not in ("batches.json", "batches.alt.json"):
            raise ValueError("invalid batch ledger reference")
        name = ref["file"]
    else:
        name = "batches.json"
        if not os.path.exists(os.path.join(root, name)):
            return OrderedDict()
    try:
        with open(os.path.join(root, name), "rb") as f:
            raw = f.read()
    except FileNotFoundError as exc:
        raise ValueError(f"incomplete durable collection, missing {name}") from exc
    if ref is not None and hashlib.sha256(raw).hexdigest() != ref.get("sha256"):
        raise ValueError(f"batch ledger checksum mismatch in {name}")
    data = json.loads(raw, object_pairs_hook=collection_ids.unique_object)
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("batches"), list):
        raise ValueError("invalid batch ledger")
    batches = OrderedDict()
    for pair in data["batches"]:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid batch ledger entry")
        key, digest = pair
        if (not isinstance(key, str) or not 0 < len(key) <= 256 or key in batches
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest) or len(batches) >= _BATCH_ID_LIMIT):
            raise ValueError("invalid batch ledger entry")
        batches[key] = digest
    return batches


def _write_batches(root: str, batches: OrderedDict[str, str]) -> dict:
    # Alternate files so an interrupted checkpoint leaves the previous ledger
    # reachable via durable.json until the new manifest is atomically published.
    manifest = os.path.join(root, "durable.json")
    active = None
    if os.path.isfile(manifest):
        with open(manifest, encoding="utf-8") as f:
            active = json.load(f).get("batch_ledger", {}).get("file")
    name = "batches.json"
    if active == name or (active is None and os.path.exists(os.path.join(root, name))):
        name = "batches.alt.json"
    path = os.path.join(root, name)
    _write_json_atomically(path, {"version": 1, "batches": list(batches.items())})
    with open(path, "rb") as f:
        return {"file": name, "sha256": hashlib.sha256(f.read()).hexdigest()}


def _batch_digest(doc_ids, vectors, texts, metadatas, sparse, multivectors, retire_ids=()) -> str:
    """A digest of a batch's contents, so a retried batch_id can be told from a reused one."""
    h = hashlib.sha256()
    h.update(json.dumps(doc_ids, ensure_ascii=False).encode("utf-8"))
    h.update(np.ascontiguousarray(vectors, dtype=np.float32).tobytes())
    sp = None if sparse is None else [None if x is None else [x[0].tolist(), x[1].tolist()] for x in sparse]
    mv = None if multivectors is None else [None if x is None else x.tolist() for x in multivectors]
    h.update(json.dumps([texts, metadatas, sp, mv], sort_keys=True, ensure_ascii=False, default=repr).encode("utf-8"))
    # Preserve existing retry receipts for ordinary upserts.
    if retire_ids:
        h.update(json.dumps({"retire_ids": sorted(retire_ids)}, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def _check_embedding(stored: dict | None, given: dict | None) -> None:
    if stored is not None and given is not None and stored != given:
        changed = sorted(k for k in set(stored) | set(given) if stored.get(k) != given.get(k))
        raise ValueError(f"embedding fingerprint differs from the collection's in {', '.join(changed)}: stored "
                         f"{stored}, given {given}; vectors from another model or convention are not comparable, "
                         "so build a new collection for them")


def _parse_multivector_item(item, expected_dim: int | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(item, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("each multivector must be a non-empty 2-D float32 array of shape (tokens, dim)")
    if expected_dim is not None and arr.shape[1] != expected_dim:
        raise ValueError(f"expected multivector token dim {expected_dim}, got {arr.shape[1]}")
    if not np.isfinite(arr).all():
        raise ValueError("multivectors must be finite")
    return arr

Run = dict[str, list[tuple[str, float]]]   # query id -> [(document id, score)], best first
Qrels = dict[str, dict[str, int]]           # query id -> {document id: relevance}

DEFAULT_MEASURES = ("nDCG@10", "R@100", "MAP", "MRR@10")


class _CollectionLock:
    """One consistent view across modalities. Waiting mutations precede new readers."""

    def __init__(self):
        self._gate = Condition()
        self._readers = {}
        self._waiting = 0
        self._owner = None
        self._depth = 0

    @contextmanager
    def read(self):
        tid = get_ident()
        with self._gate:
            if tid != self._owner and tid not in self._readers:
                self._gate.wait_for(lambda: self._owner is None and not self._waiting)
            self._readers[tid] = self._readers.get(tid, 0) + 1
        try:
            yield
        finally:
            with self._gate:
                self._readers[tid] -= 1
                if not self._readers[tid]:
                    del self._readers[tid]
                if not self._readers:
                    self._gate.notify_all()

    def __enter__(self):
        tid = get_ident()
        with self._gate:
            if tid != self._owner:
                if tid in self._readers:
                    raise RuntimeError("cannot mutate a collection from inside a read")
                self._waiting += 1
                try:
                    self._gate.wait_for(lambda: self._owner is None and not self._readers)
                finally:
                    self._waiting -= 1
                    if not self._waiting:
                        self._gate.notify_all()
                self._owner = tid
            self._depth += 1
        return self

    def __exit__(self, *exc):
        with self._gate:
            self._depth -= 1
            if not self._depth:
                self._owner = None
                self._gate.notify_all()


def _reading(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock.read():
            self._check_open()
            return method(self, *args, **kwargs)
    return call


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            self._check_open()
            return method(self, *args, **kwargs)
    return call


def _sync_file(path: str) -> None:
    # Native writers have closed their streams; flush their data before publishing the manifest.
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def _sync_directory(path: str) -> None:
    # Windows does not provide directory fsync through Python. Atomic publication still protects
    # against a process interruption there; power-loss durability depends on the filesystem.
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_json_atomically(path: str, payload: dict) -> None:
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _sync_directory(os.path.dirname(path) or ".")


def _save_native_snapshot(index, path: str) -> None:
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        index.save(tmp)
        _sync_file(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _frame_wal_record(payload: dict) -> bytes:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    return struct.pack("<II", len(raw), crc) + raw


class _WalReader:
    """Replay one CRC32 frame at a time. Only incomplete final frames are torn."""

    def __init__(self, path: str):
        self.path = path
        self.count = self.valid_bytes = self.truncated_bytes = 0

    def __iter__(self):
        self.count = self.valid_bytes = self.truncated_bytes = 0
        try:
            stream = open(self.path, "rb")
        except FileNotFoundError:
            return
        with stream:
            size = os.fstat(stream.fileno()).st_size
            while size - self.valid_bytes >= 8:
                pos = self.valid_bytes
                header = stream.read(8)
                if len(header) != 8:
                    raise OSError(f"short journal header read at byte {pos}")
                length, crc = struct.unpack("<II", header)
                if length > size - pos - 8:
                    break
                raw = stream.read(length)
                if len(raw) != length:
                    raise OSError(f"short journal read at byte {pos}")
                if (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
                    raise ValueError(f"journal checksum mismatch at byte {pos}, log left unchanged")
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid JSON in checksummed journal record at byte {pos}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"invalid checksummed journal record at byte {pos}")
                self.valid_bytes += 8 + length
                self.count += 1
                del raw
                yield obj
            self.truncated_bytes = size - self.valid_bytes


def _check_add_record(rec: dict) -> None:
    seq = rec["seq"]
    if rec.get("version", 1) not in (1, 2):
        raise ValueError(f"unknown document add version at sequence {seq}")
    ids = rec["ids"]
    if not isinstance(ids, list) or any(not isinstance(doc, str) for doc in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"invalid document ids at sequence {seq}")
    for labels in (rec["labels"], rec.get("replaced", [])):
        if (not isinstance(labels, list)
                or any(type(label) is not int or not 0 <= label < collection_ids.LABEL_LIMIT for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError(f"invalid document labels at sequence {seq}")
    for key in ("labels", "texts", "metadatas", "sparse_vectors", "multivectors"):
        values = rec.get(key)
        if values is not None and (not isinstance(values, list) or len(values) != len(ids)):
            raise ValueError(f"inconsistent {key} batch at sequence {seq}")
    if any(not isinstance(row, dict) for row in (rec.get("metadatas") or [])):
        raise ValueError(f"invalid metadata rows at sequence {seq}")


class Collection:
    """Documents with string ids, their vectors, optional BM25 text, and optional structured metadata,
    searchable by vector, keyword, or hybrid RRF with full metadata filtering and aggregations.

    Two storage modes:
    - In-memory + atomic snapshots: ``Collection.build(...)``, ``save()``, ``load()``.
    - Crash-safe WAL-backed directory: ``Collection.open(folder, dim=..., ...)`` backed by
      ``epzero.Database`` (C++ CRC32C WAL for vectors) plus a CRC32-framed document/text/metadata WAL.
    """

    def __init__(self, index: Index | Database, text: TextIndex | None, doc_ids: list[str | None],
                 metadata: Metadata | None = None, *, sparse: SparseIndex | None = None,
                 multivector: MultiVectorIndex | None = None, binary: BinaryIndex | None = None):
        self._lock = _CollectionLock()
        self.index = index
        self.text = text
        self.metadata = metadata if metadata is not None else Metadata()
        self.sparse = sparse
        self.multivector = multivector
        self.binary = binary
        self._ids, self._next_label = collection_ids.decode(doc_ids, 1)  # Live label -> document ID only.
        self._labels = {doc: label for label, doc in self._ids.items()}
        self._durable_dir: str | None = None
        self._wal_fd: int | None = None
        self._wal_seq: int = 0
        self._wal_bytes: int = 0
        self._needs_reopen = False
        self._checkpoint_bytes: int = 0
        self._wal_sync: str = "always"
        self._lock_stream = None
        self._recovery: dict | None = None
        self._loaded_generation: str | None = None
        self._loaded_folder: str | None = None
        self._embedding: dict | None = None
        self._batches: OrderedDict[str, str] = OrderedDict()  # batch_id -> contents digest, oldest first

    def _remember_batch(self, batch_id: str | None, digest: str | None) -> None:
        if batch_id is None:
            return
        self._batches[batch_id] = digest or ""
        self._batches.move_to_end(batch_id)
        while len(self._batches) > _BATCH_ID_LIMIT:
            self._batches.popitem(last=False)

    @property
    def embedding(self) -> dict | None:
        """The embedding fingerprint recorded with the collection (None if none was given)."""
        return None if self._embedding is None else dict(self._embedding)

    @property
    def is_durable(self) -> bool:
        return self._durable_dir is not None

    def _check_open(self) -> None:
        if self.is_durable and self._wal_fd is None:
            raise RuntimeError("durable Collection is closed")
        if self._needs_reopen:
            raise OSError("close and reopen the collection to recover its document journal")

    @property
    def recovery(self) -> dict | None:
        return None if self._recovery is None else dict(self._recovery)

    def __enter__(self) -> Collection:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            try:
                if self._wal_fd is not None:
                    try:
                        if self._wal_sync != "always":
                            self.index.flush()
                        os.fsync(self._wal_fd)
                    finally:
                        os.close(self._wal_fd)
                        self._wal_fd = None
            finally:
                # Drop our native handle before releasing the writer lock. On Windows its
                # open vector journal otherwise prevents moving or deleting a closed folder.
                if self.is_durable:
                    self.index = None
                if self._lock_stream is not None:
                    snapshots.release_exclusive_lock(self._lock_stream)
                    self._lock_stream = None

    def __del__(self) -> None:
        fd = getattr(self, "_wal_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            self._wal_fd = None
        lock_stream = getattr(self, "_lock_stream", None)
        if lock_stream is not None:
            snapshots.release_exclusive_lock(lock_stream)
            self._lock_stream = None

    @classmethod
    def open(cls, folder: str, *, dim: int | None = None, metric: str = "cosine", text: bool = False,
             sparse: bool = False, multivector_dim: int = 0, multivector_sq8: bool = False, binary: bool = False,
             multivector_metric: str | None = None,
             sync: str = "always", checkpoint_mb: float = 256.0, quantization: str = "none",
             max_elements: int = 65_536, M: int = 16, ef_construction: int = 200,
             lock: bool = True, embedding: dict | None = None, **db_kwargs) -> Collection:
        """Opens (or creates) a crash-safe WAL-backed Collection directory.

        ``embedding`` records which model and conventions produced the vectors (see ``Collection.embedding``).
        Reopening with a different fingerprint raises; a collection without one adopts the given one.

        Vectors are stored in a C++ WAL-backed ``epzero.Database`` (with ``auto_grow=True`` by default)
        and document IDs, BM25 text, metadata, and optional Sparse/MultiVector/Binary indexes are logged
        in a CRC32-checksummed ``docs.wal``. An exclusive non-blocking process lock prevents concurrent
        writers from corrupting the WAL (released on ``close()`` or context-manager exit). Both WALs
        auto-checkpoint at ``checkpoint_mb``.
        """
        root = os.fspath(folder)
        os.makedirs(root, exist_ok=True)
        lock_stream = snapshots.acquire_exclusive_lock(root, create=True) if lock else None
        col = None
        try:
            meta_path = os.path.join(root, "durable.json")
            vec_dir = os.path.join(root, "vectors")
            wal_path = os.path.join(root, "docs.wal")
            docs_snap = os.path.join(root, "docs.snapshot.json")
            text_snap = os.path.join(root, "text.epzero")
            meta_snap = os.path.join(root, "metadata.epzero")
            sparse_snap = os.path.join(root, "sparse.epzero")
            mv_snap = os.path.join(root, "multivector.epzero")
            bin_snap = os.path.join(root, "binary.epzero")

            checkpoint_seq = 0
            if os.path.exists(meta_path):
                with open(meta_path, encoding="utf-8") as f:
                    cfg = json.load(f)
                dim = int(cfg["dim"])
                metric = str(cfg["metric"])
                text = bool(cfg["text"])
                sparse = bool(cfg.get("sparse", False))
                multivector_dim = int(cfg.get("multivector_dim", 0))
                multivector_sq8 = bool(cfg.get("multivector_sq8", False))
                multivector_metric = cfg.get("multivector_metric", metric)
                binary = bool(cfg.get("binary", False))
                checkpoint_seq = int(cfg.get("checkpoint_seq", 0))
                has_checkpoint = checkpoint_seq > 0 or cfg.get("has_checkpoint", False)
                required = []
                if has_checkpoint:
                    required.extend((docs_snap, meta_snap, wal_path, os.path.join(vec_dir, "CHECKPOINT")))
                    if text:
                        required.append(text_snap)
                    if binary:
                        required.append(bin_snap)
                if has_checkpoint or cfg.get("imported_server_sidecars"):
                    if sparse:
                        required.append(sparse_snap)
                    if multivector_dim:
                        required.append(mv_snap)
                if os.path.isfile(wal_path):
                    required.append(os.path.join(vec_dir, "wal.log"))
                for path in required:
                    if not os.path.isfile(path):
                        raise ValueError(f"incomplete durable collection, missing {os.path.relpath(path, root)}")
                given_embedding = _canonical_embedding(embedding, dim)
                _check_embedding(cfg.get("embedding"), given_embedding)
                adopt_embedding = cfg.get("embedding") is None and given_embedding is not None
            else:
                if dim is None or dim < 1:
                    raise ValueError("dim must be a positive integer when creating a new durable Collection")
                cfg = {
                    "version": 1, "dim": int(dim), "metric": metric, "text": bool(text), "has_checkpoint": False,
                    "sparse": bool(sparse), "multivector_dim": int(multivector_dim),
                    "multivector_sq8": bool(multivector_sq8), "binary": bool(binary), "checkpoint_seq": 0,
                    "multivector_metric": multivector_metric or metric,
                    "embedding": _canonical_embedding(embedding, int(dim)),
                }
                adopt_embedding = False
                _write_json_atomically(meta_path, cfg)
            batches = _read_batches(root, cfg)

            db_kwargs.setdefault("auto_grow", True)
            db = Database.open(vec_dir, dim=dim, metric=metric, max_elements=max_elements, M=M,
                               ef_construction=ef_construction, quantization=quantization, sync=sync,
                               checkpoint_mb=checkpoint_mb, **db_kwargs)
            # A completed snapshot-to-durable conversion can have an empty initial journal.
            # Losing the journal of an incremental collection is a different recovery case.
            if (not os.path.isfile(wal_path) and len(db)
                    and (not os.path.isfile(docs_snap) or db.recovery()["replayed"])):
                raise ValueError("incomplete durable collection, missing docs.wal for stored vectors")

            txt = TextIndex.load(text_snap) if (text and os.path.exists(text_snap)) else (TextIndex() if text else None)
            md = Metadata.load(meta_snap) if os.path.exists(meta_snap) else Metadata()
            sp = SparseIndex.load(sparse_snap) if (sparse and os.path.exists(sparse_snap)) else (SparseIndex() if sparse else None)
            mv = None
            if multivector_dim > 0:
                mv = MultiVectorIndex.load(mv_snap) if os.path.exists(mv_snap) else MultiVectorIndex(
                    dim=multivector_dim, metric=multivector_metric or metric, quantize_sq8=multivector_sq8
                )
            bn = BinaryIndex.load(bin_snap) if (binary and os.path.exists(bin_snap)) else (BinaryIndex(dim_bits=int(dim)) if binary else None)
            if os.path.exists(docs_snap):
                with open(docs_snap, encoding="utf-8") as f:
                    ids, next_label = collection_ids.decode(json.load(f, object_pairs_hook=collection_ids.unique_object), 2)
            else:
                ids, next_label = {}, 0

            col = cls(db, txt, [], metadata=md, sparse=sp, multivector=mv, binary=bn)
            col._ids = ids
            col._next_label = next_label
            col._labels = {doc: label for label, doc in ids.items()}
            col._durable_dir = root
            col._wal_sync = sync
            col._wal_seq = checkpoint_seq
            col._checkpoint_bytes = int(checkpoint_mb * (1 << 20)) if checkpoint_mb > 0 else 0
            col._batches = batches
            records = _WalReader(wal_path)
            replayed = 0
            rejected_legacy_adds = 0
            retired = set()
            preserved = set()
            for rec in records:
                seq = rec.get("seq")
                if type(seq) is not int or seq < 1:
                    raise ValueError("missing or invalid document journal sequence")
                if seq <= checkpoint_seq:
                    continue
                op = rec.get("op")
                if op == "add":
                    _check_add_record(rec)
                    new_labels = rec["labels"]
                    new_ids = rec["ids"]
                    replaced = rec.get("replaced", [])
                    rec_texts = rec.get("texts")
                    rec_metas = rec.get("metadatas")
                    rec_sparse = rec.get("sparse_vectors")
                    rec_mv = rec.get("multivectors")
                    if rec_metas is not None:
                        try:
                            col.metadata.set_many(new_labels, rec_metas)
                        except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
                            # 1.2.1 logged the add before native metadata validation, then rolled
                            # back its new vectors. Only that identifiable outcome can be skipped.
                            cast_failure = not isinstance(exc, RuntimeError) or str(exc).startswith("Unable to cast")
                            old_labels = {col._labels[doc] for doc in new_ids if doc in col._labels}
                            if ("version" in rec or not cast_failure or not new_labels
                                    or old_labels != set(replaced)
                                    or any(label in db or label in col._ids for label in new_labels)):
                                raise ValueError(f"cannot recover metadata for document journal sequence {seq}") from exc
                            for label in new_labels:
                                col.metadata.remove(label)
                            preserved.update(replaced)
                            col._next_label = max(col._next_label, max(new_labels) + 1)
                            col._wal_seq = max(col._wal_seq, seq)
                            rejected_legacy_adds += 1
                            continue
                    for old_l in replaced:
                        col._forget_document(old_l)
                        if old_l in db:
                            retired.add(old_l)
                    for i, (lbl, doc_id) in enumerate(zip(new_labels, new_ids)):
                        col._ids[lbl] = doc_id
                        col._labels[doc_id] = lbl
                        col._next_label = max(col._next_label, lbl + 1)
                        if col.text is not None and rec_texts is not None:
                            col.text.add(np.array([lbl], dtype=np.int64), [rec_texts[i]])
                        if col.sparse is not None and rec_sparse is not None and rec_sparse[i] is not None:
                            s_idx, s_val = _parse_sparse_item(rec_sparse[i])
                            col.sparse.add(lbl, s_idx, s_val)
                        if col.multivector is not None and rec_mv is not None and rec_mv[i] is not None:
                            col.multivector.add(lbl, _parse_multivector_item(rec_mv[i], col.multivector.dim))
                        if col.binary is not None and lbl in db:
                            vec = db.get_vector(lbl)
                            if vec is not None:
                                col.binary.add_float(vec.reshape(1, -1), np.array([lbl], dtype=np.int64))
                    if isinstance(rec.get("batch_id"), str):
                        col._remember_batch(rec["batch_id"], rec.get("digest"))
                    replayed += 1
                elif op == "remove":
                    for lbl in [int(x) for x in rec["labels"]]:
                        col._forget_document(lbl)
                        if lbl in db:
                            retired.add(lbl)
                    replayed += 1
                elif op == "patch_meta":
                    lbl = int(rec["label"])
                    if lbl in col._ids:
                        col.metadata.patch(lbl, rec.get("updates", {}), rec.get("unset", []))
                    replayed += 1
                elif op == "patch_meta_many":
                    for entry in rec.get("entries", []):
                        lbl = int(entry["label"])
                        if lbl in col._ids:
                            col.metadata.patch(lbl, entry.get("updates", {}), entry.get("unset", []))
                    replayed += 1
                else:
                    raise ValueError(f"unknown document journal operation at sequence {seq}: {op!r}")
                col._wal_seq = max(col._wal_seq, seq)

            # Reconcile crash windows between docs.wal and vectors Database WAL:
            # 1) Labels committed in docs.wal whose vector is absent from db (e.g., torn vectors WAL).
            orphan_labels = [lbl for lbl in col._ids if lbl not in db]
            if preserved.intersection(orphan_labels):
                raise ValueError("a rejected legacy replacement is missing its previously committed vector")
            for lbl in orphan_labels:
                col._forget_document(lbl)
            # 2) Finish committed removals and discard uncommitted vectors, including labels
            # beyond a gap left by an earlier rejected batch.
            uncommitted_vectors = 0
            if len(col._ids) != len(db):
                extra = [lbl for lbl in db.live_labels() if lbl not in col._ids]
                if any(lbl < col._next_label and lbl not in retired for lbl in extra):
                    raise ValueError("stored vectors have no corresponding document history, check the collection backup")
                if ("has_checkpoint" not in cfg and not records.count and not os.path.isfile(docs_snap)
                        and db.recovery()["loaded_snapshot"]):
                    raise ValueError("legacy vector snapshot has no document history, check the collection backup")
                for lbl in extra:
                    db.remove(lbl)
                    col._next_label = max(col._next_label, lbl + 1)
                    uncommitted_vectors += int(lbl not in retired)

            flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0)
            wal_fd = os.open(wal_path, flags, 0o644)
            col._wal_fd = wal_fd
            valid_bytes, truncated = records.valid_bytes, records.truncated_bytes
            if truncated > 0:
                os.ftruncate(wal_fd, valid_bytes)
                os.fsync(wal_fd)
            os.lseek(wal_fd, valid_bytes, os.SEEK_SET)
            col._wal_bytes = valid_bytes
            col._recovery = {
                "vectors": db.recovery(),
                "docs_replayed": replayed,
                "docs_truncated_bytes": truncated,
                "rejected_legacy_metadata_adds": rejected_legacy_adds,
                "reconciled_orphans": len(orphan_labels),
                "reconciled_uncommitted_vectors": uncommitted_vectors,
            }
            col._upgrade_server_sidecars(cfg)
            if adopt_embedding:
                with open(meta_path, encoding="utf-8") as f:
                    current = json.load(f)
                _write_json_atomically(meta_path, {**current, "embedding": given_embedding})
                cfg["embedding"] = given_embedding
            col._embedding = cfg.get("embedding")
            col._lock_stream = lock_stream
            return col
        except BaseException:
            if col is not None and col._wal_fd is not None:
                os.close(col._wal_fd)
                col._wal_fd = None
            snapshots.release_exclusive_lock(lock_stream)
            raise

    def _forget_document(self, label: int) -> None:
        doc = self._ids.pop(label, None)
        if doc is not None and self._labels.get(doc) == label:
            del self._labels[doc]
        self.metadata.remove(label)
        for index in (self.text, self.sparse, self.multivector, self.binary):
            if index is not None:
                index.remove(label)

    def _upgrade_server_sidecars(self, cfg: dict) -> None:
        """Import the 1.2.1 REST journals under the Collection writer lock."""
        root = self._durable_dir
        server_meta = os.path.join(root, "server_meta.json")
        if self.sparse is not None or self.multivector is not None or not os.path.exists(server_meta):
            return
        with open(server_meta, encoding="utf-8") as f:
            legacy = json.load(f)
        mv_dim = int(legacy.get("multivector_dim", 0))
        if not legacy.get("sparse") and not mv_dim:
            return
        sparse_path = os.path.join(root, "sparse.epzero")
        mv_path = os.path.join(root, "multivector.epzero")
        if legacy.get("sparse"):
            self.sparse = SparseIndex.load(sparse_path) if os.path.exists(sparse_path) else SparseIndex()
        if mv_dim:
            self.multivector = MultiVectorIndex.load(mv_path) if os.path.exists(mv_path) else MultiVectorIndex(
                mv_dim, metric="cosine", quantize_sq8=bool(legacy.get("multivector_sq8")))
        records = _WalReader(os.path.join(root, "sidecars.wal"))
        for rec in records:
            op, label = rec["op"], int(rec["label"])
            if op == "sparse_add" and self.sparse is not None:
                self.sparse.add(label, *_parse_sparse_item(rec))
            elif op == "sparse_remove" and self.sparse is not None:
                self.sparse.remove(label)
            elif op == "mv_add" and self.multivector is not None:
                self.multivector.add(label, _parse_multivector_item(rec["tokens"], self.multivector.dim))
            elif op == "mv_remove" and self.multivector is not None:
                self.multivector.remove(label)
            else:
                raise ValueError(f"unexpected legacy sidecar operation {op!r}")

        # Legacy add/remove is idempotent by label. Until the manifest is published,
        # an interrupted upgrade can replay the original journal over either snapshot.
        stale = 0
        for index, path in ((self.sparse, sparse_path), (self.multivector, mv_path)):
            if index is not None:
                for label in index.live_labels():
                    if label not in self._ids:
                        index.remove(label)
                        stale += 1
                _save_native_snapshot(index, path)
        _sync_directory(root)
        _write_json_atomically(os.path.join(root, "durable.json"), {
            **cfg, "imported_server_sidecars": True, "sparse": self.sparse is not None, "multivector_dim": mv_dim,
            "multivector_metric": "cosine", "multivector_sq8": bool(legacy.get("multivector_sq8")),
        })
        self._recovery["legacy_server_sidecars"] = {
            "records": records.count, "ignored_tail_bytes": records.truncated_bytes, "stale_entries_removed": stale,
        }

    def _append_wal(self, payload: dict) -> None:
        if self._wal_fd is None:
            return
        payload["seq"] = self._wal_seq + 1
        framed = _frame_wal_record(payload)
        view = memoryview(framed)
        try:
            while view:
                written = os.write(self._wal_fd, view)
                if written == 0:
                    raise OSError("document journal write made no progress")
                view = view[written:]
            if self._wal_sync == "always":
                os.fsync(self._wal_fd)
        except BaseException:
            try:
                os.ftruncate(self._wal_fd, self._wal_bytes)
                os.lseek(self._wal_fd, self._wal_bytes, os.SEEK_SET)
                os.fsync(self._wal_fd)
            except OSError as rollback_error:
                self._needs_reopen = True
                raise OSError("document journal outcome is uncertain; close and reopen the collection") from rollback_error
            raise
        self._wal_seq += 1
        self._wal_bytes += len(framed)

    def _maybe_checkpoint(self) -> None:
        if self._durable_dir is not None and self._checkpoint_bytes > 0 and self._wal_bytes >= self._checkpoint_bytes:
            try:
                self.checkpoint()
            except Exception as exc:
                self._needs_reopen = True
                raise OSError("document change committed, automatic checkpoint failed; close and reopen the collection") from exc

    @_serialized
    def flush(self) -> None:
        """Flushes pending WAL writes to disk (for durable collections opened with Collection.open)."""
        if self._durable_dir is None:
            return
        self.index.flush()
        os.fsync(self._wal_fd)

    def maintain(self, *, queries=None, threads: int = 0, **kwargs) -> dict:
        """Zero-knob closed-loop maintenance: inspects health() and runs only needed recovery passes."""
        return auto.auto_maintain(self, queries=queries, threads=threads, **kwargs)

    @_serialized
    def checkpoint(self) -> None:
        """Checkpoint vectors and document indexes before advancing the journal sequence."""
        if self._durable_dir is None:
            raise RuntimeError("checkpoint() applies only to durable collections opened with Collection.open()")
        try:
            self._checkpoint()
        except BaseException:
            self._needs_reopen = True
            raise

    def _checkpoint(self) -> None:
        root = self._durable_dir
        self.index.checkpoint()
        for name, index in (("text", self.text), ("sparse", self.sparse), ("multivector", self.multivector),
                            ("binary", self.binary), ("metadata", self.metadata)):
            if index is not None:
                _save_native_snapshot(index, os.path.join(root, f"{name}.epzero"))
        _write_json_atomically(os.path.join(root, "docs.snapshot.json"),
                               collection_ids.encode(self._ids, self._next_label))
        ledger = _write_batches(root, self._batches)
        _write_json_atomically(os.path.join(root, "durable.json"), {
            "version": 1, "has_checkpoint": True,
            "dim": int(self.index.dim),
            "metric": str(self.index.params["metric"]),
            "text": self.text is not None,
            "sparse": self.sparse is not None,
            "multivector_dim": 0 if self.multivector is None else int(self.multivector.dim),
            "multivector_metric": None if self.multivector is None else self.multivector.metric,
            "multivector_sq8": False if self.multivector is None else bool(self.multivector.quantize_sq8),
            "binary": self.binary is not None,
            "checkpoint_seq": self._wal_seq,
            "embedding": self._embedding, "batch_ledger": ledger,
        })
        if self._wal_fd is not None:
            os.ftruncate(self._wal_fd, 0)
            os.lseek(self._wal_fd, 0, os.SEEK_SET)
            os.fsync(self._wal_fd)
        self._wal_bytes = 0

    @classmethod
    def build(cls, doc_ids: Sequence[str], vectors: np.ndarray, texts: Sequence[str] | None = None,
              metric: str = "cosine", metadatas: Sequence[dict] | None = None, *,
              sparse_vectors: Sequence | None = None, multivectors: Sequence | None = None,
              multivector_sq8: bool = False, binary: bool = False, embedding: dict | None = None,
              multivector_metric: str | None = None, **settings) -> Collection:
        """Indexes `vectors` with epzero.build (settings such as recall=, queries= or M= pass through),
        plus optional BM25 `texts`, `metadatas`, `sparse_vectors` (SPLADE/BGE-M3), `multivectors`
        (ColBERT/ColPali MaxSim, scored with `multivector_metric`, default `metric`: cosine or ip), and 32x
        bit-packed `binary=True` Hamming HNSW. `embedding` records the model that produced the vectors (see
        Collection.embedding); it is saved with the collection."""
        doc_ids = [str(d) for d in doc_ids]
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("document ids must be unique")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if len(vectors) != len(doc_ids) or (texts is not None and len(texts) != len(doc_ids)):
            raise ValueError("one vector (and text) per document id")
        if metadatas is not None and len(metadatas) != len(doc_ids):
            raise ValueError("one metadata dict per document id")
        if sparse_vectors is not None and len(sparse_vectors) != len(doc_ids):
            raise ValueError("one sparse vector per document id")
        if multivectors is not None and len(multivectors) != len(doc_ids):
            raise ValueError("one multivector per document id")
        parsed_sparse = None if sparse_vectors is None else [_parse_sparse_item(s) for s in sparse_vectors]
        fingerprint = _canonical_embedding(embedding, int(vectors.shape[1]) if vectors.ndim == 2 else 0)
        parsed_mv = None
        if multivectors is not None:
            first_mv = _parse_multivector_item(multivectors[0]) if len(multivectors) > 0 else None
            mv_dim = int(first_mv.shape[1]) if first_mv is not None else int(vectors.shape[1])
            parsed_mv = [_parse_multivector_item(m, mv_dim) for m in multivectors]
        index = auto.build(vectors, metric=metric, **settings)
        text = None
        if texts is not None:
            text = TextIndex()
            text.add(np.arange(len(doc_ids), dtype=np.int64), list(texts))
        md = Metadata()
        if metadatas is not None:
            md.set_many(np.arange(len(doc_ids), dtype=np.int64), [dict(m or {}) for m in metadatas])
        sp = None
        if parsed_sparse is not None:
            sp = SparseIndex()
            for i, (s_idx, s_val) in enumerate(parsed_sparse):
                sp.add(i, s_idx, s_val)
        mv = None
        if parsed_mv is not None:
            mv = MultiVectorIndex(dim=int(parsed_mv[0].shape[1]) if parsed_mv else int(vectors.shape[1]),
                                  metric=multivector_metric or metric, quantize_sq8=multivector_sq8)
            for i, arr in enumerate(parsed_mv):
                mv.add(i, arr)
        bn = None
        if binary:
            bn = BinaryIndex(dim_bits=int(vectors.shape[1]))
            if len(doc_ids) > 0:
                bn.add_float(vectors, np.arange(len(doc_ids), dtype=np.int64))
        result = cls(index, text, list(doc_ids), metadata=md, sparse=sp, multivector=mv, binary=bn)
        result._embedding = fingerprint
        return result

    @_reading
    def __len__(self) -> int:
        return len(self._labels)

    @_reading
    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._labels

    @_reading
    def get_vector(self, doc_id: str) -> np.ndarray | None:
        """Returns the stored float32 vector for `doc_id` (normalized for cosine), or None if absent."""
        label = self._labels.get(str(doc_id))
        if label is None:
            return None
        if self._durable_dir is not None:
            return self.index.get_vector(label)
        try:
            return self.index.get_vector(label)
        except KeyError:
            return None

    @_reading
    def get_metadata(self, doc_id: str) -> dict:
        label = self._labels.get(str(doc_id))
        return {} if label is None else self.metadata.get(label)

    @_serialized
    def update_metadata(self, doc_id: str, updates: dict | None = None, unset: Sequence[str] = ()) -> bool:
        """Partially updates a document's metadata without re-embedding its vector."""
        doc_id = str(doc_id)
        if doc_id not in self._labels:
            return False
        return bool(self.update_metadata_many({doc_id: updates}, {doc_id: unset}))

    @_serialized
    def update_metadata_many(self, updates: dict[str, dict] | None = None,
                             unset: dict[str, Sequence[str]] | None = None) -> int:
        """Atomically patches metadata for many documents with a single WAL record/fsync."""
        upd_map = {str(k): dict(v or {}) for k, v in (updates or {}).items()}
        unset_map = {str(k): [str(f) for f in v] for k, v in (unset or {}).items()}
        all_docs = list(dict.fromkeys([*upd_map.keys(), *unset_map.keys()]))
        entries = []
        for doc_id in all_docs:
            label = self._labels.get(doc_id)
            if label is None:
                continue
            entries.append({"label": label, "updates": upd_map.get(doc_id, {}), "unset": unset_map.get(doc_id, [])})
        if not entries:
            return 0
        # Collection readers hold the same lock. Keep the typed rows until the complete
        # batch passes native validation and its single journal record is accepted.
        before = {}
        try:
            for entry in entries:
                label = entry["label"]
                before[label] = self.metadata.get(label)
                self.metadata.patch(label, entry["updates"], entry["unset"])
            self._append_wal({"op": "patch_meta_many", "entries": entries})
        except BaseException:
            for label, fields in before.items():
                self.metadata.set(label, fields)
            raise
        self._maybe_checkpoint()
        return len(entries)

    @_serialized
    def health(self, threads: int = 0) -> dict:
        """Diagnostics on live/deleted counts, growth, nav variance, code error, in-degree health, and advice."""
        return self.index.health(threads=threads)

    @_serialized
    def in_degree_stats(self) -> dict:
        """Zero-query layer-0 in-degree summary across live vectors."""
        return self.index.in_degree_stats()

    @_serialized
    def repair_tail(
        self,
        *,
        budget_frac: float = 0.10,
        scope: str = "recent_indeg",
        backlinks_per_target: int = 4,
        ef_repair: int = 100,
        min_safe_indeg: int = 4,
        budget_nodes: int = 0,
        threads: int = 0,
    ) -> dict:
        """Zero-memory degree-aware bounded layer-0 tail repair (checkpoints automatically if durable)."""
        return self.index.repair_tail(
            budget_frac=budget_frac,
            scope=scope,
            backlinks_per_target=backlinks_per_target,
            ef_repair=ef_repair,
            min_safe_indeg=min_safe_indeg,
            budget_nodes=budget_nodes,
            threads=threads,
        )

    @_serialized
    def refine_links(self, threads: int = 0, ef: int = 0, first: int = 0, around: bool = False) -> int:
        """Reconnects graph links to repair incremental arrival bias (checkpoints automatically if durable)."""
        return self.index.refine_links(threads=threads, ef=ef, first=first, around=around)

    @_serialized
    def set_extra_backlinks(self, count: int) -> None:
        """Links each future insertion from `count` nearby nodes it did not choose (arrival-bias mitigation)."""
        self.index.set_extra_backlinks(count)

    @_serialized
    def to_durable(self, folder: str, *, sync: str = "always", checkpoint_mb: float = 256.0,
                   **db_kwargs) -> Collection:
        """Migrates this Collection losslessly into a new crash-safe WAL-backed Collection at `folder`."""
        root = os.fspath(folder)
        if any(os.path.exists(os.path.join(root, name)) for name in ("durable.json", "collection.json", "docs.wal", "vectors")):
            raise FileExistsError(f"target folder already holds a collection: {root}")
        os.makedirs(root, exist_ok=True)
        params = self.index.params
        dim = int(self.index.dim)
        metric = str(params["metric"])
        vec_dir = os.path.join(root, "vectors")
        db_kwargs.setdefault("auto_grow", True)
        db_kwargs.setdefault("max_elements", max(64, len(self._ids) * 2))
        db_kwargs.setdefault("M", int(params.get("M", 16)))
        db_kwargs.setdefault("ef_construction", int(params.get("ef_construction", 200)))
        db = Database.open(vec_dir, dim=dim, metric=metric, sync=sync, checkpoint_mb=checkpoint_mb, **db_kwargs)
        live_labels = sorted(self._ids.keys())
        if live_labels:
            vecs = np.empty((len(live_labels), dim), dtype=np.float32)
            for i, lbl in enumerate(live_labels):
                v = self.index.get_vector(lbl)
                if v is None:
                    raise RuntimeError(f"missing vector for live label {lbl}")
                vecs[i] = v
            if db_kwargs.get("quantization", "none") != "none":
                db.train(vecs)
            db.upsert(vecs, labels=np.asarray(live_labels, dtype=np.int64))
        db.checkpoint()
        del db
        if self.text is not None:
            t_path = os.path.join(root, "text.epzero")
            self.text.save(t_path)
            _sync_file(t_path)
        if self.sparse is not None:
            s_path = os.path.join(root, "sparse.epzero")
            self.sparse.save(s_path)
            _sync_file(s_path)
        if self.multivector is not None:
            mv_path = os.path.join(root, "multivector.epzero")
            self.multivector.save(mv_path)
            _sync_file(mv_path)
        if self.binary is not None:
            b_path = os.path.join(root, "binary.epzero")
            self.binary.save(b_path)
            _sync_file(b_path)
        m_path = os.path.join(root, "metadata.epzero")
        self.metadata.save(m_path)
        _sync_file(m_path)
        _write_json_atomically(os.path.join(root, "docs.snapshot.json"),
                               collection_ids.encode(self._ids, self._next_label))
        ledger = _write_batches(root, self._batches)
        with open(os.path.join(root, "docs.wal"), "xb") as f:
            os.fsync(f.fileno())
        _write_json_atomically(os.path.join(root, "durable.json"), {
            "version": 1, "has_checkpoint": True, "dim": dim, "metric": metric, "text": self.text is not None,
            "sparse": self.sparse is not None,
            "multivector_dim": 0 if self.multivector is None else int(self.multivector.dim),
            "multivector_metric": None if self.multivector is None else self.multivector.metric,
            "multivector_sq8": False if self.multivector is None else bool(self.multivector.quantize_sq8),
            "binary": self.binary is not None,
            "checkpoint_seq": 0,
            "embedding": self._embedding, "batch_ledger": ledger,
        })
        return Collection.open(root, sync=sync, checkpoint_mb=checkpoint_mb)

    @_reading
    def count(self, where: dict | None = None) -> int:
        if not where:
            return len(self._labels)
        return sum(1 for lbl in self.metadata.select(where).tolist() if lbl in self._ids)

    @_reading
    def facets(self, field: str, where: dict | None = None, limit: int = 0) -> list[tuple]:
        return self.metadata.facets(field, where or {}, limit)

    @_reading
    def stats(self, field: str, where: dict | None = None) -> dict:
        return self.metadata.stats(field, where or {})

    @_serialized
    def train(self, vectors: np.ndarray, threads: int = 0) -> None:
        """Trains quantizer ranges (for quantized collections opened with Collection.open(..., quantization='sq8'))."""
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index.train(vectors, threads=threads)

    @_serialized
    def retrain_nav(self, nav_dim: int | None = None, threads: int = 0) -> None:
        """Refits SQ8 principal-direction basis and code ranges in place."""
        if self._durable_dir is not None:
            self.index.retrain_nav(nav_dim=nav_dim, threads=threads)
        else:
            self.index.retrain_nav(nav_dim=nav_dim, threads=threads)

    @_serialized
    def requantize(self, *, refine: bool = False, threads: int = 0) -> dict:
        """Refits SQ8 8-bit code ranges on live vectors (and checkpoints if durable)."""
        return self.index.requantize(refine=refine, threads=threads)

    @_serialized
    def add(self, doc_ids: Sequence[str], vectors: np.ndarray, texts: Sequence[str] | None = None,
            metadatas: Sequence[dict] | None = None, *, sparse_vectors: Sequence | None = None,
            multivectors: Sequence | None = None, batch_id: str | None = None,
            retire_ids: Iterable[str] = ()) -> bool:
        """Adds documents; an id already present is replaced. The index grows as needed.

        Input is validated before mutation, and old documents remain live until their replacements
        have been indexed. A failed native insertion is cleaned up, but may leave graph tombstones.

        `retire_ids` removes obsolete documents in the same publication as a nonempty
        replacement batch. Missing IDs are ignored. Use remove() for deletion alone.

        `batch_id` makes a retry safe: a batch id seen before with the same contents is not applied
        again (returns False), and with different contents raises ValueError. Durable collections keep
        the most recent 65,536 ids across reopens. Returns True when the batch was applied.
        """
        doc_ids = [str(d) for d in doc_ids]
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.index.dim:
            raise ValueError(f"expected an array of shape (n, {self.index.dim})")
        if len(vectors) != len(doc_ids) or len(set(doc_ids)) != len(doc_ids):
            raise ValueError("one vector per unique document id")
        if isinstance(retire_ids, (str, bytes)):
            raise TypeError("retire_ids must be a collection of document ids")
        retire_ids = list(dict.fromkeys(str(d) for d in retire_ids))
        if retire_ids and (not doc_ids or not set(retire_ids).isdisjoint(doc_ids)):
            raise ValueError("retire_ids requires a nonempty batch with disjoint document ids")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors must be finite")
        if (texts is None) != (self.text is None):
            raise ValueError("give texts exactly when the collection was built with them")
        if texts is not None:
            texts = list(texts)
            if len(texts) != len(doc_ids):
                raise ValueError("one text per document id")
            for text in texts:
                if not isinstance(text, str):
                    raise TypeError("texts must contain strings")
                text.encode("utf-8")  # pybind11's conversion must not fail after vectors are inserted
        parsed_metas = None
        if metadatas is not None:
            parsed_metas = [dict(m or {}) for m in metadatas]
            if len(parsed_metas) != len(doc_ids):
                raise ValueError("one metadata dict per document id")
        parsed_sparse = None
        wal_sparse = None
        if sparse_vectors is not None:
            if self.sparse is None:
                raise ValueError("collection was not created with sparse=True")
            if len(sparse_vectors) != len(doc_ids):
                raise ValueError("one sparse vector per document id")
            parsed_sparse = [None if s is None else _parse_sparse_item(s) for s in sparse_vectors]
            if self.is_durable:
                wal_sparse = [None if p is None else {"indices": p[0].tolist(), "values": p[1].tolist()} for p in parsed_sparse]
        parsed_mv = None
        wal_mv = None
        if multivectors is not None:
            if self.multivector is None:
                raise ValueError("collection was not created with multivector_dim > 0")
            if len(multivectors) != len(doc_ids):
                raise ValueError("one multivector per document id")
            parsed_mv = [None if m is None else _parse_multivector_item(m, self.multivector.dim) for m in multivectors]
            if self.is_durable:
                wal_mv = [None if m is None else m.tolist() for m in parsed_mv]
        digest = None
        if batch_id is not None:
            if not isinstance(batch_id, str) or not 0 < len(batch_id) <= 256:
                raise ValueError("batch_id must be a non-empty string of at most 256 characters")
            digest = _batch_digest(doc_ids, vectors, texts, parsed_metas, parsed_sparse, parsed_mv, retire_ids)
            known = self._batches.get(batch_id)
            if known is not None:
                if known != digest:
                    raise ValueError(f"batch_id {batch_id!r} was already used for a batch with different contents")
                return False
        if not doc_ids:
            if batch_id is not None:
                self._append_wal({"version": 2, "op": "add", "ids": [], "labels": [],
                                  "batch_id": batch_id, "digest": digest})
                self._remember_batch(batch_id, digest)
                self._maybe_checkpoint()
            return True
        first = self._next_label
        if len(doc_ids) > collection_ids.LABEL_LIMIT - first:
            raise OverflowError("collection label space exhausted")
        labels = np.arange(len(doc_ids), dtype=np.int64) + first
        replaced_labels = [self._labels[d] for d in doc_ids if d in self._labels]
        # Replay already retires every label in this add frame. Include obsolete
        # chunks here so no separate remove can be lost after publication.
        replaced_labels.extend(self._labels[d] for d in retire_ids if d in self._labels)
        # Reserve labels even if native insertion fails partway through: tombstoned labels must
        # never be reused. Keeping the old labels live also protects failed replacements.
        self._next_label += len(doc_ids)
        try:
            if parsed_metas is not None:
                self.metadata.set_many(labels, parsed_metas)
            if self.text is not None:
                self.text.add(labels, texts)
            if parsed_sparse is not None:
                for lbl, sp_item in zip(labels.tolist(), parsed_sparse):
                    if sp_item is not None:
                        self.sparse.add(int(lbl), sp_item[0], sp_item[1])
            if parsed_mv is not None:
                for lbl, mv_item in zip(labels.tolist(), parsed_mv):
                    if mv_item is not None:
                        self.multivector.add(int(lbl), mv_item)
            if self.binary is not None:
                self.binary.add_float(vectors, labels)
            if self.is_durable:
                self.index.upsert(vectors, labels=labels)
                self._append_wal({
                    "version": 2, "op": "add", "labels": labels.tolist(), "ids": doc_ids,
                    "replaced": replaced_labels, "texts": texts, "metadatas": parsed_metas,
                    "sparse_vectors": wal_sparse, "multivectors": wal_mv,
                    **({"batch_id": batch_id, "digest": digest} if batch_id is not None else {}),
                })
            else:
                self.index.add(vectors, labels=labels)
        except BaseException:
            if not self._needs_reopen:
                self._retire_labels(labels)
            raise
        self._retire_labels(replaced_labels, committed=self.is_durable)
        self._ids.update({int(label): doc for label, doc in zip(labels, doc_ids)})
        self._labels.update({d: int(l) for d, l in zip(doc_ids, labels)})
        self._remember_batch(batch_id, digest)
        self._maybe_checkpoint()
        return True

    def _retire_labels(self, labels, *, committed: bool = False) -> None:
        try:
            for label in labels:
                label = int(label)
                self.index.remove(label)
                self._forget_document(label)
        except Exception as exc:
            if self.is_durable:
                self._needs_reopen = True
                status = "document change committed" if committed else "document change rejected"
                raise OSError(f"{status}, vector cleanup incomplete; close and reopen the collection") from exc
            raise

    @_serialized
    def remove(self, doc_ids: Iterable[str]) -> int:
        """Removes documents; returns how many were present."""
        docs = dict.fromkeys(str(doc_id) for doc_id in doc_ids)
        removed_labels = [self._labels[doc] for doc in docs if doc in self._labels]
        if not removed_labels:
            return 0
        if self._durable_dir is not None:
            self._append_wal({"op": "remove", "labels": removed_labels})
        self._retire_labels(removed_labels, committed=self.is_durable)
        self._maybe_checkpoint()
        return len(removed_labels)

    @_serialized
    def compact(self, *, threads: int = 1, shrink_capacity: bool = False) -> dict:
        """Rebuild the native graph without tombstones; publish with save() (or auto-checkpointed if durable)."""
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        if type(shrink_capacity) is not bool:
            raise ValueError("shrink_capacity must be a boolean")
        before_bytes = int(self.index.memory_bytes)
        before_deleted = int(self.index.deleted_count)
        before_text = None if self.text is None else self.text.storage_stats
        if self._durable_dir is not None:
            self.index.compact(threads=threads, shrink_capacity=shrink_capacity)
            if self.text is not None:
                self.text = self.text.compact()
            if self.sparse is not None:
                self.sparse = self.sparse.compact()
            if self.multivector is not None:
                self.multivector = self.multivector.compact()
            if self.binary is not None:
                self.binary = self.binary.compact()
            self.checkpoint()
            after_bytes = int(self.index.memory_bytes)
            return {"removed_tombstones": before_deleted, "native_bytes_before": before_bytes,
                    "native_bytes_after": after_bytes, "peak_native_bytes_lower_bound": before_bytes + after_bytes,
                    "native_capacity": self.index.capacity, "historical_label_slots": self._next_label,
                    "live_label_entries": len(self._ids), "shrink_capacity": shrink_capacity,
                    "text_before": before_text,
                    "text_after": None if self.text is None else self.text.storage_stats}
        replacement = self.index.compact(threads=threads, shrink_capacity=shrink_capacity)
        replacement_text = None if self.text is None else self.text.compact()
        replacement_sparse = None if self.sparse is None else self.sparse.compact()
        replacement_mv = None if self.multivector is None else self.multivector.compact()
        replacement_bin = None if self.binary is None else self.binary.compact()
        if len(replacement) != len(self._labels) or replacement.deleted_count != 0:
            raise ValueError("compacted index has inconsistent document counts")
        if replacement_text is not None and len(replacement_text) != len(self._labels):
            raise ValueError("compacted text has inconsistent document counts")
        after_bytes = int(replacement.memory_bytes)
        # Release excess Python hash-table capacity left by a previous larger live population.
        ids, labels = dict(self._ids), dict(self._labels)
        self.index = replacement
        self.text = replacement_text
        self.sparse = replacement_sparse
        self.multivector = replacement_mv
        self.binary = replacement_bin
        self._ids, self._labels = ids, labels
        return {"removed_tombstones": before_deleted, "native_bytes_before": before_bytes,
                "native_bytes_after": after_bytes, "peak_native_bytes_lower_bound": before_bytes + after_bytes,
                "native_capacity": self.index.capacity, "historical_label_slots": self._next_label,
                "live_label_entries": len(self._ids), "shrink_capacity": shrink_capacity,
                "text_before": before_text,
                "text_after": None if self.text is None else self.text.storage_stats}

    @_reading
    def retrieve(self, query_ids: Sequence[str], vectors: np.ndarray | None = None, texts: Sequence[str] | None = None,
                 k: int = 100, mode: str = "dense", candidates: int | None = None, rrf_k: float = 60.0,
                 weights: tuple[float, float] | Sequence[float] = (1.0, 1.0), ef: int | None = None, threads: int = 0,
                 where: dict | None = None, offset: int = 0, *, sparse_queries: Sequence | None = None,
                 multivector_queries: Sequence | None = None, sparse_weight: float = 1.0,
                 binary_weight: float = 1.0, max_edits: int = 0) -> Run:
        """A run: for each query, the k best documents (skipping `offset` for pagination).

        Query IDs must be unique after conversion to strings. With a binary index,
        hybrid search uses both dense and Hamming rankings for supplied vectors.
        Set ``binary_weight=0`` to skip the Hamming search.

        Supported modes:
        - ``"dense"``: HNSW dense vectors (``vectors``).
        - ``"keyword"``: BM25 full-text (``texts``, supports phrases, ``term*``, ``term~``, ``max_edits``).
        - ``"sparse"``: Block-Max WAND sparse retrieval (``sparse_queries``).
        - ``"multivector"``: ColBERT/ColPali MaxSim (``multivector_queries``).
        - ``"binary"``: 32x bit-packed Hamming HNSW over sign-binarized ``vectors``.
        - ``"hybrid"``: RRF fusion across whichever signals are passed (dense, keyword, sparse, binary),
          with optional stage-2 ColBERT MaxSim reranking when ``multivector_queries`` is also supplied.
        """
        query_ids = [str(q) for q in query_ids]
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("query_ids must be unique")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be an integer >= 1")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be an integer >= 0")
        if not isinstance(rrf_k, (int, float)) or isinstance(rrf_k, bool) or not math.isfinite(rrf_k) or rrf_k < 0:
            raise ValueError("rrf_k must be finite and >= 0")
        w_list = list(weights)
        vec_w = float(w_list[0]) if len(w_list) >= 1 else 1.0
        txt_w = float(w_list[1]) if len(w_list) >= 2 else 1.0
        for w_name, w_val in (("weights[0]", vec_w), ("weights[1]", txt_w),
                              ("sparse_weight", sparse_weight), ("binary_weight", binary_weight)):
            if not isinstance(w_val, (int, float)) or isinstance(w_val, bool) or not math.isfinite(w_val) or w_val < 0:
                raise ValueError(f"{w_name} must be finite and >= 0")
        valid_modes = ("dense", "keyword", "sparse", "multivector", "binary", "hybrid")
        if mode not in valid_modes:
            raise ValueError("mode must be one of " + ", ".join(repr(m) for m in valid_modes))
        if mode == "dense" and (vectors is None or len(vectors) != len(query_ids)):
            raise ValueError("mode 'dense' needs one query vector per query id")
        if mode == "keyword" and (texts is None or len(texts) != len(query_ids) or self.text is None):
            raise ValueError("mode 'keyword' needs query texts and a collection built with texts")
        if mode == "sparse" and (sparse_queries is None or len(sparse_queries) != len(query_ids) or self.sparse is None):
            raise ValueError("mode 'sparse' needs sparse_queries and a collection with sparse=True")
        if mode == "multivector" and (multivector_queries is None or len(multivector_queries) != len(query_ids) or self.multivector is None):
            raise ValueError("mode 'multivector' needs multivector_queries and a collection with multivector_dim > 0")
        if multivector_queries is not None and (len(multivector_queries) != len(query_ids) or self.multivector is None):
            raise ValueError("multivector_queries needs one query per query id and a collection with multivector_dim > 0")
        if mode == "binary" and (vectors is None or len(vectors) != len(query_ids) or self.binary is None):
            raise ValueError("mode 'binary' needs query vectors and a collection with binary=True")
        # A zero binary weight opts out of both the Hamming search and its fusion cost.
        hybrid_binary = mode == "hybrid" and vectors is not None and self.binary is not None and binary_weight != 0
        if mode == "hybrid":
            if vectors is not None and len(vectors) != len(query_ids):
                raise ValueError("vectors length must match query_ids")
            if texts is not None and (len(texts) != len(query_ids) or self.text is None):
                raise ValueError("mode 'hybrid' with texts needs a collection built with texts and one text per query")
            if sparse_queries is not None and (len(sparse_queries) != len(query_ids) or self.sparse is None):
                raise ValueError("mode 'hybrid' with sparse_queries needs a collection with sparse=True")
            if vectors is None and texts is None and sparse_queries is None:
                raise ValueError("mode 'hybrid' needs query texts, vectors, or sparse_queries")
            if texts is None and sparse_queries is None and multivector_queries is None and not hybrid_binary:
                raise ValueError("mode 'hybrid' needs query texts, sparse_queries, multivector_queries or a binary index")
        allowed = None
        if where is not None:
            allowed = self.metadata.select(where)
            if len(allowed) == 0:
                return {qid: [] for qid in query_ids}
        need = k + offset
        use_rerank_mv = multivector_queries is not None and mode != "multivector"
        depth = need if (mode in ("dense", "binary", "multivector") and not use_rerank_mv) else max(need, candidates or 2 * need)

        dense = None
        if mode == "dense" or (mode == "hybrid" and vectors is not None):
            q_arr = np.ascontiguousarray(vectors, dtype=np.float32)
            if self._durable_dir is not None:
                dense = self.index.search(q_arr, k=depth, ef=max(64, depth) if ef is None else max(ef, depth),
                                          threads=max(1, threads) if threads > 0 else 0, filter=allowed)
            else:
                flt = None if allowed is None else self.index.filter(allowed)
                dense = self.index.search(q_arr, k=depth, threads=threads,
                                          ef=None if ef is None else max(ef, depth), filter=flt)

        bin_res = None
        if mode == "binary" or hybrid_binary:
            q_arr = np.ascontiguousarray(vectors, dtype=np.float32)
            bin_res = self.binary.search_float(q_arr, k=depth, ef=max(64, depth) if ef is None else max(ef, depth),
                                               filter=allowed, threads=threads)

        run: Run = {}
        for i, qid in enumerate(query_ids):
            if mode in ("dense", "binary") and not use_rerank_mv:
                # Convert a row at once instead of boxing each NumPy scalar twice.
                # Count only live labels toward the offset, including on padded rows.
                labels, distances = dense if mode == "dense" else bin_res
                page = []
                skip = offset
                for label, distance in zip(labels[i].tolist(), distances[i].tolist()):
                    doc = self._ids.get(label)
                    if doc is None:
                        continue
                    if skip:
                        skip -= 1
                    else:
                        page.append((doc, -float(distance)))
                        if len(page) == k:
                            break
                run[qid] = page
                continue
            if mode == "keyword" and not use_rerank_mv:
                kl, ks = self.text.search(texts[i], k=depth, filter=allowed, max_edits=max_edits)
                pairs = list(zip(kl.tolist(), ks.tolist()))
            elif mode == "sparse" and not use_rerank_mv:
                s_idx, s_val = _parse_sparse_item(sparse_queries[i])
                sl, ss = self.sparse.search(s_idx, s_val, k=depth, filter=allowed)
                pairs = list(zip(sl.tolist(), ss.tolist()))
            elif mode == "multivector":
                qt = _parse_multivector_item(multivector_queries[i], self.multivector.dim)
                ml, ms = self.multivector.search(qt, k=need, candidate_docs=candidates or 0, filter=allowed)
                pairs = list(zip(ml.tolist(), ms.tolist()))
            else:
                rankings: list[list[int]] = []
                r_weights: list[float] = []
                if dense is not None:
                    rankings.append([label for label in dense[0][i].tolist() if label >= 0])
                    r_weights.append(vec_w)
                if bin_res is not None:
                    rankings.append([label for label in bin_res[0][i].tolist() if label >= 0])
                    r_weights.append(float(binary_weight))
                if mode in ("keyword", "hybrid") and texts is not None and self.text is not None:
                    kl, _ = self.text.search(texts[i], k=depth, filter=allowed, max_edits=max_edits)
                    rankings.append(kl.tolist())
                    r_weights.append(txt_w)
                if mode in ("sparse", "hybrid") and sparse_queries is not None and self.sparse is not None:
                    s_idx, s_val = _parse_sparse_item(sparse_queries[i])
                    sl, _ = self.sparse.search(s_idx, s_val, k=depth, filter=allowed)
                    rankings.append(sl.tolist())
                    r_weights.append(float(sparse_weight))
                if len(rankings) == 1 and not use_rerank_mv:
                    fused, scores = fuse_rankings(rankings, k=need, rrf_k=rrf_k, weights=r_weights)
                    pairs = list(zip(fused.tolist(), scores.tolist()))
                elif use_rerank_mv:
                    fused, _ = fuse_rankings(rankings, k=depth, rrf_k=rrf_k, weights=r_weights)
                    qt = _parse_multivector_item(multivector_queries[i], self.multivector.dim)
                    ml, ms = self.multivector.search(qt, k=need, filter=fused)
                    pairs = list(zip(ml.tolist(), ms.tolist()))
                else:
                    fused, scores = fuse_rankings(rankings, k=need, rrf_k=rrf_k, weights=r_weights)
                    pairs = list(zip(fused.tolist(), scores.tolist()))
            # Labels without a live document are skipped before the page is cut, so they never shorten it.
            run[qid] = [(self._ids[l], s) for l, s in pairs if l in self._ids][offset:need]
        return run

    @_serialized
    def save(self, folder: str, *, if_unmodified: bool = False) -> None:
        """Publishes a complete snapshot through an atomically replaced collection.json manifest.

        Previous and interrupted generations are retained, so existing readers can finish loading.
        Folder locks coordinate cooperating readers/writers. With ``if_unmodified=True``, raises
        ``RuntimeError`` if another writer published a newer generation since this object was loaded
        or last saved to ``folder``, preventing silent concurrent overwrites.
        """
        if self._durable_dir is not None:
            if os.path.abspath(os.fspath(folder)) == os.path.abspath(self._durable_dir):
                self.checkpoint()
                return
            raise RuntimeError("durable collections persist via WAL and checkpoint(), not save(folder)")
        with snapshots.folder_lock(folder, write=True, create=True):
            if if_unmodified:
                try:
                    current = snapshots.manifest(folder)["generation"]
                except FileNotFoundError:
                    current = None
                same_folder = (self._loaded_folder is not None
                               and os.path.abspath(os.fspath(folder)) == os.path.abspath(self._loaded_folder))
                expected = self._loaded_generation if same_folder else None
                if current is not None and current != expected:
                    raise RuntimeError("collection on disk was modified by another writer since it was loaded; reload and retry")
            self._save_snapshot(folder)

    def _save_snapshot(self, folder):
        folder = os.fspath(folder)
        os.makedirs(folder, exist_ok=True)
        generation = "generation-" + uuid.uuid4().hex
        path = os.path.join(folder, generation)
        os.mkdir(path)
        self.index.save(os.path.join(path, "vectors.epzero"))
        _sync_file(os.path.join(path, "vectors.epzero"))
        if self.text is not None:
            self.text.save(os.path.join(path, "text.epzero"))
            _sync_file(os.path.join(path, "text.epzero"))
        if self.sparse is not None:
            self.sparse.save(os.path.join(path, "sparse.epzero"))
            _sync_file(os.path.join(path, "sparse.epzero"))
        if self.multivector is not None:
            self.multivector.save(os.path.join(path, "multivector.epzero"))
            _sync_file(os.path.join(path, "multivector.epzero"))
        if self.binary is not None:
            self.binary.save(os.path.join(path, "binary.epzero"))
            _sync_file(os.path.join(path, "binary.epzero"))
        if len(self.metadata) > 0:
            self.metadata.save(os.path.join(path, "metadata.epzero"))
            _sync_file(os.path.join(path, "metadata.epzero"))
        with open(os.path.join(path, "ids.json"), "w", encoding="utf-8") as f:
            json.dump(collection_ids.encode(self._ids, self._next_label), f)
            f.flush()
            os.fsync(f.fileno())
        ledger = _write_batches(path, self._batches) if self._batches else None
        _sync_directory(path)
        _sync_directory(folder)
        manifest = {
            "version": 2,
            "generation": generation,
            "text": self.text is not None,
            "sparse": self.sparse is not None,
            "multivector": self.multivector is not None,
            "binary": self.binary is not None,
        }
        manifest["metadata"] = len(self.metadata) > 0
        if ledger is not None:
            manifest["batch_ledger"] = ledger
        if self._embedding is not None:
            manifest["embedding"] = self._embedding
        temporary = os.path.join(folder, "." + generation + ".json")
        with open(temporary, "x", encoding="utf-8") as f:
            json.dump(manifest, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, os.path.join(folder, "collection.json"))
        _sync_directory(folder)
        self._loaded_generation = generation
        self._loaded_folder = folder

    @classmethod
    def load(cls, folder: str) -> Collection:
        """Loads one committed generation, or a legacy folder without a manifest.

        An invalid manifest is an error; it never causes a fallback to an older snapshot.
        """
        root = os.fspath(folder)
        if os.path.exists(os.path.join(root, "durable.json")) and not os.path.exists(os.path.join(root, "collection.json")):
            raise ValueError("folder is a durable WAL-backed collection; use Collection.open(folder)")
        with snapshots.folder_lock(folder):
            return cls._load_snapshot(folder)

    @staticmethod
    def snapshot_inventory(folder):
        """Inspect generation disk usage without deleting snapshots."""
        return snapshots.inventory(folder)

    @staticmethod
    def prune_snapshots(folder, *, keep=2, dry_run=True):
        """Preview or remove unused generations; see epzero.snapshots.prune for retention semantics."""
        return snapshots.prune(folder, keep=keep, dry_run=dry_run)

    @classmethod
    def _load_snapshot(cls, folder):
        root = os.fspath(folder)
        folder = root
        try:
            manifest = snapshots.manifest(folder)
        except FileNotFoundError:
            manifest = None
        else:
            snapshots.check_components(root, manifest)
            folder = os.path.join(folder, manifest["generation"])
        with open(os.path.join(folder, "ids.json"), encoding="utf-8") as f:
            ids, next_label = collection_ids.decode(json.load(f, object_pairs_hook=collection_ids.unique_object),
                                                    manifest["version"] if manifest is not None else 1)
        text_path = os.path.join(folder, "text.epzero")
        has_text = manifest["text"] if manifest is not None else os.path.exists(text_path)
        text = TextIndex.load(text_path) if has_text else None
        sparse_path = os.path.join(folder, "sparse.epzero")
        has_sparse = bool(manifest.get("sparse", False)) if manifest is not None else os.path.exists(sparse_path)
        sparse = SparseIndex.load(sparse_path) if (has_sparse and os.path.exists(sparse_path)) else None
        mv_path = os.path.join(folder, "multivector.epzero")
        has_mv = bool(manifest.get("multivector", False)) if manifest is not None else os.path.exists(mv_path)
        mv = MultiVectorIndex.load(mv_path) if (has_mv and os.path.exists(mv_path)) else None
        bin_path = os.path.join(folder, "binary.epzero")
        has_bin = bool(manifest.get("binary", False)) if manifest is not None else os.path.exists(bin_path)
        bn = BinaryIndex.load(bin_path) if (has_bin and os.path.exists(bin_path)) else None
        meta_path = os.path.join(folder, "metadata.epzero")
        md = Metadata.load(meta_path) if os.path.exists(meta_path) else Metadata()
        index = Index.load(os.path.join(folder, "vectors.epzero"))
        if len(index) != len(ids) or (text is not None and len(text) != len(ids)):
            raise ValueError("collection document counts do not match")
        if next_label < len(index) + index.deleted_count:
            raise ValueError("collection next_label is behind native insertion history")
        if any(label not in index or (text is not None and label not in text) for label in ids):
            raise ValueError("collection live labels do not match native components")
        result = cls(index, text, [], metadata=md, sparse=sparse, multivector=mv, binary=bn)
        result._ids, result._next_label = ids, next_label
        result._labels = {doc: label for label, doc in ids.items()}
        result._loaded_generation = manifest["generation"] if manifest is not None else None
        result._loaded_folder = root
        if manifest is not None and "batch_ledger" in manifest:
            result._batches = _read_batches(folder, manifest)
        if manifest is not None and manifest.get("embedding") is not None:
            result._embedding = _canonical_embedding(manifest["embedding"], int(index.dim))
        return result


# ---- TREC files ----

def write_run(run: Run, path: str, tag: str = "epzero") -> None:
    """A TREC run file, preserving binary64 scores through a text round trip."""
    if any(c.isspace() for c in tag):
        raise ValueError("the run tag must not contain whitespace")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for qid, ranked in run.items():
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.17g} {tag}\n")


def read_run(path: str) -> Run:
    """Reads a TREC run file, ordered by each query's ranks."""
    rows: dict[str, list[tuple[int, str, float]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, doc_id, rank, score = parts[:5]
            rows.setdefault(qid, []).append((int(rank), doc_id, float(score)))
    return {qid: [(d, s) for _, d, s in sorted(r)] for qid, r in rows.items()}


def read_qrels(path: str) -> Qrels:
    """Reads relevance judgements: TREC (`query 0 document relevance`) or BEIR's TSV with a header
    (`query-id corpus-id score`). Rejects fractional/nonfinite labels and duplicate judgments."""
    qrels: Qrels = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] in ("query-id", "query_id", "qid"):
                continue
            if len(parts) == 4:
                qid, _, doc_id, rel = parts
            elif len(parts) == 3:
                qid, doc_id, rel = parts
            else:
                raise ValueError(f"{path}: unexpected line {line.strip()!r}")
            value = float(rel)
            if not math.isfinite(value) or not value.is_integer():
                raise ValueError(f"{path}: relevance must be a finite integer, got {rel!r}")
            if doc_id in qrels.get(qid, {}):
                raise ValueError(f"{path}: duplicate judgment for {qid!r}, {doc_id!r}")
            qrels.setdefault(qid, {})[doc_id] = int(value)
    return qrels


# ---- Measures ----

def _measure(name: str, ranked: list[str], judged: dict[str, int]) -> float:
    relevant = {d for d, r in judged.items() if r > 0}
    base, _, cut = name.partition("@")
    depth = int(cut) if cut else len(ranked)
    top = ranked[:depth]
    if base == "nDCG":
        dcg = sum(judged.get(d, 0) / math.log2(i + 2) for i, d in enumerate(top) if judged.get(d, 0) > 0)
        ideal = sorted((r for r in judged.values() if r > 0), reverse=True)[:depth]
        idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
        return dcg / idcg if idcg > 0 else 0.0
    if base == "R":
        return sum(1 for d in top if d in relevant) / len(relevant) if relevant else 0.0
    if base == "P":
        return sum(1 for d in top if d in relevant) / depth if depth > 0 else 0.0
    if base == "MAP":
        hits, total = 0, 0.0
        for i, d in enumerate(top):
            if d in relevant:
                hits += 1
                total += hits / (i + 1)
        return total / len(relevant) if relevant else 0.0
    if base in ("MRR", "RR"):
        return next((1.0 / (i + 1) for i, d in enumerate(top) if d in relevant), 0.0)
    raise ValueError(f"unknown measure {name}: use nDCG@k, R@k, P@k, MAP or MRR@k")


def evaluate(run: Run, qrels: Qrels, measures: Sequence[str] = DEFAULT_MEASURES, per_query: bool = False,
             *, population: str = "positive", query_ids: Sequence[str] | None = None):
    """Mean measures, or {measure: {query: value}} with per_query.

    population='positive' preserves the historical positive-judgment cohort. 'judged' includes
    every qrels query, and 'explicit' uses query_ids (including unjudged queries). Missing runs and
    zero-IDCG queries score zero. These policies are explicit choices, not a claim of official
    benchmark compatibility.
    """
    if population not in ("positive", "judged", "explicit"):
        raise ValueError("population must be positive, judged or explicit")
    if (query_ids is not None) != (population == "explicit"):
        raise ValueError("query_ids must be supplied exactly for population='explicit'")
    if population == "explicit":
        queries = list(query_ids)
        if len(queries) != len(set(queries)):
            raise ValueError("query_ids must be unique")
    elif population == "judged":
        queries = list(qrels)
    else:
        queries = [q for q, judged in qrels.items() if any(r > 0 for r in judged.values())]
    values = {m: {} for m in measures}
    for qid in queries:
        # trec_eval's order, whatever the run's: by score, ties by document id, both descending.
        ranked = [d for d, _ in sorted(run.get(qid, []), key=lambda p: (p[1], p[0]), reverse=True)]
        for m in measures:
            values[m][qid] = _measure(m, ranked, qrels.get(qid, {}))
    if per_query:
        return values
    return {m: (sum(v.values()) / len(v) if v else 0.0) for m, v in values.items()}


# ---- Datasets ----

def load_beir(folder: str, split: str = "test"):
    """A BEIR dataset folder (corpus.jsonl, queries.jsonl, qrels/<split>.tsv): returns (corpus, queries,
    qrels), where corpus maps a document id to "title text" and queries maps a query id to its text,
    keeping only the queries that have judgements in `split`."""
    corpus = {}
    with open(os.path.join(folder, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[str(doc["_id"])] = (doc.get("title", "") + " " + doc.get("text", "")).strip()
    qrels = read_qrels(os.path.join(folder, "qrels", f"{split}.tsv"))
    queries = {}
    with open(os.path.join(folder, "queries.jsonl"), encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if str(q["_id"]) in qrels:
                queries[str(q["_id"])] = q["text"]
    return corpus, queries, qrels
