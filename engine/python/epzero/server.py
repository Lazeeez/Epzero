"""Lightweight, zero-dependency HTTP/REST vector database server for Epzero.

Run from the command line:

    epzero-serve --data ./epzero_data --host 127.0.0.1 --port 8080 --api-key secret

Or programmatically:

    from epzero.server import EpzeroServer
    with EpzeroServer(data_dir="./data", port=0) as srv:
        print(srv.url)

Each collection is backed by crash-safe WAL-backed ``epzero.Collection.open()``, with optional
native ``SparseIndex`` (SPLADE / Block-Max WAND) and ``MultiVectorIndex`` (ColBERT MaxSim)
sidecars for 3-way hybrid retrieval and late-interaction reranking.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import shutil
import ssl
import struct
import threading
import time
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import numpy as np

from . import (
    Collection,
    MultiVectorIndex,
    SparseIndex,
    __version__,
    fuse_rankings,
    gpu_available,
    gpu_device_count,
    gpu_device_info,
    machine,
    simd_level,
)

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_WAL_HEADER = struct.Struct("<II")  # (payload_len, crc32)
_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB
_DEFAULT_REQUEST_TIMEOUT = 30.0


def _atomic_save_sidecar(save_fn, path: str) -> None:
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        save_fn(tmp)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise


class _SidecarWal:
    """CRC32-framed crash-safe write-ahead log for SparseIndex and MultiVectorIndex sidecars."""

    def __init__(self, path: str, sync: bool = True):
        self.path = path
        self.sync = sync
        self._fp = open(path, "ab")

    def append(self, record: dict[str, Any]) -> None:
        payload = json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        self._fp.write(_WAL_HEADER.pack(len(payload), crc))
        self._fp.write(payload)
        self._fp.flush()
        if self.sync:
            os.fsync(self._fp.fileno())

    def truncate(self) -> None:
        self._fp.close()
        with open(self.path, "wb") as f:
            f.flush()
            if self.sync:
                os.fsync(f.fileno())
        self._fp = open(self.path, "ab")

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()

    @staticmethod
    def replay(path: str, sparse: SparseIndex | None, multivector: MultiVectorIndex | None) -> int:
        """Replays valid CRC32 records and truncates any torn tail record."""
        if not os.path.exists(path):
            return 0
        applied = 0
        valid_end = 0
        with open(path, "rb") as f:
            data = f.read()
        pos = 0
        total = len(data)
        while pos + _WAL_HEADER.size <= total:
            length, expected_crc = _WAL_HEADER.unpack_from(data, pos)
            end = pos + _WAL_HEADER.size + length
            if end > total:
                break
            payload = data[pos + _WAL_HEADER.size : end]
            if (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
                break
            rec = json.loads(payload.decode("utf-8"))
            op = rec.get("op")
            if op == "sparse_add" and sparse is not None:
                sparse.add(
                    int(rec["label"]),
                    np.asarray(rec["indices"], dtype=np.uint32),
                    np.asarray(rec["values"], dtype=np.float32),
                )
                applied += 1
            elif op == "sparse_remove" and sparse is not None:
                sparse.remove(int(rec["label"]))
                applied += 1
            elif op == "mv_add" and multivector is not None:
                multivector.add(int(rec["label"]), np.asarray(rec["tokens"], dtype=np.float32))
                applied += 1
            elif op == "mv_remove" and multivector is not None:
                multivector.remove(int(rec["label"]))
                applied += 1
            pos = end
            valid_end = pos
        if valid_end < total:
            with open(path, "r+b") as f:
                f.truncate(valid_end)
                f.flush()
                os.fsync(f.fileno())
        return applied


class _ServerMetrics:
    """Thread-safe Prometheus metrics counters for epzero-serve."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.errors_total = 0
        self.duration_seconds_sum = 0.0

    def record(self, status: int, elapsed: float) -> None:
        with self._lock:
            self.requests_total += 1
            if status >= 400:
                self.errors_total += 1
            self.duration_seconds_sum += elapsed

    def render(self, registry: CollectionRegistry) -> str:
        with self._lock:
            req = self.requests_total
            err = self.errors_total
            dur = self.duration_seconds_sum
        cols = registry.list_all()
        lines = [
            "# HELP epzero_http_requests_total Total HTTP requests served.",
            "# TYPE epzero_http_requests_total counter",
            f"epzero_http_requests_total {req}",
            "# HELP epzero_http_errors_total Total HTTP 4xx/5xx responses.",
            "# TYPE epzero_http_errors_total counter",
            f"epzero_http_errors_total {err}",
            "# HELP epzero_http_request_duration_seconds_sum Total HTTP request handling seconds.",
            "# TYPE epzero_http_request_duration_seconds_sum counter",
            f"epzero_http_request_duration_seconds_sum {dur:.6f}",
            "# HELP epzero_collections Number of loaded collections.",
            "# TYPE epzero_collections gauge",
            f"epzero_collections {len(cols)}",
            "# HELP epzero_collection_documents Live document count per collection.",
            "# TYPE epzero_collection_documents gauge",
        ]
        for c in cols:
            cname = str(c["name"]).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'epzero_collection_documents{{collection="{cname}"}} {int(c["count"])}')
        lines.append("# HELP epzero_collection_multivector_tokens Stored multi-vector token count per collection.")
        lines.append("# TYPE epzero_collection_multivector_tokens gauge")
        for c in cols:
            cname = str(c["name"]).replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'epzero_collection_multivector_tokens{{collection="{cname}"}} {int(c["multivector_tokens"])}')
        return "\n".join(lines) + "\n"


class _CollectionBundle:
    def __init__(self, name: str, folder: str, collection: Collection,
                 sparse: SparseIndex | None = None, multivector: MultiVectorIndex | None = None,
                 mv_dim: int = 0, mv_sq8: bool = False, sync_wal: bool = True):
        self.name = name
        self.folder = folder
        self.collection = collection
        self.sparse = sparse
        self.multivector = multivector
        self.mv_dim = mv_dim
        self.mv_sq8 = mv_sq8
        self.lock = threading.RLock()
        self.sidecar_wal: _SidecarWal | None = (
            _SidecarWal(os.path.join(folder, "sidecars.wal"), sync=sync_wal)
            if (sparse is not None or multivector is not None)
            else None
        )

    def save_sidecars(self) -> None:
        if self.sparse is not None:
            _atomic_save_sidecar(self.sparse.save, os.path.join(self.folder, "sparse.epzero"))
        if self.multivector is not None:
            _atomic_save_sidecar(self.multivector.save, os.path.join(self.folder, "multivector.epzero"))
        if self.sidecar_wal is not None:
            self.sidecar_wal.truncate()

    def close(self) -> None:
        with self.lock:
            self.save_sidecars()
            if self.sidecar_wal is not None:
                self.sidecar_wal.close()
            self.collection.close()


class CollectionRegistry:
    """Thread-safe multi-collection store rooted at ``data_dir``."""

    def __init__(self, data_dir: str):
        self.data_dir = os.path.abspath(data_dir)
        os.makedirs(self.data_dir, exist_ok=True)
        self._lock = threading.RLock()
        self._bundles: dict[str, _CollectionBundle] = {}
        self._discover_existing()

    def _discover_existing(self) -> None:
        for entry in sorted(os.listdir(self.data_dir)):
            if not _NAME_RE.match(entry):
                continue
            folder = os.path.join(self.data_dir, entry)
            meta_path = os.path.join(folder, "server_meta.json")
            if os.path.isdir(folder) and os.path.exists(meta_path):
                with open(meta_path, encoding="utf-8") as f:
                    cfg = json.load(f)
                col = Collection.open(folder)
                sparse_path = os.path.join(folder, "sparse.epzero")
                sparse = SparseIndex.load(sparse_path) if os.path.exists(sparse_path) else (
                    SparseIndex() if cfg.get("sparse") else None
                )
                mv_path = os.path.join(folder, "multivector.epzero")
                mv_dim = int(cfg.get("multivector_dim", 0))
                mv_sq8 = bool(cfg.get("multivector_sq8", False))
                mv = MultiVectorIndex.load(mv_path) if os.path.exists(mv_path) else (
                    MultiVectorIndex(mv_dim, quantize_sq8=mv_sq8) if mv_dim > 0 else None
                )
                wal_path = os.path.join(folder, "sidecars.wal")
                _SidecarWal.replay(wal_path, sparse, mv)
                sync_wal = str(cfg.get("sync", "always")) != "never"
                self._bundles[entry] = _CollectionBundle(entry, folder, col, sparse, mv, mv_dim, mv_sq8, sync_wal=sync_wal)

    def create(self, name: str, *, dim: int, metric: str = "cosine", text: bool = False,
               sparse: bool = False, multivector_dim: int = 0, multivector_sq8: bool = False,
               quantization: str = "none", sync: str = "always") -> dict[str, Any]:
        if not _NAME_RE.match(name):
            raise ValueError("collection name must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
        with self._lock:
            if name in self._bundles:
                raise FileExistsError(f"collection '{name}' already exists")
            folder = os.path.join(self.data_dir, name)
            col = Collection.open(folder, dim=int(dim), metric=metric, text=bool(text),
                                  quantization=quantization, sync=sync)
            sp = SparseIndex() if sparse else None
            mv = MultiVectorIndex(int(multivector_dim), metric="cosine", quantize_sq8=bool(multivector_sq8)) if multivector_dim > 0 else None
            with open(os.path.join(folder, "server_meta.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "name": name, "dim": int(dim), "metric": metric, "text": bool(text),
                    "sparse": bool(sparse), "multivector_dim": int(multivector_dim),
                    "multivector_sq8": bool(multivector_sq8), "sync": str(sync),
                }, f)
            bundle = _CollectionBundle(
                name, folder, col, sp, mv, int(multivector_dim), bool(multivector_sq8), sync_wal=(str(sync) != "never")
            )
            bundle.save_sidecars()
            self._bundles[name] = bundle
            return self._info(bundle)

    def list_all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._info(b) for b in self._bundles.values()]

    def get(self, name: str) -> _CollectionBundle:
        with self._lock:
            if name not in self._bundles:
                raise KeyError(f"collection '{name}' not found")
            return self._bundles[name]

    def delete(self, name: str) -> None:
        with self._lock:
            bundle = self._bundles.pop(name, None)
            if bundle is None:
                raise KeyError(f"collection '{name}' not found")
            bundle.close()
            shutil.rmtree(bundle.folder, ignore_errors=True)

    def close(self) -> None:
        with self._lock:
            for bundle in self._bundles.values():
                bundle.close()
            self._bundles.clear()

    @staticmethod
    def _info(bundle: _CollectionBundle) -> dict[str, Any]:
        return {
            "name": bundle.name,
            "count": len(bundle.collection),
            "dim": int(bundle.collection.index.dim),
            "has_text": bundle.collection.text is not None,
            "has_sparse": bundle.sparse is not None,
            "has_multivector": bundle.multivector is not None,
            "multivector_tokens": 0 if bundle.multivector is None else int(bundle.multivector.total_tokens),
        }


def _openapi_spec() -> dict[str, Any]:
    return {
        "openapi": "3.0.3",
        "info": {"title": "Epzero Vector Database API", "version": __version__},
        "paths": {
            "/healthz": {"get": {"summary": "Liveness and runtime info"}},
            "/metrics": {"get": {"summary": "Prometheus text exposition metrics"}},
            "/gpu": {"get": {"summary": "CUDA GPU availability and VRAM info"}},
            "/collections": {
                "get": {"summary": "List collections"},
                "post": {"summary": "Create a durable collection"},
            },
            "/collections/{name}": {
                "get": {"summary": "Collection metadata and counts"},
                "delete": {"summary": "Delete a collection"},
            },
            "/collections/{name}/upsert": {"post": {"summary": "Batch upsert dense/text/metadata/sparse/multivector"}},
            "/collections/{name}/delete": {"post": {"summary": "Remove documents by id"}},
            "/collections/{name}/search": {"post": {"summary": "Dense, keyword, sparse, 3-way hybrid, or ColBERT MaxSim search"}},
            "/collections/{name}/facets": {"post": {"summary": "Metadata value frequency counts"}},
            "/collections/{name}/stats": {"post": {"summary": "Metadata numeric summary stats"}},
            "/collections/{name}/checkpoint": {"post": {"summary": "Force durable WAL checkpoint"}},
            "/collections/{name}/compact": {"post": {"summary": "Online tombstone compaction"}},
        },
    }


def _make_handler(registry: CollectionRegistry, api_key: str | None, metrics: _ServerMetrics,
                  max_body_bytes: int, request_timeout: float):
    class _PayloadTooLargeError(ValueError):
        pass

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = request_timeout

        def setup(self) -> None:
            super().setup()
            if request_timeout > 0:
                self.connection.settimeout(request_timeout)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any, *, _t0: float | None = None) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            metrics.record(int(status), 0.0 if _t0 is None else (time.perf_counter() - _t0))

        def _send_text(self, status: int, text: str, content_type: str, *, _t0: float | None = None) -> None:
            raw = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            metrics.record(int(status), 0.0 if _t0 is None else (time.perf_counter() - _t0))

        def _check_auth(self, _t0: float | None = None) -> bool:
            if not api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            expected = f"Bearer {api_key}"
            if not hmac.compare_digest(hdr.encode("utf-8"), expected.encode("utf-8")):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"}, _t0=_t0)
                return False
            return True

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("invalid Content-Length header") from exc
            if length < 0:
                raise ValueError("negative Content-Length header")
            if max_body_bytes > 0 and length > max_body_bytes:
                raise _PayloadTooLargeError(f"request body exceeds limit of {max_body_bytes} bytes")
            if length == 0:
                return {}
            body = self.rfile.read(length)
            obj = json.loads(body.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj

        def do_GET(self) -> None:  # noqa: N802
            t0 = time.perf_counter()
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/healthz":
                self._send_json(HTTPStatus.OK, {
                    "status": "ok",
                    "version": __version__,
                    "simd": simd_level(),
                    "machine": machine(),
                    "gpu_available": gpu_available(),
                }, _t0=t0)
                return
            if path == "/openapi.json":
                self._send_json(HTTPStatus.OK, _openapi_spec(), _t0=t0)
                return
            if path == "/metrics":
                self._send_text(HTTPStatus.OK, metrics.render(registry), "text/plain; version=0.0.4; charset=utf-8", _t0=t0)
                return
            if not self._check_auth(t0):
                return
            try:
                if path == "/gpu":
                    cnt = gpu_device_count()
                    devices = [gpu_device_info(i) for i in range(cnt)] if gpu_available() else []
                    self._send_json(HTTPStatus.OK, {"available": gpu_available(), "count": cnt, "devices": devices}, _t0=t0)
                elif path == "/collections":
                    self._send_json(HTTPStatus.OK, {"collections": registry.list_all()}, _t0=t0)
                elif path.startswith("/collections/"):
                    name = path.split("/", 2)[2]
                    if "/" in name:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"}, _t0=t0)
                        return
                    bundle = registry.get(name)
                    self._send_json(HTTPStatus.OK, registry._info(bundle), _t0=t0)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"}, _t0=t0)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)}, _t0=t0)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, _t0=t0)

        def do_DELETE(self) -> None:  # noqa: N802
            t0 = time.perf_counter()
            if not self._check_auth(t0):
                return
            path = urlparse(self.path).path.rstrip("/")
            parts = path.split("/")
            if len(parts) == 3 and parts[1] == "collections":
                try:
                    registry.delete(parts[2])
                    self._send_json(HTTPStatus.OK, {"deleted": parts[2]}, _t0=t0)
                except KeyError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)}, _t0=t0)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"}, _t0=t0)

        def do_POST(self) -> None:  # noqa: N802
            t0 = time.perf_counter()
            if not self._check_auth(t0):
                return
            path = urlparse(self.path).path.rstrip("/")
            parts = path.split("/")
            try:
                body = self._read_json()
                if path == "/collections":
                    info = registry.create(
                        str(body["name"]),
                        dim=int(body["dim"]),
                        metric=str(body.get("metric", "cosine")),
                        text=bool(body.get("text", False)),
                        sparse=bool(body.get("sparse", False)),
                        multivector_dim=int(body.get("multivector_dim", 0)),
                        multivector_sq8=bool(body.get("multivector_sq8", False)),
                        quantization=str(body.get("quantization", "none")),
                        sync=str(body.get("sync", "always")),
                    )
                    self._send_json(HTTPStatus.CREATED, info)
                    return

                if len(parts) == 4 and parts[1] == "collections":
                    name, action = parts[2], parts[3]
                    bundle = registry.get(name)
                    with bundle.lock:
                        if action == "upsert":
                            ids = [str(x) for x in body["ids"]]
                            vecs = np.asarray(body["vectors"], dtype=np.float32)
                            texts = body.get("texts")
                            metas = body.get("metadatas")
                            bundle.collection.add(ids, vecs, texts=texts, metadatas=metas)
                            sparse_vecs = body.get("sparse_vectors")
                            if sparse_vecs is not None:
                                if bundle.sparse is None:
                                    raise ValueError("collection was not created with sparse=True")
                                for doc_id, sv in zip(ids, sparse_vecs):
                                    lbl = int(bundle.collection._labels[doc_id])
                                    idx = np.asarray(sv["indices"], dtype=np.uint32)
                                    val = np.asarray(sv["values"], dtype=np.float32)
                                    bundle.sparse.add(lbl, idx, val)
                                    if bundle.sidecar_wal is not None:
                                        bundle.sidecar_wal.append({
                                            "op": "sparse_add", "label": lbl,
                                            "indices": idx.tolist(), "values": val.tolist(),
                                        })
                            mv_vecs = body.get("multivectors")
                            if mv_vecs is not None:
                                if bundle.multivector is None:
                                    raise ValueError("collection was not created with multivector_dim > 0")
                                for doc_id, toks in zip(ids, mv_vecs):
                                    lbl = int(bundle.collection._labels[doc_id])
                                    arr = np.asarray(toks, dtype=np.float32)
                                    bundle.multivector.add(lbl, arr)
                                    if bundle.sidecar_wal is not None:
                                        bundle.sidecar_wal.append({
                                            "op": "mv_add", "label": lbl, "tokens": arr.tolist(),
                                        })
                            self._send_json(HTTPStatus.OK, {"upserted": len(ids), "count": len(bundle.collection)}, _t0=t0)
                            return

                        if action == "delete":
                            ids = [str(x) for x in body["ids"]]
                            old_labels = [int(bundle.collection._labels[d]) for d in ids if d in bundle.collection._labels]
                            removed = bundle.collection.remove(ids)
                            for lbl in old_labels:
                                if bundle.sparse is not None:
                                    bundle.sparse.remove(lbl)
                                    if bundle.sidecar_wal is not None:
                                        bundle.sidecar_wal.append({"op": "sparse_remove", "label": lbl})
                                if bundle.multivector is not None:
                                    bundle.multivector.remove(lbl)
                                    if bundle.sidecar_wal is not None:
                                        bundle.sidecar_wal.append({"op": "mv_remove", "label": lbl})
                            self._send_json(HTTPStatus.OK, {"removed": removed, "count": len(bundle.collection)}, _t0=t0)
                            return

                        if action == "search":
                            k = int(body.get("k", 10))
                            mode = str(body.get("mode", "dense"))
                            where = body.get("where")
                            ef = body.get("ef")
                            allowed = bundle.collection.metadata.select(where) if where is not None else None
                            if allowed is not None and len(allowed) == 0:
                                self._send_json(HTTPStatus.OK, {"hits": []})
                                return

                            rankings: list[list[int]] = []
                            weights: list[float] = []
                            depth = max(k, int(body.get("candidates", 2 * k)))

                            if mode in ("dense", "hybrid") and "vector" in body:
                                qv = np.asarray(body["vector"], dtype=np.float32).reshape(1, -1)
                                run = bundle.collection.retrieve(
                                    ["q"], vectors=qv, k=depth if mode == "hybrid" else k,
                                    mode="dense", ef=None if ef is None else int(ef), where=where,
                                )
                                if mode == "dense" and "query_tokens" not in body:
                                    hits = [{"id": d, "score": s} for d, s in run["q"][:k]]
                                    self._send_json(HTTPStatus.OK, {"hits": hits})
                                    return
                                rankings.append([bundle.collection._labels[d] for d, _ in run["q"] if d in bundle.collection._labels])
                                weights.append(float(body.get("vector_weight", 1.0)))

                            if mode in ("keyword", "hybrid") and "text" in body and bundle.collection.text is not None:
                                lbls, scores = bundle.collection.text.search(str(body["text"]), k=depth if mode == "hybrid" else k, filter=allowed)
                                if mode == "keyword" and "query_tokens" not in body:
                                    hits = [{"id": bundle.collection._ids[int(l)], "score": float(s)}
                                            for l, s in zip(lbls.tolist(), scores.tolist()) if int(l) in bundle.collection._ids]
                                    self._send_json(HTTPStatus.OK, {"hits": hits[:k]})
                                    return
                                rankings.append(lbls.tolist())
                                weights.append(float(body.get("text_weight", 1.0)))

                            if mode in ("sparse", "hybrid") and "sparse_query" in body:
                                if bundle.sparse is None:
                                    raise ValueError("collection has no sparse index")
                                sq = body["sparse_query"]
                                lbls, scores = bundle.sparse.search(
                                    np.asarray(sq["indices"], dtype=np.uint32),
                                    np.asarray(sq["values"], dtype=np.float32),
                                    k=depth if mode == "hybrid" else k,
                                    filter=allowed,
                                )
                                if mode == "sparse" and "query_tokens" not in body:
                                    hits = [{"id": bundle.collection._ids[int(l)], "score": float(s)}
                                            for l, s in zip(lbls.tolist(), scores.tolist()) if int(l) in bundle.collection._ids]
                                    self._send_json(HTTPStatus.OK, {"hits": hits[:k]})
                                    return
                                rankings.append(lbls.tolist())
                                weights.append(float(body.get("sparse_weight", 1.0)))

                            if "query_tokens" in body:
                                if bundle.multivector is None:
                                    raise ValueError("collection has no multivector index")
                                qt = np.asarray(body["query_tokens"], dtype=np.float32)
                                if rankings:
                                    fused_lbls, _ = fuse_rankings(rankings, k=depth, rrf_k=float(body.get("rrf_k", 60.0)), weights=weights)
                                    cand_filter = fused_lbls
                                else:
                                    cand_filter = allowed
                                lbls, scores = bundle.multivector.search(qt, k=k, filter=cand_filter)
                                hits = [{"id": bundle.collection._ids[int(l)], "score": float(s)}
                                        for l, s in zip(lbls.tolist(), scores.tolist()) if int(l) in bundle.collection._ids]
                                self._send_json(HTTPStatus.OK, {"hits": hits[:k]})
                                return

                            if not rankings:
                                raise ValueError(f"mode '{mode}' missing matching query payload")
                            fused_lbls, fused_scores = fuse_rankings(
                                rankings, k=k, rrf_k=float(body.get("rrf_k", 60.0)), weights=weights
                            )
                            hits = [{"id": bundle.collection._ids[int(l)], "score": float(s)}
                                    for l, s in zip(fused_lbls.tolist(), fused_scores.tolist()) if int(l) in bundle.collection._ids]
                            self._send_json(HTTPStatus.OK, {"hits": hits[:k]})
                            return

                        if action == "facets":
                            res = bundle.collection.facets(str(body["field"]), where=body.get("where"), limit=int(body.get("limit", 0)))
                            self._send_json(HTTPStatus.OK, {"facets": [{"value": v, "count": c} for v, c in res]})
                            return

                        if action == "stats":
                            res = bundle.collection.stats(str(body["field"]), where=body.get("where"))
                            self._send_json(HTTPStatus.OK, res)
                            return

                        if action == "checkpoint":
                            bundle.collection.checkpoint()
                            bundle.save_sidecars()
                            self._send_json(HTTPStatus.OK, {"status": "checkpointed"})
                            return

                        if action == "compact":
                            report = bundle.collection.compact(threads=int(body.get("threads", 1)))
                            if bundle.sparse is not None:
                                bundle.sparse = bundle.sparse.compact()
                            if bundle.multivector is not None:
                                bundle.multivector = bundle.multivector.compact()
                            bundle.save_sidecars()
                            self._send_json(HTTPStatus.OK, report, _t0=t0)
                            return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"}, _t0=t0)
            except _PayloadTooLargeError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)}, _t0=t0)
            except KeyError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)}, _t0=t0)
            except FileExistsError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)}, _t0=t0)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, _t0=t0)

    return Handler


class EpzeroServer:
    """Context-managed threaded HTTP/REST server over a ``CollectionRegistry``."""

    def __init__(
        self,
        data_dir: str,
        host: str = "127.0.0.1",
        port: int = 8080,
        api_key: str | None = None,
        *,
        auth_token: str | None = None,
        tls_cert: str | None = None,
        tls_key: str | None = None,
        max_body_bytes: int = _DEFAULT_MAX_BODY_BYTES,
        request_timeout: float = _DEFAULT_REQUEST_TIMEOUT,
    ):
        if api_key and auth_token and api_key != auth_token:
            raise ValueError("pass either api_key or auth_token, not conflicting values")
        token = api_key if api_key is not None else auth_token
        if bool(tls_cert) != bool(tls_key):
            raise ValueError("tls_cert and tls_key must both be provided to enable TLS")
        self.registry = CollectionRegistry(data_dir)
        self.api_key = token
        self.metrics = _ServerMetrics()
        self.tls = bool(tls_cert and tls_key)
        self._httpd = ThreadingHTTPServer(
            (host, port),
            _make_handler(self.registry, token, self.metrics, int(max_body_bytes), float(request_timeout)),
        )
        if self.tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=tls_cert, keyfile=tls_key)
            self._httpd.socket = ctx.wrap_socket(self._httpd.socket, server_side=True)
        self.host, self.port = self._httpd.server_address
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        scheme = "https" if self.tls else "http"
        return f"{scheme}://{self.host}:{self.port}"

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()

    def serve_forever(self) -> None:
        try:
            self._httpd.serve_forever()
        finally:
            self.close()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.registry.close()

    def __enter__(self) -> EpzeroServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="epzero-serve", description="Epzero HTTP/REST vector database server")
    parser.add_argument("--data", "--data-dir", dest="data", default="./epzero_data",
                        help="Directory for durable collections")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    parser.add_argument("--api-key", "--auth-token", dest="api_key",
                        default=os.environ.get("EPZERO_API_KEY") or os.environ.get("EPZERO_AUTH_TOKEN"),
                        help="Optional Bearer API key")
    parser.add_argument("--tls-cert", default=None, help="Optional PEM certificate file to enable HTTPS")
    parser.add_argument("--tls-key", default=None, help="Optional PEM private key file to enable HTTPS")
    parser.add_argument("--max-body-mb", type=float, default=32.0, help="Maximum JSON request body size in MiB")
    parser.add_argument("--timeout", type=float, default=_DEFAULT_REQUEST_TIMEOUT,
                        help="Per-connection socket timeout in seconds")
    args = parser.parse_args(argv)
    srv = EpzeroServer(
        args.data,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        tls_cert=args.tls_cert,
        tls_key=args.tls_key,
        max_body_bytes=int(max(0.0, args.max_body_mb) * 1024 * 1024),
        request_timeout=float(args.timeout),
    )
    print(f"epzero-serve {__version__} listening on {srv.url} (data={args.data}, simd={simd_level()}, gpu={gpu_available()})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
