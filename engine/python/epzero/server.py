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
import threading
import time
import uuid
from functools import wraps
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import numpy as np

from . import (
    Collection,
    __edition__,
    __version__,
    fuse_rankings,
    gpu_available,
    gpu_device_count,
    gpu_device_info,
    machine,
    simd_level,
)
from .ir import _write_json_atomically

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# POST /collections/{name}/{action} routes, each with its own latency histogram in /metrics.
_ROUTES = ("upsert", "delete", "search", "facets", "stats", "checkpoint", "compact", "repair")
_DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB
_DEFAULT_REQUEST_TIMEOUT = 30.0
_DEFAULT_MAX_INFLIGHT = 64  # concurrent requests served before answering 503 (health and metrics always served)
# Machine-readable error codes by HTTP status, sent beside the message as {"error": ..., "code": ...}.
_ERROR_CODES = {400: "invalid_request", 401: "unauthorized", 404: "not_found", 409: "conflict",
                413: "payload_too_large", 500: "internal", 503: "overloaded"}
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class _CollectionNotFound(KeyError):
    pass


class _ServerMetrics:
    """Thread-safe Prometheus metrics counters for epzero-serve."""

    # Latency histogram bucket bounds (seconds), Prometheus style: p50/p95/p99 per route from the scrape.
    BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.errors_total = 0
        self.duration_seconds_sum = 0.0
        self._routes: dict[str, list] = {}  # route -> [bucket counts..., count, sum]

    def record(self, status: int, elapsed: float, route: str = "other") -> None:
        with self._lock:
            self.requests_total += 1
            if status >= 400:
                self.errors_total += 1
            self.duration_seconds_sum += elapsed
            row = self._routes.setdefault(route, [0] * len(self.BUCKETS) + [0, 0.0])
            for i, bound in enumerate(self.BUCKETS):
                if elapsed <= bound:
                    row[i] += 1
            row[-2] += 1
            row[-1] += elapsed

    def render(self, registry: CollectionRegistry) -> str:
        with self._lock:
            req = self.requests_total
            err = self.errors_total
            dur = self.duration_seconds_sum
            routes = {name: list(row) for name, row in self._routes.items()}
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
            "# HELP epzero_http_route_duration_seconds HTTP request handling seconds by route.",
            "# TYPE epzero_http_route_duration_seconds histogram",
        ]
        for name in sorted(routes):
            row = routes[name]
            for bound, count in zip(self.BUCKETS, row):
                lines.append(f'epzero_http_route_duration_seconds_bucket{{route="{name}",le="{bound}"}} {count}')
            lines.append(f'epzero_http_route_duration_seconds_bucket{{route="{name}",le="+Inf"}} {row[-2]}')
            lines.append(f'epzero_http_route_duration_seconds_count{{route="{name}"}} {row[-2]}')
            lines.append(f'epzero_http_route_duration_seconds_sum{{route="{name}"}} {row[-1]:.6f}')
        lines += [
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
        indeg_rows = registry.in_degree_metrics()
        lines.append("# HELP epzero_collection_low_indeg_frac Fraction of live nodes with layer-0 in-degree <= 2.")
        lines.append("# TYPE epzero_collection_low_indeg_frac gauge")
        for cname, stats in indeg_rows:
            esc = cname.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'epzero_collection_low_indeg_frac{{collection="{esc}"}} {float(stats["low_frac"]):.6f}')
        lines.append("# HELP epzero_collection_tail_indeg_ratio Ratio of newest-20% to oldest-50% mean layer-0 in-degree.")
        lines.append("# TYPE epzero_collection_tail_indeg_ratio gauge")
        for cname, stats in indeg_rows:
            esc = cname.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'epzero_collection_tail_indeg_ratio{{collection="{esc}"}} {float(stats["tail_ratio"]):.6f}')
        return "\n".join(lines) + "\n"


class _CollectionBundle:
    def __init__(self, name: str, folder: str, collection: Collection):
        self.name = name
        self.folder = folder
        self.collection = collection
        self.lock = collection._lock

    @property
    def sparse(self):
        return self.collection.sparse

    @property
    def multivector(self):
        return self.collection.multivector

    def close(self) -> None:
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
                col = Collection.open(folder, sync=cfg.get("sync", "always"))
                self._bundles[entry] = _CollectionBundle(entry, folder, col)

    def create(self, name: str, *, dim: int, metric: str = "cosine", text: bool = False,
               sparse: bool = False, multivector_dim: int = 0, multivector_sq8: bool = False,
               quantization: str = "none", sync: str = "always", embedding: dict | None = None) -> dict[str, Any]:
        if not _NAME_RE.match(name):
            raise ValueError("collection name must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
        with self._lock:
            if name in self._bundles:
                raise FileExistsError(f"collection '{name}' already exists")
            folder = os.path.join(self.data_dir, name)
            col = Collection.open(folder, dim=int(dim), metric=metric, text=bool(text),
                                  sparse=bool(sparse), multivector_dim=int(multivector_dim),
                                  multivector_sq8=bool(multivector_sq8), multivector_metric="cosine",
                                  quantization=quantization, sync=sync, embedding=embedding)
            try:
                _write_json_atomically(os.path.join(folder, "server_meta.json"), {
                    "name": name, "dim": int(dim), "metric": metric, "text": bool(text),
                    "sparse": bool(sparse), "multivector_dim": int(multivector_dim),
                    "multivector_sq8": bool(multivector_sq8), "sync": str(sync),
                })
            except BaseException:
                col.close()
                raise
            bundle = _CollectionBundle(name, folder, col)
            self._bundles[name] = bundle
            return self._info(bundle)

    def list_all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._info(b) for b in self._bundles.values()]

    def in_degree_metrics(self) -> list[tuple[str, dict[str, Any]]]:
        with self._lock:
            bundles = list(self._bundles.values())
        return [(b.name, b.collection.in_degree_stats()) for b in bundles]

    def get(self, name: str) -> _CollectionBundle:
        with self._lock:
            if name not in self._bundles:
                raise _CollectionNotFound(f"collection '{name}' not found")
            return self._bundles[name]

    def delete(self, name: str) -> None:
        with self._lock:
            bundle = self._bundles.pop(name, None)
            if bundle is None:
                raise _CollectionNotFound(f"collection '{name}' not found")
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
            "embedding": bundle.collection.embedding,
        }


def _openapi_spec() -> dict[str, Any]:
    """OpenAPI 3.0 description with request/response schemas, so generated clients are typed."""
    def ref(name: str) -> dict[str, str]:
        return {"$ref": f"#/components/schemas/{name}"}

    def body(name: str) -> dict[str, Any]:
        return {"required": True, "content": {"application/json": {"schema": ref(name)}}}

    def ok(name: str, status: str = "200") -> dict[str, Any]:
        errors = {code: {"description": text, "content": {"application/json": {"schema": ref("Error")}}}
                  for code, text in (("400", "Invalid request"), ("401", "Missing or wrong bearer token"),
                                     ("404", "No such collection"), ("413", "Body over the size limit"),
                                     ("503", "At the concurrent request limit; see Retry-After"))}
        return {status: {"description": "Success", "content": {"application/json": {"schema": ref(name)}}}, **errors}

    floats = {"type": "array", "items": {"type": "number"}}
    sparse = {"type": "object", "required": ["indices", "values"],
              "properties": {"indices": {"type": "array", "items": {"type": "integer", "minimum": 0}}, "values": floats}}
    name_param = {"name": "name", "in": "path", "required": True,
                  "schema": {"type": "string", "pattern": _NAME_RE.pattern}}
    request_id = {"name": "X-Request-ID", "in": "header", "required": False, "schema": {"type": "string"},
                  "description": "Echoed in the response (one is generated when absent)"}
    action = lambda summary, req, resp, extra=(): {"post": {
        "summary": summary, "parameters": [name_param, request_id, *extra], "requestBody": body(req), "responses": ok(resp)}}
    schemas = {
        "Error": {"type": "object", "required": ["error", "code"], "properties": {
            "error": {"type": "string"}, "code": {"type": "string", "enum": sorted(set(_ERROR_CODES.values()))},
            "request_id": {"type": "string"}}},
        "CreateCollection": {"type": "object", "required": ["name", "dim"], "properties": {
            "name": {"type": "string", "pattern": _NAME_RE.pattern}, "dim": {"type": "integer", "minimum": 1},
            "metric": {"type": "string", "enum": ["cosine", "l2", "ip"], "default": "cosine"},
            "text": {"type": "boolean", "default": False}, "sparse": {"type": "boolean", "default": False},
            "multivector_dim": {"type": "integer", "minimum": 0, "default": 0},
            "multivector_sq8": {"type": "boolean", "default": False},
            "quantization": {"type": "string", "enum": ["none", "sq8", "rabitq"], "default": "none"},
            "sync": {"type": "string", "enum": ["always", "batch", "none"], "default": "always"},
            "embedding": {"type": "object", "additionalProperties": {"nullable": True},
                          "description": "Model fingerprint, e.g. model, revision, normalize, query_prefix"}}},
        "CollectionInfo": {"type": "object", "properties": {
            "name": {"type": "string"}, "count": {"type": "integer"}, "dim": {"type": "integer"},
            "has_text": {"type": "boolean"}, "has_sparse": {"type": "boolean"}, "has_multivector": {"type": "boolean"},
            "multivector_tokens": {"type": "integer"}, "embedding": {"type": "object", "nullable": True}}},
        "CollectionList": {"type": "object", "properties": {"collections": {"type": "array", "items": ref("CollectionInfo")}}},
        "Upsert": {"type": "object", "required": ["ids", "vectors"], "properties": {
            "ids": {"type": "array", "items": {"type": "string"}}, "vectors": {"type": "array", "items": floats},
            "texts": {"type": "array", "items": {"type": "string"}},
            "metadatas": {"type": "array", "items": {"type": "object"}},
            "sparse_vectors": {"type": "array", "items": {**sparse, "nullable": True}},
            "multivectors": {"type": "array", "items": {"type": "array", "items": floats, "nullable": True}},
            "batch_id": {"type": "string", "minLength": 1, "maxLength": 256,
                         "description": "Retry key: a repeat with the same contents is not applied again"}}},
        "UpsertResult": {"type": "object", "properties": {
            "upserted": {"type": "integer"}, "applied": {"type": "boolean"}, "count": {"type": "integer"}}},
        "Delete": {"type": "object", "required": ["ids"], "properties": {"ids": {"type": "array", "items": {"type": "string"}}}},
        "DeleteResult": {"type": "object", "properties": {"removed": {"type": "integer"}, "count": {"type": "integer"}}},
        "Search": {"type": "object", "properties": {
            "k": {"type": "integer", "minimum": 1, "default": 10},
            "mode": {"type": "string", "enum": ["dense", "keyword", "sparse", "hybrid"], "default": "dense"},
            "vector": floats, "text": {"type": "string"}, "sparse_query": sparse,
            "query_tokens": {"type": "array", "items": floats, "description": "ColBERT MaxSim (re)ranking"},
            "where": {"type": "object", "description": "Metadata filter"}, "ef": {"type": "integer", "minimum": 1},
            "candidates": {"type": "integer", "minimum": 1}, "rrf_k": {"type": "number", "default": 60},
            "vector_weight": {"type": "number"}, "text_weight": {"type": "number"}, "sparse_weight": {"type": "number"}}},
        "SearchResult": {"type": "object", "properties": {"hits": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}, "score": {"type": "number"}}}}}},
        "FieldQuery": {"type": "object", "required": ["field"], "properties": {
            "field": {"type": "string"}, "where": {"type": "object"}, "limit": {"type": "integer", "minimum": 0}}},
        "Facets": {"type": "object", "properties": {"facets": {"type": "array", "items": {
            "type": "object", "properties": {"value": {}, "count": {"type": "integer"}}}}}},
        "Stats": {"type": "object", "additionalProperties": True},
        "Compact": {"type": "object", "properties": {"threads": {"type": "integer", "minimum": 1, "default": 1}}},
        "Repair": {"type": "object", "properties": {
            "budget_frac": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.10},
            "budget_nodes": {"type": "integer", "minimum": 0, "default": 0},
            "scope": {"type": "string", "enum": ["recent_indeg", "recent_tail", "global_indeg"], "default": "recent_indeg"},
            "backlinks_per_target": {"type": "integer", "minimum": 1, "default": 4},
            "ef_repair": {"type": "integer", "minimum": 1, "default": 100},
            "min_safe_indeg": {"type": "integer", "minimum": 0, "default": 4},
            "threads": {"type": "integer", "minimum": 0, "default": 0}}},
        "Report": {"type": "object", "additionalProperties": True},
        "Empty": {"type": "object"},
    }
    idempotency = {"name": "Idempotency-Key", "in": "header", "required": False, "schema": {"type": "string"},
                   "description": "Same as batch_id"}
    return {
        "openapi": "3.0.3",
        "info": {"title": "Epzero Vector Database API", "version": __version__},
        "components": {"schemas": schemas,
                       "securitySchemes": {"bearer": {"type": "http", "scheme": "bearer"}}},
        "security": [{"bearer": []}],
        "paths": {
            "/healthz": {"get": {"summary": "Liveness and runtime info", "security": [],
                                 "responses": {"200": {"description": "Server status"}}}},
            "/metrics": {"get": {"summary": "Prometheus text metrics, with a latency histogram per route", "security": [],
                                 "responses": {"200": {"description": "Prometheus exposition format"}}}},
            "/openapi.json": {"get": {"summary": "This document", "security": [],
                                      "responses": {"200": {"description": "OpenAPI 3.0"}}}},
            "/gpu": {"get": {"summary": "CUDA GPU availability and VRAM info", "responses": ok("Report")}},
            "/collections": {
                "get": {"summary": "List collections", "responses": ok("CollectionList")},
                "post": {"summary": "Create a durable collection", "requestBody": body("CreateCollection"),
                         "responses": {**ok("CollectionInfo", "201"),
                                       "409": {"description": "Exists", "content": {"application/json": {"schema": ref("Error")}}}}},
            },
            "/collections/{name}": {
                "get": {"summary": "Collection metadata and counts", "parameters": [name_param], "responses": ok("CollectionInfo")},
                "delete": {"summary": "Delete a collection and its folder", "parameters": [name_param], "responses": ok("Report")},
            },
            "/collections/{name}/upsert": action("Add or replace documents, all modalities in one transaction",
                                                 "Upsert", "UpsertResult", (idempotency,)),
            "/collections/{name}/delete": action("Remove documents by id", "Delete", "DeleteResult"),
            "/collections/{name}/search": action("Dense, keyword, sparse, hybrid or MaxSim search", "Search", "SearchResult"),
            "/collections/{name}/facets": action("Metadata value counts", "FieldQuery", "Facets"),
            "/collections/{name}/stats": action("Numeric metadata summary", "FieldQuery", "Stats"),
            "/collections/{name}/checkpoint": action("Checkpoint the journals", "Empty", "Report"),
            "/collections/{name}/compact": action("Rebuild without tombstones", "Compact", "Report"),
            "/collections/{name}/repair": action("Zero-memory degree-aware bounded layer-0 tail repair", "Repair", "Report"),
        },
    }


def _make_handler(registry: CollectionRegistry, api_key: str | None, metrics: _ServerMetrics,
                  max_body_bytes: int, request_timeout: float, max_inflight: int = _DEFAULT_MAX_INFLIGHT):
    slots = threading.BoundedSemaphore(max_inflight) if max_inflight > 0 else None

    def admitted(method):
        """Request bookkeeping: start time, request id, and the concurrent-request limit."""
        @wraps(method)
        def run(self) -> None:
            self._started = time.perf_counter()
            self._body_read = False
            incoming = self.headers.get("X-Request-ID", "")
            self._request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex
            path = urlparse(self.path).path.rstrip("/") or "/"
            if slots is None or path in ("/healthz", "/metrics"):
                method(self)
                return
            if not slots.acquire(blocking=False):
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE,
                                {"error": f"the server is serving its limit of {max_inflight} requests; retry shortly"},
                                headers={"Retry-After": "1"})
                return
            try:
                method(self)
            finally:
                slots.release()
        return run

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

        def _route(self) -> str:
            parts = urlparse(self.path).path.rstrip("/").split("/")
            if self.command == "POST" and len(parts) == 4 and parts[1] == "collections":
                return parts[3] if parts[3] in _ROUTES else "other"
            if self.command == "POST" and parts == ["", "collections"]:
                return "create"
            return {"GET": "read", "DELETE": "drop"}.get(self.command, "other")

        def _elapsed(self, t0: float | None) -> float:
            start = t0 if t0 is not None else getattr(self, "_started", None)
            return 0.0 if start is None else time.perf_counter() - start

        def _common_headers(self) -> None:
            self.send_header("X-Request-ID", getattr(self, "_request_id", "") or uuid.uuid4().hex)
            # A body left unread would be parsed as the next request on this keep-alive connection.
            if int(self.headers.get("Content-Length") or 0) > 0 and not getattr(self, "_body_read", False):
                self.close_connection = True
                self.send_header("Connection", "close")

        def _send_json(self, status: int, payload: Any, *, _t0: float | None = None,
                       headers: dict[str, str] | None = None) -> None:
            if int(status) >= 400 and isinstance(payload, dict) and "error" in payload:
                payload = {**payload, "code": payload.get("code", _ERROR_CODES.get(int(status), "error")),
                           "request_id": getattr(self, "_request_id", None)}
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self._common_headers()
            self.end_headers()
            self.wfile.write(raw)
            metrics.record(int(status), self._elapsed(_t0), self._route())

        def _send_text(self, status: int, text: str, content_type: str, *, _t0: float | None = None) -> None:
            raw = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self._common_headers()
            self.end_headers()
            self.wfile.write(raw)
            metrics.record(int(status), self._elapsed(_t0), self._route())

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
            self._body_read = True
            obj = json.loads(body.decode("utf-8"))
            if not isinstance(obj, dict):
                raise ValueError("JSON body must be an object")
            return obj

        @admitted
        def do_GET(self) -> None:  # noqa: N802
            t0 = self._started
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

        @admitted
        def do_DELETE(self) -> None:  # noqa: N802
            t0 = self._started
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

        @admitted
        def do_POST(self) -> None:  # noqa: N802
            t0 = self._started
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
                        embedding=body.get("embedding"),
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
                            # A retried request with the same batch id (or Idempotency-Key header) is not applied twice.
                            keys = self.headers.get_all("Idempotency-Key", [])
                            if len(keys) > 1:
                                raise ValueError("send only one Idempotency-Key")
                            if "batch_id" in body and not isinstance(body["batch_id"], str):
                                raise ValueError("batch_id must be a string")
                            if keys and body.get("batch_id", keys[0]) != keys[0]:
                                raise ValueError("batch_id and Idempotency-Key must match")
                            batch_id = body.get("batch_id", keys[0] if keys else None)
                            applied = bundle.collection.add(ids, vecs, texts=texts, metadatas=metas,
                                                            sparse_vectors=body.get("sparse_vectors"),
                                                            multivectors=body.get("multivectors"),
                                                            batch_id=batch_id)
                            self._send_json(HTTPStatus.OK, {"upserted": len(ids) if applied else 0, "applied": applied,
                                                            "count": len(bundle.collection)}, _t0=t0)
                            return

                        if action == "delete":
                            ids = [str(x) for x in body["ids"]]
                            removed = bundle.collection.remove(ids)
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
                            self._send_json(HTTPStatus.OK, {"status": "checkpointed"})
                            return

                        if action == "compact":
                            report = bundle.collection.compact(threads=int(body.get("threads", 1)))
                            self._send_json(HTTPStatus.OK, report, _t0=t0)
                            return

                        if action == "repair":
                            report = bundle.collection.repair_tail(
                                budget_frac=float(body.get("budget_frac", 0.10)),
                                scope=str(body.get("scope", "recent_indeg")),
                                backlinks_per_target=int(body.get("backlinks_per_target", 4)),
                                ef_repair=int(body.get("ef_repair", 100)),
                                min_safe_indeg=int(body.get("min_safe_indeg", 4)),
                                budget_nodes=int(body.get("budget_nodes", 0)),
                                threads=int(body.get("threads", 0)),
                            )
                            self._send_json(HTTPStatus.OK, report, _t0=t0)
                            return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"}, _t0=t0)
            except _PayloadTooLargeError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)}, _t0=t0)
            except _CollectionNotFound as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)}, _t0=t0)
            except FileExistsError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)}, _t0=t0)
            except OSError as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}, _t0=t0)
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
        max_inflight: int = _DEFAULT_MAX_INFLIGHT,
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
            _make_handler(self.registry, token, self.metrics, int(max_body_bytes), float(request_timeout),
                          int(max_inflight)),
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
    parser.add_argument("--version", action="version", version=f"%(prog)s {__edition__} {__version__}")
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
    parser.add_argument("--max-inflight", type=int, default=_DEFAULT_MAX_INFLIGHT,
                        help="Concurrent requests served before answering 503 with Retry-After (0: no limit)")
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
        max_inflight=int(args.max_inflight),
    )
    print(f"epzero-serve {__version__} listening on {srv.url} (data={args.data}, simd={simd_level()}, gpu={gpu_available()})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
