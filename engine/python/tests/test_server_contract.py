"""REST contract: request ids, typed errors, the concurrent-request limit, connection reuse, OpenAPI schemas."""
import http.client
import json
import socket
import time

import pytest

from epzero.server import EpzeroServer


def _conn(srv):
    return http.client.HTTPConnection(srv.host, srv.port, timeout=10)


def _request(conn, method, path, body=None, headers=None):
    raw = None if body is None else json.dumps(body).encode()
    conn.request(method, path, raw, {"Content-Type": "application/json", **(headers or {})})
    resp = conn.getresponse()
    return resp, json.loads(resp.read() or b"null")


def test_invalid_ids_never_mutate_documents(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        conn = _conn(srv)
        assert _request(conn, "POST", "/collections", {"name": "c", "dim": 2})[0].status == 201
        path = "/collections/c/"
        original = {"ids": ["a", "b"], "vectors": [[1, 0], [0, 1]]}
        assert _request(conn, "POST", path + "upsert", original)[0].status == 200
        for ids in ("ab", {"a": 1, "b": 2}, ["a", 2], None):
            for action in ("upsert", "delete"):
                resp, error = _request(conn, "POST", path + action, {"ids": ids, "vectors": [[0, 1], [1, 0]]})
                assert resp.status == 400 and error["code"] == "invalid_request"
        _, result = _request(conn, "POST", path + "search", {"vector": [1, 0], "k": 2})
        assert [hit["id"] for hit in result["hits"]] == ["a", "b"]


def test_request_ids_and_error_codes(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        conn = _conn(srv)
        resp, _ = _request(conn, "GET", "/collections", headers={"X-Request-ID": "trace-42"})
        assert resp.status == 200 and resp.getheader("X-Request-ID") == "trace-42"
        resp, out = _request(conn, "GET", "/collections/missing", headers={"X-Request-ID": "bad id with spaces"})
        assert resp.status == 404 and out["code"] == "not_found" and out["error"]
        assert out["request_id"] == resp.getheader("X-Request-ID") != "bad id with spaces"
        resp, out = _request(conn, "POST", "/collections", {"name": "../escape", "dim": 2})
        assert resp.status == 400 and out["code"] == "invalid_request"
        _request(conn, "POST", "/collections", {"name": "c", "dim": 2})
        resp, out = _request(conn, "POST", "/collections", {"name": "c", "dim": 2})
        assert resp.status == 409 and out["code"] == "conflict"
    with EpzeroServer(str(tmp_path / "srv2"), host="127.0.0.1", port=0, api_key="secret") as srv:
        resp, out = _request(_conn(srv), "GET", "/collections")
        assert resp.status == 401 and out["code"] == "unauthorized"


def test_rejected_body_closes_the_connection(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0, max_body_bytes=64) as srv:
        conn = _conn(srv)
        resp, out = _request(conn, "POST", "/collections", {"name": "c", "dim": 2, "pad": "x" * 200})
        assert resp.status == 413 and out["code"] == "payload_too_large"
        assert resp.getheader("Connection") == "close"
        resp, out = _request(_conn(srv), "POST", "/collections", {"name": "c", "dim": 2})
        assert resp.status == 201  # a fresh connection is unaffected


def test_concurrent_request_limit_answers_503(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0, max_inflight=1, request_timeout=5) as srv:
        stalled = socket.create_connection((srv.host, srv.port), timeout=10)
        stalled.sendall(b"POST /collections HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                        b"Content-Length: 100\r\n\r\n")  # holds the only slot while its body never arrives
        time.sleep(0.3)
        resp, out = _request(_conn(srv), "GET", "/collections")
        assert resp.status == 503 and out["code"] == "overloaded" and resp.getheader("Retry-After") == "1"
        resp, _ = _request(_conn(srv), "GET", "/healthz")
        assert resp.status == 200  # health is always served
        stalled.close()
        deadline = time.time() + 10
        while time.time() < deadline:
            resp, _ = _request(_conn(srv), "GET", "/collections")
            if resp.status == 200:
                break
            time.sleep(0.2)
        assert resp.status == 200


def test_openapi_schemas_resolve(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        _, spec = _request(_conn(srv), "GET", "/openapi.json")
    schemas = spec["components"]["schemas"]
    refs = []

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                refs.append(node["$ref"].rsplit("/", 1)[1])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(spec)
    assert refs and all(name in schemas for name in refs)
    upsert = spec["paths"]["/collections/{name}/upsert"]["post"]
    assert upsert["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/Upsert")
    assert "batch_id" in schemas["Upsert"]["properties"] and "503" in upsert["responses"]


def test_retry_rejects_ambiguous_keys_before_upsert(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        conn = _conn(srv)
        assert _request(conn, "POST", "/collections", {"name": "c", "dim": 2})[0].status == 201
        path = "/collections/c/upsert"
        body = {"ids": ["a"], "vectors": [[1, 0]]}
        headers = {"Idempotency-Key": "abc"}
        for bad in (0, None, ["abc"], "different"):
            assert _request(conn, "POST", path, dict(body, batch_id=bad), headers)[0].status == 400
        assert _request(conn, "POST", path, body, headers)[1]["applied"] is True
        assert _request(conn, "POST", path, dict(body, batch_id="abc"))[1]["applied"] is False


def test_malformed_content_length_and_transfer_encoding_return_400_and_close(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        for bad_hdr in (b"Content-Length: notanumber\r\n", b"Transfer-Encoding: chunked\r\n"):
            with socket.create_connection((srv.host, srv.port), timeout=5) as s:
                s.sendall(b"POST /collections HTTP/1.1\r\nHost: x\r\n" + bad_hdr + b"\r\n")
                resp = s.recv(4096).decode("utf-8", errors="replace")
            assert resp.startswith("HTTP/1.1 400 ")
            assert "Connection: close" in resp


def test_collection_create_and_search_strict_validation(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        conn = _conn(srv)
        for bad_create in (
            {"name": 123, "dim": 2},
            {"name": "c1", "dim": True},
            {"name": "c2", "dim": 0},
            {"name": "c3", "dim": 2, "text": "false"},
            {"name": "c4", "dim": 2, "sparse": "true"},
        ):
            resp, err = _request(conn, "POST", "/collections", bad_create)
            assert resp.status == 400 and err["code"] == "invalid_request"

        assert _request(conn, "POST", "/collections", {"name": "c", "dim": 2})[0].status == 201
        assert _request(conn, "POST", "/collections/c/upsert", {"ids": ["a"], "vectors": [[1, 0]]})[0].status == 200
        for bad_search in (
            {"vector": [1, 0], "k": 0},
            {"vector": [1, 0], "k": -1},
            {"vector": [1, 0], "k": True},
            {"vector": [1, 0], "mode": "bogus"},
            {"mode": "keyword", "text": "hello"},
        ):
            resp, err = _request(conn, "POST", "/collections/c/search", bad_search)
            assert resp.status == 400 and err["code"] == "invalid_request"


def test_unstarted_server_close_does_not_deadlock(tmp_path):
    srv = EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0)
    srv.close()
    srv.close()  # idempotent


def test_in_degree_metrics_cached_and_delete_safe(tmp_path):
    with EpzeroServer(str(tmp_path / "srv"), host="127.0.0.1", port=0) as srv:
        conn = _conn(srv)
        assert _request(conn, "POST", "/collections", {"name": "c", "dim": 2})[0].status == 201
        assert _request(conn, "POST", "/collections/c/upsert", {"ids": ["a", "b"], "vectors": [[1, 0], [0, 1]]})[0].status == 200
        first = srv.registry.in_degree_metrics()
        second = srv.registry.in_degree_metrics()
        assert first == second and len(first) == 1
        assert _request(conn, "DELETE", "/collections/c")[0].status == 200
        assert srv.registry.in_degree_metrics() == []
