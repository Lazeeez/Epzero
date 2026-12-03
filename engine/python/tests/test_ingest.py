import json

import numpy as np
import pytest

from epzero import collection_cli, ingest, ir


def write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_batched_ingestion_and_cli_query(tmp_path, monkeypatch, capsys):
    source, vectors, folder = (tmp_path / name for name in ("input.jsonl", "vectors.jsonl", "collection"))
    write(source, [{"id": "a", "text": "apple"}, {"id": "b", "text": "banana"}, {"id": "c", "text": "apple pie"}])
    calls = []
    def encode(texts):
        calls.append(len(texts))
        return [[1, 0] if text.startswith("apple") else [0, 1] for text in texts]
    monkeypatch.setattr(ingest, "local_encoder", lambda *a, **kw: encode)
    assert collection_cli.main(["embed", str(source), str(vectors), "--model", "unused", "--batch-size", "2"]) == 0
    assert calls == [2, 1]
    assert json.loads(capsys.readouterr().out)["documents"] == 3
    assert collection_cli.main(["build", str(folder), str(vectors)]) == 0
    capsys.readouterr()
    assert collection_cli.main(["encode-query", "banana", "--model", "unused"]) == 0
    query = capsys.readouterr().out
    assert collection_cli.main(["query", str(folder), "--vector", query, "--k", "1"]) == 0
    assert json.loads(capsys.readouterr().out)[0][0] == "b"
    assert len(ir.Collection.load(folder)) == 3


@pytest.mark.parametrize("fault", ["duplicate", "dimension", "nan", "zero", "empty", "invalid-json"])
def test_failed_encoding_never_publishes_partial_output(tmp_path, fault):
    source, output = tmp_path / "input", tmp_path / "output"
    rows = [{"id": "a", "text": "first"}, {"id": "b", "text": "second"}]
    if fault == "duplicate":
        rows[1]["id"] = "a"
    if fault == "empty":
        rows[1]["text"] = " "
    write(source, rows)
    if fault == "invalid-json":
        source.write_text(source.read_text() + "\nbad", encoding="utf-8")
    def encode(texts):
        if texts[0] == "second":
            return {"dimension": [[1, 2, 3]], "nan": [[np.nan, 0]], "zero": [[0, 0]]}.get(fault, [[1, 0]])
        return [[1, 0]]
    with pytest.raises(ValueError):
        ingest.encode_jsonl(source, output, encode, batch_size=1)
    assert not output.exists() and not list(tmp_path.glob(".embeddings-*"))


def test_existing_output_is_preserved_and_model_path_checked(tmp_path):
    output = tmp_path / "existing"
    output.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ingest.encode_jsonl(tmp_path / "missing", output, None)
    assert output.read_text() == "keep"
    with pytest.raises(ValueError, match="existing local"):
        ingest.local_encoder(tmp_path / "absent-model")
