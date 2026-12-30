import io
import json
from pathlib import Path
import subprocess
import sys
import pytest

import epzero
from epzero import collection_cli as cli, ir, server


def write(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


@pytest.mark.parametrize("name", ["docs.wal", "sidecars.wal"])
def test_check_journal_read_only_cli(tmp_path, name):
    journal = tmp_path / name
    frame = ir._frame_wal_record({"seq": 1, "op": "remove", "labels": [123]})
    second = ir._frame_wal_record({"seq": 2, "op": "remove", "labels": [456]})
    # Use the checkout even when pytest is running against an installed native wheel.
    cmd = [sys.executable, "-c", "import epzero,sys; epzero.__path__.insert(0,sys.argv.pop(1)); "
           "sys.modules.pop('epzero.ir', None); epzero.__dict__.pop('ir', None); "
           "sys.modules.pop('epzero.collection_cli', None); epzero.__dict__.pop('collection_cli', None); "
           "from epzero.collection_cli import main; sys.exit(main())",
           str(Path(ir.__file__).parent), "check-journal", str(journal)]
    assert subprocess.run(cmd, capture_output=True).returncode == 2
    assert not list(tmp_path.iterdir())
    for tail, status in [
        (b"", "ok"), (second[:3], "incomplete"), (second[:-1], "incomplete"),
        (second[:-1] + b"!" + second, "corrupt"),
    ]:
        data = frame + tail
        journal.write_bytes(data)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        assert result.returncode == (0 if status == "ok" else 1), result.stderr
        report = json.loads(result.stdout)
        assert report["status"] == status
        assert report["records"] == 1
        assert report["valid_bytes"] == len(frame)
        assert report["unverified_bytes"] == len(tail)
        if tail:
            assert report["offset"] == len(frame)
        assert journal.read_bytes() == data
        assert list(tmp_path.iterdir()) == [journal]


def test_lifecycle_and_failed_update_leave_readable_collection(tmp_path, capsys):
    source, folder = tmp_path / "docs.jsonl", tmp_path / "collection"
    write(source, [dict(id="a", vector=[1, 0], text="alpha"), dict(id="b", vector=[0, 1], text="beta")])
    assert cli.main(["build", str(folder), str(source), "--metric", "l2"]) == 0
    capsys.readouterr()
    assert cli.main(["query", str(folder), "--vector", "[1, 0]", "--k", "1"]) == 0
    assert json.loads(capsys.readouterr().out)[0][0] == "a"
    write(source, [dict(id="a", vector=[2, 0], text="updated")])
    assert cli.main(["upsert", str(folder), str(source)]) == 0
    capsys.readouterr()
    assert cli.main(["query", str(folder), "--mode", "keyword", "--text", "updated", "--k", "1"]) == 0
    assert json.loads(capsys.readouterr().out)[0][0] == "a"
    manifest = (folder / "collection.json").read_bytes()
    write(source, [dict(id="a", vector=[2, 0, 1], text="bad dimension")])
    assert cli.main(["upsert", str(folder), str(source)]) == 2
    assert (folder / "collection.json").read_bytes() == manifest
    assert cli.main(["build", str(folder), str(source)]) == 2
    assert cli.main(["remove", str(folder), "b"]) == 0
    assert len(ir.Collection.load(folder)) == 1
    capsys.readouterr()
    assert cli.main(["inspect", str(folder)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["documents"] == 1 and status["retired_label_slots"] == 2
    assert cli.main(["prune", str(folder), "--keep", "1"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["dry_run"] and len(preview["generations"]) == 2
    assert cli.main(["prune", str(folder), "--keep", "1", "--apply"]) == 0
    assert len(ir.Collection.snapshot_inventory(folder)) == 1
    capsys.readouterr()
    assert cli.main(["compact", str(folder)]) == 0
    assert json.loads(capsys.readouterr().out)["compaction"]["removed_tombstones"] == 2
    assert cli.main(["inspect", str(folder)]) == 0
    compacted = json.loads(capsys.readouterr().out)
    assert compacted["native_tombstones"] == 0 and compacted["retired_label_slots"] == 2
    assert compacted["live_label_entries"] == 1
    assert compacted["native_bytes"] > 0 and compacted["native_capacity"] >= 1


def test_invalid_input_is_rejected_before_creating_folder(tmp_path):
    source, folder = tmp_path / "docs.jsonl", tmp_path / "collection"
    for rows in ([dict(id="a", vector=[float("nan")])],
                 [dict(id="a", vector=[True, 0])],
                 [dict(id="a", vector=[1]), dict(id="a", vector=[2])],
                 [dict(id="a", vector=[1], text="one"), dict(id="b", vector=[2])]):
        write(source, rows)
        assert cli.main(["build", str(folder), str(source)]) == 2
        assert not folder.exists()


def test_repeated_concurrent_cli_writers_preserve_both_histories(tmp_path):
    source, folder = tmp_path / "initial.jsonl", tmp_path / "collection"
    write(source, [dict(id="initial", vector=[0, 0], text="initial")])
    assert cli.main(["build", str(folder), str(source), "--metric", "l2"]) == 0
    script = '''
import json, sys
from pathlib import Path
import epzero
epzero.__path__.insert(0, sys.argv[1])
from epzero.collection_cli import main
folder, worker = sys.argv[2:]
source = Path(folder).parent / (worker + ".jsonl")
print("ready", flush=True)
sys.stdin.readline()
for step in range(8):
    source.write_text("\\n".join(json.dumps(dict(id=label, vector=[step, 1], text=worker + str(step)))
        for label in (worker, worker + "-" + str(step))), encoding="utf-8")
    assert main(["upsert", folder, str(source)]) == 0
    if step % 3 == 0:
        assert main(["prune", folder, "--keep", "2", "--apply"]) == 0
'''
    children = [subprocess.Popen([sys.executable, "-c", script, str(Path(ir.__file__).parent), str(folder), worker],
                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for worker in ("first", "second")]
    try:
        for child in children:
            assert child.stdout.readline().strip() == "ready"
        for child in children:
            child.stdin.write("go\n")
            child.stdin.flush()
        for child in children:
            stdout, stderr = child.communicate(timeout=30)
            assert child.returncode == 0, stdout + stderr
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate()
    result = ir.Collection.load(folder)
    assert len(result) == 19  # initial + two replaced IDs + sixteen distinct inserts
    for worker in ("first", "second"):
        assert worker in result
        assert all(f"{worker}-{step}" in result for step in range(8))
        assert result.retrieve(["q"], texts=[worker + "7"], mode="keyword", k=2)["q"]
    ir.Collection.prune_snapshots(folder, keep=1, dry_run=False)
    assert len(ir.Collection.snapshot_inventory(folder)) == 1
    assert len(ir.Collection.load(folder)) == 19


def test_retry_survives_cli_restart_and_missing_ledger_blocks_prune(tmp_path, capsys):
    source, folder = tmp_path / "input.jsonl", tmp_path / "index"
    write(source, [dict(id="a", vector=[1, 0])])
    assert cli.main(["build", str(folder), str(source)]) == 0
    args = ["upsert", str(folder), str(source), "--batch-id", "import-1"]
    assert cli.main(args) == 0
    capsys.readouterr()
    manifest = (folder / "collection.json").read_bytes()
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["changed"] == 0
    write(source, [dict(id="b", vector=[0, 1])])
    assert cli.main(args) == 2
    assert (folder / "collection.json").read_bytes() == manifest
    (folder / json.loads(manifest)["generation"] / "batches.json").unlink()
    assert cli.main(["prune", str(folder), "--keep", "1", "--apply"]) == 2
    assert len(list(folder.glob("generation-*"))) == 2



@pytest.mark.parametrize("command, name", [(cli.main, "epzero-collection"), (server.main, "epzero-serve")])
def test_cli_version_does_not_create_files(command, name, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as result:
        command(["--version"])
    assert result.value.code == 0
    assert capsys.readouterr().out.strip() == f"{name} {epzero.__edition__} {epzero.__version__}"
    assert not list(tmp_path.iterdir())


def test_validate_and_pipe(tmp_path, monkeypatch, capsys):
    source = tmp_path / "docs.jsonl"
    folder = tmp_path / "index"
    rows = [dict(id="a", vector=[1, 0], text=""), dict(id="b", vector=[0, 1], text="beta")]
    source.write_bytes(("\n".join(map(json.dumps, rows)) + "\n").encode("utf-8-sig"))
    before = source.read_bytes()
    assert cli.main(["validate", str(source), "--dimensions", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == {"documents": 2, "dimensions": 2, "keyword_search": True}
    assert source.read_bytes() == before and list(tmp_path.iterdir()) == [source]
    for width in ("0", "-1", "3"):
        assert cli.main(["validate", str(source), "--dimensions", width]) == 2
    assert cli.main(["build", str(folder), str(source)]) == 0
    capsys.readouterr()
    query = ["query", str(folder), "--k", "1", "--vector"]
    assert cli.main(query + ["[0,1]"]) == 0
    expected = json.loads(capsys.readouterr().out)
    assert expected[0][0] == "b"
    monkeypatch.setattr(sys, "stdin", io.StringIO("[0, 1]\n"))
    assert cli.main(query + ["-"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
    for invalid in ("", "[]", "[1]", "[0, 1]\n[1, 0]"):
        monkeypatch.setattr(sys, "stdin", io.StringIO(invalid))
        assert cli.main(query + ["-"]) == 2


@pytest.mark.parametrize("bad, detail", [
    (b"{", "invalid JSON"),
    (b"\xff", "UTF-8"),
    (b'{"id":"first","vector":[3,4]}', "first seen on line 1"),
    (b'{"id":"b","vector":[1]}', "expected 2 dimensions, got 1"),
    (b'{"id":"b","vector":[1,1e39]}', "finite float32"),
    (b'{"id":"b","vector":[1,0],"text":"two"}', "every document"),
    (b'{"id":"b","vector":[1,null]}', "numbers"),
])
def test_validate_and_import_share_line_diagnostics(tmp_path, capsys, bad, detail):
    source, folder = tmp_path / "docs.jsonl", tmp_path / "new"
    source.write_bytes(b'{"id":"first","vector":[1,0]}\n\n' + bad)
    for command in (["validate"], ["build", str(folder)], ["upsert", str(folder)]):
        assert cli.main(command + [str(source)]) == 2
        captured = capsys.readouterr()
        assert not captured.out and "line 3" in captured.err and detail in captured.err
        assert not folder.exists()


def test_validate_empty_or_vector_only(tmp_path, capsys):
    source = tmp_path / "input.jsonl"
    source.write_bytes(b"\r\n")
    assert cli.main(["validate", str(source)]) == 2
    assert "no documents" in capsys.readouterr().err
    write(source, [{"id": "a", "vector": [1, 0]}])
    assert cli.main(["validate", str(source)]) == 0
    assert json.loads(capsys.readouterr().out)["keyword_search"] is False
