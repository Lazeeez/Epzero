"""Regression checks for combining independent Slurm builds at a measured recall floor."""

import hashlib
import itertools
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paired"))
from paired import DATASETS, METHODS, WIDTHS
from report import summarize
from intake import check_receipts


def write_cell(root, dataset, k, rep):
    folder = root / f"{dataset}-{k}-{rep}" / "measurements"
    folder.mkdir(parents=True)
    run = {"smoke": False, "pilot": False, "dataset": dataset, "k": k, "replicate": rep,
           "sources": {}, "harness_sha256": "h", "driver_sha256": "d", "dataset_sha256": dataset}
    (folder / "run.json").write_text(json.dumps(run))
    (folder / "recall-floors.csv").write_text("")
    for edition, method in METHODS:
        samples = [10 + rep] * 5
        result = {"build_seconds": 2, "param": "ef", "sweep": [
            {"ef": w, "qps": samples[0], "qps_samples": samples, "recall": .94 if rep == 2 else .96,
             "p50_ms": 1, "p95_ms": 2, "p99_ms": 3} for w in WIDTHS[k]]}
        record = {"dataset": dataset, "k": k, "queries": 1000, "rounds": 5, "search_threads": 1,
                  "M": 16, "ef_construction": 200, "build_threads": 24, "skipped": {},
                  "environment": {"cpu": "test", "versions": {}}, "libraries": {method: result}}
        (folder / f"{edition}-{method}.json").write_text(json.dumps(record))
        (folder / f"{edition}-{method}.log").write_text("test fixture")
    checks = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in folder.iterdir()]
    (folder / "complete.sha256").write_text("".join(checks))
    return folder


def test_report_requires_every_cell_and_preserves_failures_to_reach_floor(tmp_path):
    cells = iter(itertools.product(list(DATASETS)[:3], WIDTHS, range(3)))
    last = next(cells)
    for cell in cells:
        write_cell(tmp_path, *cell)
    with pytest.raises(ValueError, match="missing cells"):
        list(summarize(tmp_path))
    folder = write_cell(tmp_path, *last)
    rows = list(summarize(tmp_path))[1:]
    assert len(rows) == 3 * 2 * 7 * 4
    assert all(r[5:] == [3, 10, 11, 12, 11] for r in rows if r[4] == .9)
    assert all(r[5:] == [2, 10, 11, None, None] for r in rows if r[4] == .95)
    (folder / "common-hnswlib.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        list(summarize(tmp_path))


def test_refuses_mismatched_release_before_aggregation(tmp_path):
    write_cell(tmp_path, next(iter(DATASETS)), 10, 0)
    with pytest.raises(ValueError, match="requested release"):
        list(summarize(tmp_path, {"oss": {}, "pro": {}}))


def test_receipts_bind_task_driver_and_selected_points(tmp_path):
    dataset = next(iter(DATASETS))
    folder = write_cell(tmp_path, dataset, 10, 0)
    with pytest.raises(ValueError, match="array task"):
        check_receipts(tmp_path, b"", b"")
    task = tmp_path / "123_0-r0"
    folder.parent.rename(task)
    folder = task / "measurements"
    manifest = b"d  paired.py\nh  compete.py\n"
    for file in ("SHA256SUMS", "build-inputs.sha256", "glass.commit"):
        (task / file).write_bytes(manifest)
    (task / "sources.json").write_bytes(b"{}")
    path = folder / "run.json"
    run = json.loads(path.read_text())
    path.write_text(json.dumps(dict(run, build_threads=24, order=METHODS)))
    with pytest.raises(ValueError, match="packet or execution"):
        check_receipts(tmp_path, b"altered  paired.py\nh  compete.py\n", b"{}")
    for edition, method in METHODS:
        path = folder / f"{edition}-{method}.json"
        record = json.loads(path.read_text())
        record["n"], record["dim"], record["metric"] = DATASETS[dataset]
        record["environment"]["cpu"] = "Xeon Gold 6226"
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="operating points"):
        check_receipts(tmp_path, manifest, b"{}")
