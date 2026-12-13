"""Summarize a completed Slurm array across three independent index builds per cell."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import statistics
import sys

from paired import DATASETS, FLOORS, METHODS, WIDTHS, sha, validate


def summarize(root, expected_sources=None):
    expected = set(itertools.product(list(DATASETS)[:3], WIDTHS, range(3)))
    cells, rows, fingerprints = set(), {}, {}
    for path in sorted(root.glob("*/measurements/run.json")):
        run = json.loads(path.read_text())
        if run["smoke"] or run["pilot"]:
            continue
        cell = run["dataset"], run["k"], run["replicate"]
        dataset, k, rep = cell
        if cell not in expected or cell in cells:
            raise ValueError(f"unexpected or duplicate cell {cell}: {path}")
        cells.add(cell)
        folder = path.parent
        names = ["run.json", "recall-floors.csv"]
        for edition, method in METHODS:
            names.extend([f"{edition}-{method}.json", f"{edition}-{method}.log"])
        manifest = dict(line.split("  ", 1)[::-1] for line in (folder / "complete.sha256").read_text().splitlines())
        if set(manifest) != set(names) or any(sha(folder / n) != manifest[n] for n in names):
            raise ValueError(f"result checksum mismatch in {folder}")

        def match(key, value):
            if fingerprints.setdefault(key, value) != value:
                raise ValueError(f"mismatched {key} in {folder}")

        if expected_sources is not None and run["sources"] != expected_sources:
            raise ValueError("results do not match the requested release sources")
        match("sources", run["sources"])
        match("driver", run["driver_sha256"])
        match("harness", run["harness_sha256"])
        match(("data", dataset), run["dataset_sha256"])
        for edition, method in METHODS:
            record = json.loads((folder / f"{edition}-{method}.json").read_text())
            env = record["environment"]
            if edition in run["sources"]:
                source = run["sources"][edition]
                if (env.get("engine_source") != source or source["source_changes"]
                        or env["versions"].get(source["distribution"]) != source["version"]):
                    raise ValueError(f"inconsistent engine provenance in {folder}")
            match("cpu", env["cpu"])
            match(("versions", edition, method), env["versions"])
            match("build configuration", (record["build_threads"], record["M"], record["ef_construction"]))
            match(("queries", dataset), record["queries"])
            result = validate(record, method, Path(dataset + ".hdf5"), k, record["queries"], 5, WIDTHS[k])
            for floor in FLOORS:
                best = max((r["qps"] for r in result["sweep"] if r["recall"] >= floor), default=None)
                rows.setdefault((dataset, k, edition, method, floor), {})[rep] = best
    if cells != expected:
        raise ValueError(f"missing cells (dataset, k, rebuild): {sorted(expected - cells)}")
    yield ["dataset", "k", "edition", "method", "recall_floor", "builds_reaching_floor",
           "qps_build_0", "qps_build_1", "qps_build_2", "median_across_all_three"]
    for key, builds in sorted(rows.items()):
        qps = [builds[i] for i in range(3)]
        covered = sum(v is not None for v in qps)
        yield [*key, covered, *qps, statistics.median(qps) if covered == 3 else None]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--sources", type=Path, default=Path(__file__).with_name("sources.json"))
    args = parser.parse_args()
    expected = json.loads(args.sources.read_text())
    if set(expected) != {"oss", "pro"}:
        raise ValueError("expected a paired source manifest")
    csv.writer(sys.stdout, lineterminator="\n").writerows(summarize(args.results, expected))
