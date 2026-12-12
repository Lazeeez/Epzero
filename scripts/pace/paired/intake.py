"""Verify remote results against the original private packet before exporting tables."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import tarfile

from paired import DATASETS, FLOORS, METHODS, sha
from report import summarize


def check_receipts(root, manifest, sources):
    hashes = dict(line.split("  ", 1)[::-1] for line in manifest.decode().splitlines())
    inputs = set()
    arrays = set()
    points = {}
    for path in sorted(root.glob("*/measurements/run.json")):
        run = json.loads(path.read_text())
        if run["smoke"] or run["pilot"]:
            continue
        folder = path.parent.parent
        dataset, k, rep = run["dataset"], run["k"], run["replicate"]
        slot = list(DATASETS).index(dataset) * 2 + int(k == 100)
        job = re.fullmatch(r"(\d+)_(\d+)-r\d+", folder.name)
        if not job or int(job[2]) != slot + rep * 6:
            raise ValueError(f"wrong array task at {folder}")
        arrays.add(job[1])
        inputs.add((sha(folder / "build-inputs.sha256"), sha(folder / "glass.commit")))
        offset = (slot + 3 * rep) % len(METHODS)
        order = METHODS[offset:] + METHODS[:offset]
        if (run["driver_sha256"] != hashes["paired.py"] or run["harness_sha256"] != hashes["compete.py"]
                or (folder / "SHA256SUMS").read_bytes() != manifest
                or (folder / "sources.json").read_bytes() != sources
                or run["build_threads"] != 24 or [tuple(x) for x in run["order"]] != order):
            raise ValueError(f"packet or execution mismatch at {folder}")
        rows = []
        for edition, method in order:
            record = json.loads((path.parent / f"{edition}-{method}.json").read_text())
            if ((record["n"], record["dim"], record["metric"]) != DATASETS[dataset]
                    or record["build_threads"] != 24 or "Gold 6226" not in record["environment"]["cpu"]
                    or not 1000 <= record["queries"] <= 10000):
                raise ValueError(f"unexpected hardware or workload at {folder}")
            result = record["libraries"][method]
            for floor in FLOORS:
                best = max((r for r in result["sweep"] if r["recall"] >= floor),
                           key=lambda r: r["qps"], default={})
                key = dataset, k, edition, method, floor
                values = [best.get("qps"), best.get("recall"), best.get("p99_ms"), result["build_seconds"]]
                rows.append([dataset, k, rep, edition, method, floor, best.get(result["param"]),
                             values[1], values[0], *values[2:]])
                points.setdefault(key, []).append(values)
        with (path.parent / "recall-floors.csv").open(newline="") as stream:
            actual = list(csv.reader(stream))
        if actual[1:] != [["" if v is None else str(v) for v in row] for row in rows]:
            raise ValueError(f"operating points differ from raw sweep at {folder}")
    if len(arrays) != 1 or len(inputs) != 1:
        raise ValueError("expected one array and one set of competitor inputs")
    return points


def intake(root, packet, output):
    with tarfile.open(packet, "r:gz") as archive:
        manifest = archive.extractfile("SHA256SUMS").read()
        sources = archive.extractfile("sources.json").read()
        for line in manifest.decode().splitlines():
            digest, name = line.split("  ", 1)
            with archive.extractfile(name) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError(f"damaged local packet member {name}")
    summary = list(summarize(root, json.loads(sources)))
    points = check_receipts(root, manifest, sources)
    table = [["dataset", "k", "edition", "method", "floor", "qualified_builds",
              "median_qps", "median_recall", "median_p99_ms", "median_build_s"]]
    for row in summary[1:]:
        builds = points[tuple(row[:5])]
        covered = sum(b[0] is not None for b in builds)
        medians = [statistics.median(col) if None not in col else None for col in zip(*builds)]
        if len(builds) != 3 or row[5] != covered or row[-1] != medians[0]:
            raise ValueError(f"inconsistent aggregation for {row[:5]}")
        table.append([*row[:6], *medians])
    output.mkdir(exist_ok=False)
    for name, data in (("paired-summary", summary), ("operating-points", table)):
        with (output / f"{name}.csv").open("x", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(data)
    (output / "packet.sha256").write_text(sha(packet) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "packet", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    intake(args.results, args.packet, args.output)
