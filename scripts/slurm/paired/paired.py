"""Run one matched CPU benchmark cell. Each method gets a fresh process and build."""

import argparse
import csv
import hashlib
import importlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys


HERE = Path(__file__).resolve().parent
METHODS = [("oss", "epzero-at-k"), ("pro", "epzero-at-k"), ("pro", "epzero-auto-sah4-half"),
           ("common", "glass"), ("common", "glass-sq4"), ("common", "hnswlib"), ("common", "faiss-hnsw")]
DATASETS = {"gist-960-euclidean": (1_000_000, 960, "euclidean"),
            "gooaq-distilroberta-768-normalized": (1_475_024, 768, "normalized"),
            "coco-nomic-768-normalized": (282_360, 768, "normalized"),
            "fashion-mnist-784-euclidean": (60_000, 784, "euclidean")}
FLOORS = (.90, .95, .98, .99)
WIDTHS = {10: (10, 12, 16, 20, 32, 40, 60, 80, 120, 200, 400, 800, 1200),
          100: (100, 150, 200, 300, 400, 600, 800, 1200, 1600)}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def smoke_dataset(path):
    import h5py
    import numpy as np

    rng = np.random.default_rng(42)
    base = rng.normal(size=(4096, 64)).astype("f4")
    queries = rng.normal(size=(80, 64)).astype("f4")
    distances = (base * base).sum(axis=1) - 2 * queries @ base.T
    with h5py.File(path, "x") as f:
        f.attrs["distance"] = "euclidean"
        f["train"], f["test"], f["neighbors"] = base, queries, distances.argsort(axis=1)[:, :100]


def check_data(path, k, smoke):
    import h5py
    import numpy as np

    expected = (4096, 64, "euclidean") if smoke else DATASETS[path.stem]
    with h5py.File(path) as f:
        n, d = f["train"].shape
        metric = f.attrs["distance"]
        if isinstance(metric, bytes):
            metric = metric.decode()
        count, test_dim = f["test"].shape
        truth = f["neighbors"][:count, :k]
        if ((n, d, metric) != expected or test_dim != d or count < (80 if smoke else 1000)
                or truth.shape != (count, k) or not np.issubdtype(truth.dtype, np.integer)
                or truth.min() < 0 or truth.max() >= n
                or (np.diff(np.sort(truth, axis=1), axis=1) == 0).any()):
            raise ValueError(f"unexpected data or ground truth in {path}")
    return min(count, 10_000)


def worker():
    import compete

    edition, method, prefix, core = sys.argv[2:6]
    root = Path(prefix).resolve()
    if edition in ("oss", "pro"):
        epzero = importlib.import_module("epzero")
        dist_name = "epzero" if edition == "oss" else "epzero-pro"
        dist = metadata.distribution(dist_name)
        if (not Path(epzero.__file__).resolve().is_relative_to(root)
                or not Path(epzero._core.__file__).resolve().is_relative_to(root)
                or Path(dist.locate_file("")).resolve() != root):
            raise ValueError(f"{dist_name} imported from unexpected installation")
        expected = json.loads((HERE / "sources.json").read_text())[edition]
        if (dist_name, dist.version, epzero.__version__) != (expected["distribution"], expected["version"], expected["version"]):
            raise ValueError("unexpected installed engine version")
        print(dist_name, dist.version, epzero.simd_level(), sha(epzero._core.__file__), flush=True)
    elif method in ("glass", "glass-sq4", "hnswlib"):
        module = importlib.import_module("glass" if method.startswith("glass") else method)
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f"unexpected native installation: {module.__file__}")
        print(module.__file__, sha(module.__file__), flush=True)
    else:
        import faiss
        print("FAISS", faiss.get_compile_options(), flush=True)

    def environment():
        info = original_environment()
        package = {"glass-sq4": "glass", "faiss-hnsw": "faiss-cpu"}.get(method, method)
        info["versions"] = {name: metadata.version(name) for name in
                            ("numpy", "h5py", dist_name if edition != "common" else package)}
        info.pop("commit", None)
        if edition != "common":
            info["engine_source"] = json.loads((HERE / "sources.json").read_text())[edition]
        return info

    original_environment = compete.environment
    compete.environment = environment

    class AutoAtK(compete.EpzeroAtK8):
        name = "epzero-at-k"
        settings = {}

    adapter = AutoAtK if method == AutoAtK.name else compete.LIBRARIES[method]

    class Pinned(adapter):
        def build(self, base):
            super().build(base)
            os.sched_setaffinity(0, {int(core)})

    compete.LIBRARIES[method] = Pinned
    original_recall = compete.recall_at_k

    def checked_recall(found, truth, k):
        if found.shape != (len(truth), k):
            raise ValueError(f"search returned {found.shape} for {len(truth)} queries at k={k}")
        return original_recall(found, truth, k)

    compete.recall_at_k = checked_recall
    sys.argv = [sys.argv[0], *sys.argv[6:]]
    compete.main()


def validate(record, method, data, k, count, rounds, widths):
    lib = record["libraries"]
    if (record["skipped"] or set(lib) != {method} or record["dataset"] != data.stem
            or (record["k"], record["queries"], record["rounds"], record["search_threads"]) != (k, count, rounds, 1)):
        raise ValueError(f"incomplete result for {method}")
    result = lib[method]
    if not set(widths).issubset(row[result["param"]] for row in result["sweep"]):
        raise ValueError(f"missing search widths for {method}")
    if not math.isfinite(result["build_seconds"]) or result["build_seconds"] <= 0:
        raise ValueError(f"invalid build time for {method}")
    for row in result["sweep"]:
        samples = row["qps_samples"]
        if (len(samples) != rounds or not all(math.isfinite(v) and v > 0 for v in samples)
                or statistics.median(samples) != row["qps"] or not 0 <= row["recall"] <= 1
                or not 0 < row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"] < math.inf):
            raise ValueError(f"invalid timed point for {method}: {row}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--k", type=int, choices=WIDTHS, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--replicate", type=int, default=0)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--pilot", action="store_true", help="1,000 real queries and three timing rounds")
    args = parser.parse_args()
    data = args.data.absolute()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.smoke:
        smoke_dataset(data)
    count = check_data(data, args.k, args.smoke)
    widths = [args.k, 2 * args.k] if args.smoke else WIDTHS[args.k]
    rounds = 2 if args.smoke else 5
    latency_queries = 20 if args.smoke else 500
    if args.pilot:
        count = min(count, 1000)
        widths = (10, 12, 16, 20, 32, 40, 60, 80, 120, 160) if args.k == 10 else (100, 150, 200, 300, 400)
        rounds, latency_queries = 3, 100
    slot = 0 if args.smoke else list(DATASETS).index(data.stem) * 2 + int(args.k == 100)
    offset = (slot + 3 * args.replicate) % len(METHODS)
    order = METHODS[offset:] + METHODS[:offset]
    core = min(os.sched_getaffinity(0))
    run = {"smoke": args.smoke, "pilot": args.pilot, "dataset": data.stem, "dataset_sha256": sha(data), "k": args.k,
           "replicate": args.replicate, "search_cpu": core, "build_threads": args.threads,
           "order": order, "sources": json.loads((HERE / "sources.json").read_text()),
           "harness_sha256": sha(HERE / "compete.py"), "driver_sha256": sha(__file__)}
    (out / "run.json").write_text(json.dumps(run, indent=2))
    files = []
    rows = []
    for edition, method in order:
        label = f"{edition}-{method}"
        result_path = out / f"{label}.json"
        prefix = (args.packages / edition).resolve()
        env = dict(os.environ, PYTHONPATH=str(prefix), PYTHONNOUSERSITE="1")
        cmd = [sys.executable, str(Path(__file__).resolve()), "worker", edition, method, str(prefix), str(core),
               "--data", str(data), "--libs", method, "--out", str(result_path),
               "--threads", str(args.threads), "--search-threads", "1", "--rounds", str(rounds),
               "--queries", str(count), "--latency-queries", str(latency_queries), "--k", str(args.k),
               "--widths", ",".join(map(str, widths))]
        print(label, flush=True)
        with (out / f"{label}.log").open("w") as log:
            subprocess.run(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = validate(json.loads(result_path.read_text()), method, data, args.k, count, rounds, widths)
        files.extend([result_path, out / f"{label}.log"])
        for floor in FLOORS:
            best = max((r for r in result["sweep"] if r["recall"] >= floor), key=lambda r: r["qps"], default={})
            rows.append([data.stem, args.k, args.replicate, edition, method, floor, best.get(result["param"]),
                         best.get("recall"), best.get("qps"), best.get("p99_ms"), result["build_seconds"]])
    with (out / "recall-floors.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "k", "replicate", "edition", "method", "floor", "effort", "recall",
                         "median_qps", "p99_ms", "build_seconds"])
        writer.writerows(rows)
    files.extend([out / "run.json", out / "recall-floors.csv"])
    (out / "complete.sha256").write_text("".join(f"{sha(p)}  {p.name}\n" for p in files))


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker()
    else:
        main()
