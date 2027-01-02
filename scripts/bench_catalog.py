"""Exercise a local sample directory containing vectors.npy, queries.npy and sample.json."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

import epzero


def run(folder, threads, quantized):
    meta = json.loads((folder / "sample.json").read_text(encoding="utf-8"))
    rows = np.load(folder / "vectors.npy", mmap_mode="r", allow_pickle=False)
    queries = np.load(folder / "queries.npy", allow_pickle=False)
    n, dim = rows.shape
    if n < 1000 or not len(queries) or queries.shape[1] != dim:
        raise ValueError("Expected at least 1000 vectors and compatible queries")
    edits = np.arange(0, n, 100, dtype=np.int64)
    options = dict(quantization="sq8", nav_dim=64, keep_vectors=True) if quantized else {}
    idx = epzero.Index(dim, metric=meta["metric"], max_elements=n + len(edits),
                       M=16, ef_construction=96, **options)
    start = time.perf_counter()
    if quantized:
        idx.train(rows, threads=threads)
    # Append a new cohort to a running catalog without changing older IDs.
    split = n * 9 // 10
    idx.add(rows[:split], labels=np.arange(split), threads=threads)
    idx.add(rows[split:], labels=np.arange(split, n), threads=threads)
    record = dict(edition=epzero.__edition__, data=folder.name, n=n, dim=dim, queries=len(queries),
                  build_s=time.perf_counter() - start, settings=options)
    truth = idx.exact_search(queries, k=10, threads=threads)[0]

    def measure(index):
        recall = {}
        probes = [(64, 0), (256, 0), (1024, 0)]
        if quantized:
            probes.extend([(256, 64), (256, 256)])
        for ef, rerank in probes:
            labels = index.search(queries, k=10, ef=ef, rerank=rerank, threads=threads)[0]
            hits = sum(len(set(a) & set(b)) for a, b in zip(labels, truth))
            recall[f"ef{ef}_rerank{rerank or 'default'}"] = hits / truth.size
        return recall

    record["fresh"] = measure(idx)
    # A compiled filter is a snapshot. A reinserted label has a new slot.
    ids = np.array([0, 1, 1, 2, n + 1])
    stale = idx.filter(ids)
    for label in edits:
        if not idx.remove(int(label)):
            raise RuntimeError("Missing label during edit")
    idx.add(rows[edits], labels=edits, threads=threads)
    if len(idx) != n or idx.deleted_count != len(edits):
        raise RuntimeError("Incorrect counts after reinsertion")
    labels = idx.search(queries[:20], k=5, filter=stale)[0]
    if any(sorted(row) != [-1, -1, -1, 1, 2] for row in labels):
        raise RuntimeError("Stale filter included a new or forbidden row")
    record["reinserted"] = measure(idx)
    compact = idx.compact(threads=threads)
    del idx
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "snapshot.epz"
        compact.save(path)
        record["bytes"] = path.stat().st_size
        del compact
        restored = epzero.Index.load(path)
        if len(restored) != n or restored.deleted_count:
            raise RuntimeError("Compacted counts changed after reload")
        try:
            restored.search(queries[:1], k=5, filter=stale)
        except ValueError as exc:
            if "different index" not in str(exc):
                raise
        else:
            raise RuntimeError("An obsolete filter was accepted")
        labels = restored.search(queries, k=5, filter=restored.filter(ids), threads=threads)[0]
        if any(sorted(row) != [-1, -1, 0, 1, 2] for row in labels):
            raise RuntimeError("Filter returned missing, duplicate or disallowed labels")
        record["reopened"] = measure(restored)
        del restored
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", nargs="+", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quantized", action="store_true", help="use sq8 with 64 navigation dimensions")
    args = parser.parse_args()
    for sample in args.samples:
        run(sample, args.threads, args.quantized)
