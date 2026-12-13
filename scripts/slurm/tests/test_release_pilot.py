"""Recompute the public Fashion-MNIST comparison with only the standard library."""

import csv
import hashlib
import itertools
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[3] / "web/public/benchmarks"


def read(part):
    with (ROOT / f"fashion-130-140-{part}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_published_pilot():
    # Bind public data to the reviewed wheel pilot. Ignore checkout CRLF conversion.
    expected_hashes = {
        'fashion-130-140-summary.csv': 'dd41fc6017507d8e140a30ea88821d88a38fa6d55dd12a494cf45ac3ccdac7e2',
        'fashion-130-140-sweeps.csv': '669f725ff5ee6ad34f29a0fdc0610b9ac0358ed5563473903c50f0da0cdb403e',
    }
    for name, digest in expected_hashes.items():
        assert hashlib.sha256((ROOT / name).read_text().encode()).hexdigest() == digest
    sweeps = read("sweeps")
    targets = read("summary")
    methods = {(r["edition"], r["method"]) for r in sweeps}
    assert len(methods) == 7 and len(sweeps) == 327
    expected = set(itertools.product(("10", "100"), methods, ("0.9", "0.95", "0.98", "0.99")))
    for r in sweeps:
        qps = [float(r[f"qps_{i}"]) for i in (1, 2, 3)]
        assert all(0 < v < math.inf for v in qps)
        r["qps"] = median(qps)
        assert 0 <= float(r["recall"]) <= 1
        assert 0 < float(r["p50_ms"]) <= float(r["p95_ms"]) <= float(r["p99_ms"]) < math.inf
    for row in targets:
        k, method, floor = row["k"], (row["edition"], row["method"]), row["recall_floor"]
        expected.remove((k, method, floor))
        winners, times = [], []
        for i in range(3):
            points = [r for r in sweeps if (r["edition"], r["method"]) == method
                      and r["k"] == k and r["rebuild"] == str(i)]
            duration, = {float(p["build_s"]) for p in points}
            assert 0 < duration < math.inf
            times.append(duration)
            qualified = [r for r in points if float(r["recall"]) >= float(floor)]
            if qualified:
                winner = max(qualified, key=lambda r: r["qps"])
                winners.append(winner)
                assert winner["qps"] == float(row[f"qps{i}"])
            else:
                assert not row[f"qps{i}"]
        assert int(row["builds"]) == len(winners)
        assert median(times) == float(row["median_build_s"])
        for key in ("qps", "recall", "p99_ms"):
            value = row[f"median_{key}"]
            if len(winners) == 3:
                assert median(float(w[key]) for w in winners) == float(value)
            else:
                assert not value
    assert not expected


if __name__ == "__main__":
    test_published_pilot()
    print("Verified 56 operating points across 42 builds.")
