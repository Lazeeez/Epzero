"""Recompute the public CPU benchmark tables from individual timed batches."""
import csv
from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parents[3] / "web/public/benchmarks"
HASHES = {
    "summary": "7ebc5734f9c9ac7f83131b823c4467f2be267ae8689b7da448ebbe3499aaa36c",
    "sweeps": "ce0ab67d579275efd70c82632f172571b4abb49a4ccaec7d7a11b3faef3c8852",
}
WIDTHS = {10: {10, 12, 16, 20, 32, 40, 60, 80, 120, 200, 400, 800, 1200},
          100: {100, 150, 200, 300, 400, 600, 800, 1200, 1600}}


def read(part):
    text = (BASE / f"server-130-140-{part}.csv").read_text(encoding="utf8")
    assert sha256(text.encode()).hexdigest() == HASHES[part]
    return list(csv.DictReader(text.splitlines()))


def recompute(shared_grid=False):
    sweeps = read("sweeps")
    assert len(sweeps) == 1432
    groups = {}
    for r in sweeps:
        key = r["dataset"], int(r["k"]), r["edition"], r["method"]
        samples = [float(r[f"qps_{i}"]) for i in range(1, 6)]
        assert all(isfinite(v) and v > 0 for v in samples)
        assert 0 <= float(r["recall"]) <= 1
        assert 0 < float(r["p50_ms"]) <= float(r["p95_ms"]) <= float(r["p99_ms"]) < float("inf")
        r["qps"] = median(samples)
        groups.setdefault(key, [[], [], []])[int(r["rebuild"])].append(r)
    assert len(groups) == 42
    for (key, builds), floor in product(groups.items(), (0.9, 0.95, 0.98, 0.99)):
        selected, seconds = [], []
        for rows in builds:
            duration, = {float(r["build_s"]) for r in rows}
            assert isfinite(duration) and duration > 0
            seconds.append(duration)
            widths = {int(r["effort"]) for r in rows}
            grid = WIDTHS[key[1]]
            assert grid <= widths and len(widths) == len(rows)
            eligible = [r for r in rows if float(r["recall"]) >= floor
                        and (not shared_grid or int(r["effort"]) in grid)]
            selected.append(max(eligible, key=lambda r: r["qps"], default=None))
        n = sum(r is not None for r in selected)
        medians = [median(float(r[name]) for r in selected) if n == 3 else ""
                   for name in ("qps", "recall", "p99_ms")]
        yield (*key, floor, n, *(r["qps"] if r else "" for r in selected), *medians, median(seconds))


def test_release_server():
    generated = sorted([str(v) for v in r] for r in recompute())
    assert len(generated) == 168
    assert generated == sorted(list(r.values()) for r in read("summary"))


if __name__ == "__main__":
    test_release_server()
    print("Verified 168 operating points across 126 builds.")
    for row in recompute(shared_grid=True):
        if row[4] == 0.95:
            print(*row[:4], round(row[9]) if row[9] else "unqualified")
