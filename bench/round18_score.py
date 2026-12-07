"""Score round 18's recorded predictions (scripts/pace/round18-trial.sh, P1-P3 and check C1) from its result files.

    python bench/round18_score.py [RESULTS_DIR]          (default: bench/results/pace/gold6226)

Speeds at recall 0.95 are read as in round14_score.py (queries per second, interpolated). Every rule was written
before any round 18 result. The tolerance is 7%: identical builds differed by up to 7% within one run in round 17.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from round14_score import HERE, at, load  # noqa: E402

TARGET = 0.95
TOLERANCE = 1.07
FRESH = ("celeba-resnet-2048-cosine", "landmark-nomic-768-normalized", "inaturalist-resnet-2048-cosine",
         "codesearchnet-jina-768-cosine", "dbpedia-openai-1000k-angular")


def nav(entry):
    m = re.match(r"nav_dim (\d+)", entry.get("note", ""))
    return int(m.group(1)) if m else None


def bits(entry):
    m = re.search(r"code_bits (\d)", entry.get("note", ""))
    return int(m.group(1)) if m else None


def within(a, best):
    """a is within the tolerance of best: reaches the target wherever best does, and no more than 7% slower."""
    return best is None or (a is not None and a * TOLERANCE >= best)


def show(q):
    return "-" if q is None else f"{q:,.0f}"


def score(folder):
    runs = load(folder, "*-speed-round18-k*.json")
    lines, verdict = [], {}
    p1, p2, p3, c1 = [], [], [], []
    for (ds, k), d in sorted(runs.items()):
        libs = d["libraries"]
        need = ("epzero-k-8bit", "epzero-k-4bit", "epzero-k-4bit-n8", "epzero-k-4bit-n4", "epzero-k-mcb")
        if not all(n in libs for n in need):
            lines.append(f"  {ds} k{k}: missing {[n for n in need if n not in libs]}")
            continue
        q = {n: at(libs[n]["sweep"], TARGET) for n in need}
        glass = at(libs["glass-sq4"]["sweep"], TARGET) if "glass-sq4" in libs else None
        n8, n4, trial = nav(libs["epzero-k-4bit-n8"]), nav(libs["epzero-k-4bit-n4"]), nav(libs["epzero-k-4bit"])
        tag = "fresh" if ds in FRESH else "tuning"
        lines.append(f"  {ds} k{k} ({tag}; 8-bit rule {n8}, 4-bit rule {n4}; QPS at {TARGET}): glass-sq4 {show(glass)}, "
                     + ", ".join(f"{n[len('epzero-k-'):]} {show(q[n])}" for n in need)
                     + f"; trial built {trial}, mcb built {bits(libs['epzero-k-mcb'])} bits on {nav(libs['epzero-k-mcb'])}")
        if n8 != n4:
            best = max((x for x in (q["epzero-k-4bit-n8"], q["epzero-k-4bit-n4"]) if x is not None), default=None)
            ok = within(q["epzero-k-4bit"], best)
            (p1 if ds in FRESH else p2).append(ok)
            lines.append(f"      P1/P2 count trial within 7% of the faster count: {'holds' if ok else 'FAILS'}")
            same = "epzero-k-4bit-n8" if trial == n8 else "epzero-k-4bit-n4" if trial == n4 else None
            if same:
                a, b = q["epzero-k-4bit"], q[same]
                ok = a is not None and b is not None and 1 / TOLERANCE <= a / b <= TOLERANCE
                c1.append(ok)
                lines.append(f"      C1 trial-built vs the same count fixed: {show(a)} vs {show(b)} -> {'within 7%' if ok else 'OUTSIDE 7%'}")
        best = max((x for x in (q["epzero-k-8bit"], q["epzero-k-4bit-n8"], q["epzero-k-4bit-n4"]) if x is not None), default=None)
        ok = within(q["epzero-k-mcb"], best)
        p3.append(ok)
        b8, bm = libs["epzero-k-8bit"]["build_seconds"], libs["epzero-k-mcb"]["build_seconds"]
        lines.append(f"      P3 measure_code_bits within 7% of the fastest arm: {'holds' if ok else 'FAILS'} (build {bm / b8:.2f}x the 8-bit default's)")
    verdict["P1 (count trial, every fresh dataset and k)"] = bool(p1) and all(p1)
    verdict["P2 (count trial, every tuning dataset and k)"] = bool(p2) and all(p2)
    verdict["P3 (measure_code_bits, every dataset and k)"] = bool(p3) and all(p3)
    verdict["C1 (trial-built index as fast as the same count fixed; <3 outside 7%)"] = bool(c1) and sum(not ok for ok in c1) < 3
    return lines, verdict


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "pace", "gold6226")
    lines, verdict = score(folder)
    print("\n".join(lines))
    print()
    for name, held in verdict.items():
        print(f"{name}: {'HOLDS' if held else 'FAILS'}")


if __name__ == "__main__":
    main()
