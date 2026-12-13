"""Epzero against the fastest graph-based ANN libraries, on the ann-benchmarks datasets.

Libraries (each optional: one that fails to import is skipped and the run says so):
  epzero, epzero-sq8   this repository (full precision; 8-bit codes + exact re-rank)
  hnswlib          the reference HNSW implementation
  faiss-hnsw       FAISS IndexHNSWFlat
  faiss-ivfpq      FAISS tuned for speed: IVF + 4-bit PQ fast-scan + exact re-rank (IVF{4 sqrt n},PQ{d/2}x4fs,RFlat)
  usearch          USearch HNSW
  vsag             VSAG HGraph with SQ8 codes + exact re-rank (Ant Group)
  glass            Glass HNSW with SQ8U codes + refine (Zilliz)

Fairness rules (as in compare_libs.py):
  * graph indexes get the same degree (M, i.e. 2M links on the base layer) and build beam;
  * search is single-threaded and batched, so timing covers each library's C++ loop (except VSAG,
    whose Python binding searches one query per call: its numbers include ~1-2 us of Python call
    overhead per query, noted in the output);
  * one process, timing rounds interleaved with a rotating library order, median QPS reported;
  * angular (cosine) datasets are normalized once and searched with L2 by everyone, which ranks
    neighbours identically.

    python bench/compete.py --data data/ann/gist-960-euclidean.hdf5 --out results/gist1m.json --cache data/indexes
"""

import argparse
import json
import math
import os
import re
import statistics
import time

import numpy as np


# Every library here is run on L2: cosine-like distances by normalizing first, which ranks the same.
NORMALIZED_METRICS = ("angular", "cosine", "normalized")
LEARN_QUERIES = 1000  # sample queries an out-of-distribution dataset ships, for calibration


def load_dataset(path, max_queries):
    """An ann-benchmarks or VIBE HDF5 file: train (base), test (queries), neighbors (exact top 100), and
    for VIBE's out-of-distribution sets `learn`, sample queries from the query distribution."""
    import h5py

    global LEARN
    with h5py.File(path, "r") as f:
        metric = f.attrs.get("distance", "euclidean")
        metric = metric.decode() if isinstance(metric, bytes) else str(metric)
        base = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        queries = np.ascontiguousarray(f["test"][:max_queries], dtype=np.float32)
        truth = np.asarray(f["neighbors"][:max_queries])
        LEARN = np.ascontiguousarray(f["learn"][:LEARN_QUERIES], dtype=np.float32) if "learn" in f else None
    if metric not in NORMALIZED_METRICS + ("euclidean",):
        raise SystemExit(f"{path}: the {metric} distance isn't supported by this harness (only euclidean and cosine-like)")
    if metric in NORMALIZED_METRICS:
        base /= np.linalg.norm(base, axis=1, keepdims=True) + 1e-12
        queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12
        if LEARN is not None:
            LEARN /= np.linalg.norm(LEARN, axis=1, keepdims=True) + 1e-12
    return base, queries, truth, metric


LEARN = None


def rss_mb():
    """This process's resident memory, in MB (Linux; 0 elsewhere)."""
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, ValueError):
        return 0.0


def environment():
    """What a result needs to be reproduced: code, libraries, CPU and huge-page setting."""
    import importlib.metadata
    import platform
    import subprocess

    def read(path):
        try:
            with open(path) as f:
                return f.read().strip()
        except OSError:
            return None

    def commit():
        try:
            return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    versions = {}
    for package in ("epzero", "hnswlib", "faiss-cpu", "usearch", "pyvsag", "glass", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    cpu = next((line.split(":", 1)[1].strip() for line in (read("/proc/cpuinfo") or "").splitlines() if line.startswith("model name")), None)
    return {"commit": commit(), "versions": versions, "cpu": cpu, "kernel": platform.release(), "cores": os.cpu_count(),
            "transparent_hugepage": read("/sys/kernel/mm/transparent_hugepage/enabled")}


def recall_at_k(found, truth, k):
    hits = sum(len(set(np.asarray(f[:k]).tolist()) & set(t[:k].tolist())) for f, t in zip(found, truth))
    return hits / (len(found) * k)


class Library:
    """build(base) / save(path) / load(path, base) / search(queries, k, param) -> labels; params: the sweep."""

    params = [10, 20, 40, 80, 120, 200, 400, 800]
    param_name = "ef"
    saves = True
    note = ""

    def __init__(self, dim, args):
        self.dim, self.args = dim, args


class Epzero(Library):
    name = "epzero"
    quantization = "none"
    options = {}  # extra Index() arguments

    def __init__(self, dim, args):
        super().__init__(dim, args)
        import epzero

        self.mod = epzero

    def build(self, base):
        self.index = self.mod.Index(self.dim, "l2", len(base), self.args.M, self.args.efc, quantization=self.quantization, **self.options)
        if self.quantization != "none":
            self.index.train(base[: min(len(base), 200_000)])
        self.index.add(base, threads=self.args.threads)
        if getattr(self, "refine_build", False):
            self.index.refine_links(self.args.threads)
        if getattr(self, "after_build", False):
            self.index.fill_free_links(self.args.threads)
        self._tune(base)

    def _tune(self, base):
        # The best prefetch setting for this machine, measured on a sample of the data (as Glass's
        # optimize step does); not saved with the index, so it runs after loading too.
        if hasattr(self.index, "tune_prefetch"):
            sample = np.random.default_rng(0).choice(len(base), min(len(base), 1000), replace=False)
            print(f"{self.name:12s} prefetch {self.index.tune_prefetch(base[sample])}")

    def save(self, path):
        self.index.save(path)

    def load(self, path, base):
        self.index = self.mod.Index.load(path)
        self._tune(base)

    def search(self, q, k, ef):
        return self.index.search(q, k=k, ef=ef, threads=self.args.search_threads)[0]


class EpzeroSq8(Epzero):
    name = "epzero-sq8"
    quantization = "sq8"


class EpzeroSq8Default(EpzeroSq8):
    """The same index with the default prefetching (every neighbour's first line up front) instead
    of tune_prefetch's pick: tells whether the tuner's choice helps at the measured beam widths.
    Not in the default comparison (scripts/slurm/prefetch.sbatch runs it)."""

    name = "epzero-sq8-default"
    cache_name = "epzero-sq8"

    def _tune(self, base):
        print(f"{self.name:12s} prefetch {self.index.prefetch} (default, not tuned)")


class EpzeroAuto(Library):
    """epzero.build: every setting chosen from the data and this machine, with M and efConstruction
    fixed to the run's for a fair comparison. The sweep adds the beam width it calibrated for recall
    0.95, so the result shows whether that target holds on the real queries."""

    name = "epzero-auto"

    def __init__(self, dim, args):
        super().__init__(dim, args)
        import epzero

        self.mod = epzero

    def _describe(self):
        p = self.index.plan
        self.params = sorted(set(Library.params) | {p.ef})
        self.note = (f"nav_dim {p.nav_dim}, rerank {p.rerank}, rerank_z {p.rerank_z}, refine {p.refine}, "
                     f"fill_after {p.fill_after}, prefetch {self.index.prefetch}, calibrated ef {p.ef} for recall "
                     f"{p.recall} ({p.measured.get('recall at calibration')} at calibration)")
        if getattr(p, "code_bits", None) is not None:  # engines that can walk on 4-bit codes
            self.note += f", code_bits {p.code_bits} ({p.reasons.get('code_bits')}), half_vectors {p.half_vectors}"
        if getattr(p, "nav_rotate", False):
            self.note += ", nav_rotate True"
        print(f"{self.name:12s} {self.note}")

    def build(self, base):
        self.index = self.mod.build(base, "l2", M=self.args.M, ef_construction=self.args.efc, threads=self.args.threads,
                                    queries=self.calibration_queries())
        self._describe()

    def calibration_queries(self):
        return None

    def save(self, path):
        self.index.save(path)

    def load(self, path, base):
        self.index = self.mod.Index.load(path)
        if self.index.profile["machine"] != self.mod.machine():  # its prefetch setting was timed elsewhere
            sample = np.random.default_rng(0).choice(len(base), min(len(base), 1000), replace=False)
            self.index.tune_prefetch(base[sample], k=self.index.plan.k, ef=self.index.plan.ef)
        self._describe()

    def search(self, q, k, ef):
        return self.index.search(q, k=k, ef=ef, threads=self.args.search_threads)[0]


class EpzeroAutoOod(EpzeroAuto):
    """epzero-auto calibrated on the dataset's sample queries (VIBE's out-of-distribution `learn` set)
    instead of rows of the data: what to do when queries look unlike the data, as text against images."""

    name = "epzero-auto-ood"

    def __init__(self, dim, args):
        if LEARN is None:  # checked here, where an unavailable library is skipped, not mid-run
            raise RuntimeError("this dataset has no sample queries (learn)")
        super().__init__(dim, args)

    def calibration_queries(self):
        return LEARN


class EpzeroAutoOodCheckWalk(EpzeroAutoOod):
    """epzero-auto-ood with check_walk: queries unlike the data (VIBE's sample queries on COCO, text against
    images) walk on the data's principal directions only if a trial on them says it is faster (round 15)."""

    name = "epzero-auto-ood-checkwalk"

    def build(self, base):
        self.index = self.mod.build(base, "l2", M=self.args.M, ef_construction=self.args.efc, threads=self.args.threads,
                                    queries=self.calibration_queries(), check_walk=True)
        self._describe()


class EpzeroAutoDeep(EpzeroAuto):
    """epzero-auto's index, searched re-ranking at least ef candidates (the plan's early stop kept): whether the
    plan's fixed re-rank depth caps recall at wide beams, as on AG News at k = 100 (screen D12)."""

    name = "epzero-auto-deep"
    cache_name = "epzero-auto"

    def search(self, q, k, ef):
        p = self.index.plan
        return self.index.search(q, k=k, ef=ef, rerank=max(p.rerank, ef), threads=self.args.search_threads)[0]


class EpzeroAutoNav90(EpzeroAuto):
    """epzero.build with one setting fixed: a walk on enough principal directions for 90% of the variance,
    at most a third of the dimensions (rounded up to 32), instead of the planner's 80% and a quarter. The
    candidate rule for k = 100 from round 12b, measured on datasets it was not fitted on (round 13)."""

    name = "epzero-auto-nav90"
    target, share, step, sample = 0.90, 3, 32, 100_000

    def directions(self, base):
        rows = np.sort(np.random.default_rng(0).choice(len(base), min(len(base), self.sample), replace=False))
        x = np.asarray(base[rows], dtype=np.float64)
        x -= x.mean(axis=0)
        held = np.cumsum(np.linalg.eigvalsh(x.T @ x)[::-1])
        held /= held[-1]
        needed = int(np.searchsorted(held, self.target)) + 1
        nav = min(-(-needed // self.step) * self.step, max(self.step, self.dim // self.share // self.step * self.step))
        return nav, float(held[nav - 1])

    def build(self, base):
        nav, held = self.directions(base)
        print(f"{self.name:12s} nav_dim {nav}: {held:.3f} of the variance")
        self.index = self.mod.build(base, "l2", M=self.args.M, ef_construction=self.args.efc, threads=self.args.threads,
                                    queries=self.calibration_queries(), nav_dim=nav)
        self._describe()


class EpzeroAutoBits8(EpzeroAuto):
    """epzero.build with 8-bit codes fixed: how it searched before it could choose 4-bit codes."""

    name = "epzero-auto-8bit"
    code_bits = 8

    def build(self, base):
        self.index = self.mod.build(base, "l2", M=self.args.M, ef_construction=self.args.efc, threads=self.args.threads,
                                    queries=self.calibration_queries(), code_bits=self.code_bits)
        self._describe()


class EpzeroAutoBits4(EpzeroAutoBits8):
    """epzero.build with 4-bit codes fixed (the graph built on 8-bit ones, then walked on 4-bit codes with the
    early-stopping re-rank): what the planner's trial weighs against 8 bits, on every dataset."""

    name = "epzero-auto-4bit"
    code_bits = 4


class EpzeroAutoBits4Rot(EpzeroAutoBits8):
    """4-bit codes on principal directions expressed in a random basis of equal variances (nav_rotate):
    the same subspace and graph planner, lower code error. A no-op where the planner chooses no directions."""

    name = "epzero-auto-4bit-rot"
    code_bits = 4

    def build(self, base):
        self.index = self.mod.build(base, "l2", M=self.args.M, ef_construction=self.args.efc, threads=self.args.threads,
                                    queries=self.calibration_queries(), code_bits=self.code_bits, nav_rotate=True)
        self._describe()


class EpzeroAutoBits8Rot(EpzeroAutoBits4Rot):
    name = "epzero-auto-8bit-rot"
    code_bits = 8


class EpzeroAtK8(EpzeroAuto):
    """Round 18's arms: epzero.build calibrated and tried at the run's k (the classes above calibrate at the
    planner's default k = 10 whatever --k is). This one fixes 8-bit codes: the default walk."""

    name = "epzero-k-8bit"
    settings = {"code_bits": 8}

    def build(self, base):
        settings = self.settings_for(base)
        self.index = self.mod.build(base, "l2", M=self.args.M, ef_construction=self.args.efc, threads=self.args.threads,
                                    queries=self.calibration_queries(), k=self.args.k, **settings)
        self._describe()

    def settings_for(self, base):
        return dict(self.settings)

    def _describe(self):
        super()._describe()
        reasons = self.index.plan.reasons
        print(f"{'':12s} nav_dim: {reasons.get('nav_dim')} | code_bits: {reasons.get('code_bits')}")


class EpzeroAtK4(EpzeroAtK8):
    """4-bit codes fixed: since the direction-count trial, the 4-bit and 8-bit rules' counts are timed on a
    sample when they differ, and the faster is built."""

    name = "epzero-k-4bit"
    settings = {"code_bits": 4}


class EpzeroAtK4On8(EpzeroAtK8):
    """4-bit codes on the 8-bit rule's direction count, fixed (no trial): one of the trial's two candidates."""

    name = "epzero-k-4bit-n8"
    rule_bits = 8

    def settings_for(self, base):
        nav = self.mod.plan(base, "l2", code_bits=self.rule_bits).nav_dim
        print(f"{self.name:12s} nav_dim fixed to the {self.rule_bits}-bit rule's {nav}")
        return {"code_bits": 4, "nav_dim": nav}


class EpzeroAtK4On4(EpzeroAtK4On8):
    """4-bit codes on the 4-bit rule's direction count, fixed (no trial): the trial's other candidate."""

    name = "epzero-k-4bit-n4"
    rule_bits = 4


class EpzeroAtKMeasured(EpzeroAtK8):
    """measure_code_bits: 8 bits on the 8-bit rule's count and 4 bits on both counts, timed on a sample when
    the counts differ (otherwise both widths timed on the same graph); the fastest is built."""

    name = "epzero-k-mcb"
    settings = {"measure_code_bits": True}


class EpzeroAutoRefine100(EpzeroAuto):
    """epzero.build with 8-bit codes and the refine pass at width 100 instead of efConstruction (200) on walks
    over principal directions: 27% less build time with recall unchanged on the AG News pilot, against the
    GIST1M measurement that set the full width (round 15)."""

    name = "epzero-auto-refine100"

    def build(self, base):
        self.index = self.mod.build(base, "l2", M=self.args.M, ef_construction=self.args.efc, threads=self.args.threads,
                                    queries=self.calibration_queries(), code_bits=8, refine_ef=100)
        self._describe()


class EpzeroAutoHalf(EpzeroAuto):
    """epzero.build with one setting fixed: the full vectors kept as 16-bit floats (half_vectors), which the
    build and the re-rank read. Half their memory; whether it costs speed or recall at k = 10 and 100 is what
    round 14 measures before the planner may choose it. With 8-bit codes fixed, so that it differs from
    epzero-auto-8bit in the full vectors alone."""

    name = "epzero-auto-half"

    def build(self, base):
        self.index = self.mod.build(base, "l2", M=self.args.M, ef_construction=self.args.efc, threads=self.args.threads,
                                    queries=self.calibration_queries(), half_vectors=True, code_bits=8)
        self._describe()


class Hnswlib(Library):
    name = "hnswlib"

    def __init__(self, dim, args):
        super().__init__(dim, args)
        import hnswlib

        self.mod = hnswlib

    def build(self, base):
        self.index = self.mod.Index(space="l2", dim=self.dim)
        self.index.init_index(max_elements=len(base), M=self.args.M, ef_construction=self.args.efc, random_seed=42)
        self.index.set_num_threads(self.args.threads)
        self.index.add_items(base, np.arange(len(base)))

    def save(self, path):
        self.index.save_index(path)

    def load(self, path, base):
        self.index = self.mod.Index(space="l2", dim=self.dim)
        self.index.load_index(path)

    def search(self, q, k, ef):
        self.index.set_ef(max(ef, k))
        return self.index.knn_query(q, k=k, num_threads=self.args.search_threads)[0]


class FaissHnsw(Library):
    name = "faiss-hnsw"

    def __init__(self, dim, args):
        super().__init__(dim, args)
        import faiss

        self.mod = faiss

    def build(self, base):
        self.mod.omp_set_num_threads(self.args.threads)
        self.index = self.mod.IndexHNSWFlat(self.dim, self.args.M)
        self.index.hnsw.efConstruction = self.args.efc
        self.index.add(base)

    def save(self, path):
        self.mod.write_index(self.index, path)

    def load(self, path, base):
        self.index = self.mod.read_index(path)

    def search(self, q, k, ef):
        self.mod.omp_set_num_threads(1)
        self.index.hnsw.efSearch = max(ef, k)
        return self.index.search(q, k)[1]


class FaissIvfPq(FaissHnsw):
    name = "faiss-ivfpq"
    params = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    param_name = "nprobe"

    def build(self, base):
        self.mod.omp_set_num_threads(self.args.threads)
        nlist = 1 << round(math.log2(4 * math.sqrt(len(base))))
        m = self.dim // 2 if self.dim % 2 == 0 else self.dim
        self.index = self.mod.index_factory(self.dim, f"IVF{nlist},PQ{m}x4fs,RFlat")
        sample = base[np.random.default_rng(0).choice(len(base), min(len(base), 50 * nlist), replace=False)]
        self.index.train(sample)
        self.index.add(base)

    def search(self, q, k, nprobe):
        self.mod.omp_set_num_threads(1)
        ivf = self.mod.extract_index_ivf(self.index)
        ivf.nprobe = nprobe
        self.index.k_factor = 4  # re-rank 4k PQ candidates exactly
        return self.index.search(q, k)[1]


class USearch(Library):
    name = "usearch"

    def __init__(self, dim, args):
        super().__init__(dim, args)
        from usearch.index import Index

        self.cls = Index

    def build(self, base):
        self.index = self.cls(ndim=self.dim, metric="l2sq", dtype="f32", connectivity=self.args.M, expansion_add=self.args.efc)
        self.index.add(np.arange(len(base)), base, threads=self.args.threads, log=False)

    def save(self, path):
        self.index.save(path)

    def load(self, path, base):
        self.index = self.cls(ndim=self.dim, metric="l2sq", dtype="f32", connectivity=self.args.M, expansion_add=self.args.efc)
        self.index.load(path)

    def search(self, q, k, ef):
        self.index.expansion_search = max(ef, k)
        return self.index.search(q, k, threads=self.args.search_threads).keys


class Vsag(Library):
    name = "vsag"
    note = "searches one query per Python call (~1-2 us overhead each)"

    def __init__(self, dim, args):
        super().__init__(dim, args)
        import pyvsag

        self.mod = pyvsag

    def _params(self):
        return json.dumps({
            "dtype": "float32", "metric_type": "l2", "dim": self.dim,
            "index_param": {"base_quantization_type": "sq8", "use_reorder": True, "precise_quantization_type": "fp32",
                            "max_degree": 2 * self.args.M, "ef_construction": self.args.efc,
                            "build_thread_count": self.args.threads},
        })

    def build(self, base):
        self.index = self.mod.Index("hgraph", self._params())
        self.index.build(vectors=base.reshape(-1), ids=np.arange(len(base), dtype=np.int64), num_elements=len(base), dim=self.dim)

    def save(self, path):
        self.index.save(path)

    def load(self, path, base):
        self.index = self.mod.Index("hgraph", self._params())
        self.index.load(path)

    def search(self, q, k, ef):
        params = json.dumps({"hgraph": {"ef_search": max(ef, k)}})
        out = np.full((len(q), k), -1, dtype=np.int64)
        for i, row in enumerate(q):
            result = self.index.knn_search(vector=row, k=k, parameters=params)
            ids = result[0] if isinstance(result, tuple) else result
            out[i, : len(ids)] = ids
        return out


class Glass(Library):
    name = "glass"
    # Its saved graph loses recall when loaded back (measured: never reaches 0.95), so it is rebuilt
    # for the search run; the build time reported is the all-core one from the build run.
    saves = False
    # The graph built on full vectors (Glass's default); SQ8U codes for the walk, refined with the full
    # vectors (as VSAG and epzero-sq8 do). Kept as it was for rounds 2-13.
    build_quant, search_quant, refine_quant = "FP32", "SQ8U", "FP32"

    def __init__(self, dim, args):
        super().__init__(dim, args)
        import glass

        self.mod = glass

    def build(self, base):
        self.mod.set_num_threads(self.args.threads)
        index = self.mod.Index("HNSW", "L2", quant=self.build_quant, R=2 * self.args.M, L=self.args.efc)
        self.graph = index.build(base)
        self._searcher(base)

    def _searcher(self, base):
        self.searcher = self.mod.Searcher(self.graph, base, "L2", self.search_quant, self.refine_quant)
        self.searcher.optimize(1)

    def search(self, q, k, ef):
        self.searcher.set_ef(max(ef, k))
        ids = self.searcher.batch_search(q, k, num_threads=self.args.search_threads)
        ids = ids[0] if isinstance(ids, tuple) else ids  # (ids, distances) in newer versions
        return np.asarray(ids).reshape(len(q), k)


class GlassSq4(Glass):
    """Glass as its README recommends and as its best VIBE results ran: the graph built on SQ8U codes,
    walked on 4-bit codes (SQ4U), refined with 16-bit floats. In VIBE (k = 100) this was 1.4-1.6x Glass's
    8-bit walk on AG News and 1.2-1.3x on ImageNet-CLIP up to recall 0.98 (0.73x at 0.99), and never
    reached recall 0.90 on LAION."""

    name = "glass-sq4"
    build_quant, search_quant, refine_quant = "SQ8U", "SQ4U", "FP16"


COMPARED = (Epzero, EpzeroSq8, Hnswlib, FaissHnsw, FaissIvfPq, USearch, Vsag, Glass, GlassSq4)
class EpzeroSq8Adaptive(EpzeroSq8):
    """SQ8 with per-query effort: a search stops once its best k have held for ef / 3 expansions
    (patience), so ef only caps the hard queries. Not in the default comparison."""

    name = "epzero-sq8-adaptive"
    cache_name = "epzero-sq8"

    def search(self, q, k, ef):
        return self.index.search(q, k=k, ef=ef, threads=self.args.search_threads, patience=max(1, ef // 3))[0]


class EpzeroSq8Avx512(EpzeroSq8):
    """SQ8 forced onto the AVX-512 integer kernel, which Epzero skips on the first AVX-512 Xeons
    (EPZERO_SQ8_KERNEL is read when an index is made, so this copy alone gets it). Not in the
    default comparison."""

    name = "epzero-sq8-avx512"
    cache_name = "epzero-sq8"

    def load(self, path, base):
        os.environ["EPZERO_SQ8_KERNEL"] = "avx512"
        try:
            super().load(path, base)
        finally:
            del os.environ["EPZERO_SQ8_KERNEL"]


LIBRARIES = {cls.name: cls for cls in (*COMPARED, EpzeroAuto, EpzeroAutoOod, EpzeroAutoDeep, EpzeroAutoNav90, EpzeroAutoHalf, EpzeroAutoBits8, EpzeroAutoBits4, EpzeroAutoBits4Rot, EpzeroAutoBits8Rot, EpzeroAtK8, EpzeroAtK4, EpzeroAtK4On8, EpzeroAtK4On4, EpzeroAtKMeasured, EpzeroAutoRefine100, EpzeroAutoOodCheckWalk, EpzeroSq8Default, EpzeroSq8Adaptive, EpzeroSq8Avx512)}


def experiment(name):
    """Epzero SQ8 variants for sweeps, from their names (not in the default comparison):
    epzero-sq8-nav256        walks on 8-bit codes of 256 principal directions
    epzero-sq8-nav256-r50    the same, re-ranking 50 candidates with full vectors
    epzero-sq8-fill          free link slots filled with the closest pruned candidates
    epzero-sq8-fast          built on the codes instead of the full vectors
    epzero-sq8-after         free link slots filled in one pass after the build
    epzero-sq8-refine        a second pass: every node searches the finished graph and reconnects
    epzero-sq8-r300-z3       re-ranks up to 300, stopping early at 3 standard deviations
    epzero-sq8-pf8.2         prefetches 8 neighbours ahead, 2 lines each, instead of tuning (pfall: all)
    epzero-sq8-avx2          the integer kernels without AVX-512 (identical recall expected)
    epzero-sq8-nav128-r100-fast-fill-p3  all of them, with patience = ef / 3
    Variants that differ only in -r or -p share one saved index."""
    match = re.fullmatch(r"epzero-sq8(-avx2)?(?:-nav(\d+))?(?:-r(\d+))?(?:-z(\d+))?(-fast)?(-refine)?(-fill|-after)?(?:-p(\d+))?(?:-pf(\d+|all)\.(\d+))?", name)
    if match is None:
        raise SystemExit(f"unknown library {name}; known: {', '.join(LIBRARIES)}, epzero-sq8[-avx2][-nav<dims>][-r<n>][-z<n>][-fast][-refine][-fill|-after][-p<div>][-pf<depth>.<lines>]")
    avx2, nav, rerank, stop, fast, refine, fill, patience, depth, lines = match.groups()
    index_name = "epzero-sq8" + (f"-nav{nav}" if nav else "") + (fast or "") + (refine or "") + (fill or "")

    class Variant(EpzeroSq8):
        options = {**({"nav_dim": int(nav)} if nav else {}), **({"fast_build": True} if fast else {}), **({"fill_links": True} if fill == "-fill" else {})}
        after_build = fill == "-after"
        refine_build = bool(refine)
        cache_name = index_name

        def load(self, path, base):
            if avx2:
                os.environ["EPZERO_SQ8_KERNEL"] = "avx2"  # read when an index is made
            try:
                super().load(path, base)
            finally:
                os.environ.pop("EPZERO_SQ8_KERNEL", None)

        def search(self, q, k, ef):
            effort = max(1, ef // int(patience)) if patience else 0
            return self.index.search(q, k=k, ef=ef, threads=self.args.search_threads, rerank=int(rerank or 0), patience=effort, rerank_z=float(stop or 0))[0]

        def _tune(self, base):
            if depth is None:
                super()._tune(base)
            else:
                self.index.set_prefetch(None if depth == "all" else int(depth), int(lines))

    Variant.name = name
    return Variant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="an ann-benchmarks .hdf5 file")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", help="directory for built indexes")
    parser.add_argument("--libs", default=",".join(cls.name for cls in COMPARED))
    parser.add_argument("--rebuild", default="", help="comma-separated libraries to rebuild even if cached")
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--efc", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--widths", help="comma-separated beam widths replacing the default sweep (libraries with their own keep it)")
    parser.add_argument("--queries", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--search-threads", type=int, default=1, help="threads per search call (the query set repeats to match)")
    parser.add_argument("--build-only", action="store_true", help="build and cache the indexes, then stop")
    args = parser.parse_args()
    if args.widths:
        Library.params = sorted({int(w) for w in args.widths.split(",")})
    dataset = os.path.splitext(os.path.basename(args.data))[0]
    base, queries, truth, metric = load_dataset(args.data, args.queries)
    n, dim = base.shape
    print(f"{dataset}: {n} x {dim} ({metric}), {len(queries)} queries, M={args.M}, efc={args.efc}, threads={args.threads}")

    libs, builds, skipped, memory = [], {}, {}, {}
    rebuild = set(filter(None, args.rebuild.split(",")))
    for name in args.libs.split(","):
        try:
            lib = (LIBRARIES.get(name) or experiment(name))(dim, args)
        except Exception as error:  # not installed here
            skipped[name] = f"{type(error).__name__}: {error}"
            print(f"{name:12s} skipped: {skipped[name]}")
            continue
        cache_name = getattr(lib, "cache_name", name)  # variants share their library's saved index
        path = os.path.join(args.cache, f"{dataset}-{cache_name}-M{args.M}-efc{args.efc}.idx") if args.cache else None
        cached = path is not None and os.path.exists(path + ".json") and name not in rebuild
        before = rss_mb()
        if cached and lib.saves and os.path.exists(path):
            lib.load(path, base)
            with open(path + ".json") as f:
                builds[name] = json.load(f)["build_seconds"]
            print(f"{name:12s} loaded (built in {builds[name]:.1f} s)")
        else:
            start = time.perf_counter()
            lib.build(base)
            builds[name] = time.perf_counter() - start
            print(f"{name:12s} built in {builds[name]:.1f} s")
            if cached:  # rebuilt only to search: report the build run's time
                with open(path + ".json") as f:
                    builds[name] = json.load(f)["build_seconds"]
            elif path:
                os.makedirs(args.cache, exist_ok=True)
                if lib.saves:
                    lib.save(path)
                with open(path + ".json", "w") as f:
                    json.dump({"build_seconds": builds[name], "threads": args.threads}, f)
        # What the index adds to the process. Approximate when freed memory is reused, or after a build,
        # which leaves garbage; for a clean figure, load one library per process (--libs).
        memory[name] = rss_mb() - before
        libs.append(lib)
    if args.build_only:
        return

    recall = {(lib.name, p): recall_at_k(lib.search(queries, args.k, p), truth, args.k) for lib in libs for p in lib.params}
    samples = {key: [] for key in recall}
    timed = np.tile(queries, (args.search_threads, 1))  # long enough to time on many threads
    for r in range(args.rounds):
        order = libs[r % len(libs):] + libs[: r % len(libs)]
        for i in range(max(len(lib.params) for lib in libs)):
            for lib in order:
                if i >= len(lib.params):
                    continue
                p = lib.params[i]
                start = time.perf_counter()
                lib.search(timed, args.k, p)
                samples[(lib.name, p)].append(len(timed) / (time.perf_counter() - start))
        print(f"round {r + 1}/{args.rounds} done")

    results = {}
    for lib in libs:
        sweep = [{lib.param_name: p, "recall": recall[(lib.name, p)], "qps": statistics.median(samples[(lib.name, p)]),
                  "qps_samples": samples[(lib.name, p)]} for p in lib.params]
        results[lib.name] = {"build_seconds": builds[lib.name], "memory_mb": memory[lib.name], "param": lib.param_name, "sweep": sweep}
        if lib.note:
            results[lib.name]["note"] = lib.note
        best = max((s for s in sweep if s["recall"] >= 0.95), key=lambda s: s["qps"], default=None)
        print(f"{lib.name:12s} build {builds[lib.name]:7.1f} s   QPS at recall>=0.95: "
              f"{best['qps']:9.0f} ({lib.param_name} {best[lib.param_name]})" if best else f"{lib.name:12s} never reaches 0.95")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"dataset": dataset, "n": n, "dim": dim, "metric": metric, "queries": len(queries), "k": args.k,
                   "M": args.M, "ef_construction": args.efc, "build_threads": args.threads, "search_threads": args.search_threads, "rounds": args.rounds,
                   "skipped": skipped, "environment": environment(), "libraries": results}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
