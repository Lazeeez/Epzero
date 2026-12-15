"""Automatic configuration: an index set up for your data and your machine, every choice overridable.

    import epzero

    index = epzero.build(vectors, metric="cosine")         # chooses everything
    labels, distances = index.search(queries, k=10)        # at the effort calibrated for recall 0.95
    print(index.plan)                                      # what it chose, and why

    index = epzero.build(vectors, metric="cosine", nav_dim=0, refine=False)   # override any choice
    plan = epzero.plan(vectors, metric="cosine")           # or look first, edit, then build
    index = epzero.build(vectors, plan=plan.replace(recall=0.99))

Two kinds of choice:
- Data: compression, walking on principal directions, the build passes, the re-rank, and the beam
  width (ef) that reaches the recall target. Decided from the data.
- Machine: the SIMD kernel (picked when the library loads), the prefetch setting (timed on this
  CPU) and the thread count (every core).

The decisions are made in C++ (epzero/auto.h), so every binding shares them, and the result is saved
inside the index file: Index.save / Index.load keep it, and a loaded index re-applies its prefetch
setting only on the same kind of CPU (call tune_prefetch() elsewhere). The rules come from
measurements in docs/performance.md.
"""

import dataclasses
from contextlib import nullcontext

import numpy as np

from ._core import Index, _build_auto, _plan_auto

# Settings the C++ planner decides, which a caller can fix instead.
_DECIDED = ("quantization", "nav_dim", "nav_rotate", "fast_build", "refine", "fill_after", "rerank", "rerank_z", "ef", "prefetch",
            "half_vectors", "extra_backlinks", "code_bits", "measure_nav", "check_walk", "refine_ef",
            "measure_code_bits")


@dataclasses.dataclass(frozen=True)
class Plan:
    """Every setting of an automatically configured index. None means "decide when building"."""

    metric: str = "l2"
    quantization: str = "sq8"
    M: int = 16
    ef_construction: int = 200
    nav_dim: int = 0            # walk on 8-bit codes of this many principal directions (0: off)
    nav_rotate: bool = False    # those directions in a random basis with equal variances (on for 4-bit walks)
    fast_build: bool = True     # build on the 8-bit codes
    refine: bool = True         # a second pass: every node searches the finished graph and reconnects
    refine_ef: int | None = None  # that pass's beam width; None: efConstruction for 8-bit walks on directions, half otherwise
    fill_after: bool = False    # give free link slots to the closest two-hop neighbours
    half_vectors: bool = False  # keep the full vectors as 16-bit floats: half their memory, a little speed and recall
    extra_backlinks: int = 0    # each insertion is also linked from this many nearby nodes it did not choose
    code_bits: int | None = None  # 8 or 4 bits per code; None: 8, or the faster of the two with measure_code_bits
    measure_code_bits: bool = False  # time 8- and 4-bit walks of the same graph, keep the faster (opt-in)
    measure_nav: bool = False   # choose nav_dim by trial indexes on a sample, timed on your queries (opt-in)
    check_walk: bool = False    # with your queries: walk on directions only if faster for them (opt-in)
    rerank: int = 0             # candidates re-scored with full vectors (0: twice k)
    rerank_z: float = 0.0       # stop the re-rank early at this many standard deviations (0: off)
    recall: float = 0.95        # the target the beam width is calibrated for
    k: int = 10
    ef: int | None = None       # None: calibrated for `recall` at `k`
    prefetch: tuple | None = None  # (depth, lines); None: timed on this machine
    threads: int = 0            # 0: every core
    seed: int = 42
    reasons: dict = dataclasses.field(default_factory=dict, compare=False)
    measured: dict = dataclasses.field(default_factory=dict, compare=False)

    def replace(self, **changes):
        """A copy with `changes`; a changed setting is recorded as yours, not the plan's."""
        unknown = set(changes) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise TypeError(f"unknown settings: {', '.join(sorted(unknown))}")
        reasons = {**self.reasons, **{name: "set by you" for name in changes if name not in ("reasons", "measured")}}
        return dataclasses.replace(self, **changes, reasons=reasons)

    def fixed(self):
        """The settings you chose, which building must keep."""
        return {name: getattr(self, name) for name in _DECIDED if self.reasons.get(name) == "set by you"}

    def __str__(self):
        width = max(len(f.name) for f in dataclasses.fields(self))
        lines = []
        for f in dataclasses.fields(self):
            if f.name in ("reasons", "measured"):
                continue
            value = getattr(self, f.name)
            why = self.reasons.get(f.name)
            lines.append(f"{f.name:<{width}}  {value!r:<14}" + (f"  {why}" if why else ""))
        lines += [f"{name:<{width}}  {value!r}" for name, value in self.measured.items()]
        return "\n".join(lines)


def _from_core(params, profile, recall, threads, seed, built):
    """A Plan from the C++ planner's (or a built index's) params and profile."""
    measured = {}
    if built and profile["recall_target"] > 0:
        measured["recall at calibration"] = round(float(profile["recall_measured"]), 4)
    if built and profile["machine"]:
        measured["machine"] = profile["machine"]
    return Plan(metric=params["metric"], quantization=params["quantization"], M=params["M"],
                ef_construction=params["ef_construction"], nav_dim=params["nav_dim"], nav_rotate=params.get("nav_rotate", False),
                fast_build=profile["fast_build"] if built else params["fast_build"],
                refine=profile["refine"], fill_after=profile["fill_after"], half_vectors=params["half_vectors"],
                extra_backlinks=params.get("extra_backlinks", 0),
                code_bits=params.get("code_bits", 8) if built else None,
                rerank=profile["rerank"],
                rerank_z=round(float(profile["rerank_z"]), 4), recall=round(float(profile["recall_target"] or recall), 4),
                k=profile["k"], ef=profile["ef"] or None, prefetch=tuple(profile["prefetch"]) if built else None,
                threads=threads, seed=seed, reasons=dict(profile["notes"]), measured=measured)


def _rows(data):
    data = np.ascontiguousarray(data, dtype=np.float32)
    if data.ndim != 2 or len(data) == 0 or data.shape[1] == 0:
        raise ValueError("data must be a non-empty 2-D array (rows of vectors)")
    return data


def _apply_preset(preset: str, data: np.ndarray, settings: dict) -> dict:
    if preset == "balanced":
        return settings
    out = dict(settings)
    if preset == "fast":
        out.setdefault("refine", False)
        out.setdefault("fill_after", False)
        recall = float(out.get("recall", 0.95))
        if data.shape[1] >= 256 and recall <= 0.96 and "ef" not in out:
            out.setdefault("code_bits", 4)
        return out
    if preset == "streaming":
        out.setdefault("extra_backlinks", 2)
        return out
    if preset == "high_recall":
        out.setdefault("M", 0)
        out.setdefault("recall", 0.98)
        return out
    raise ValueError(f"unknown preset {preset!r}: expected 'balanced', 'fast', 'streaming', or 'high_recall'")


def plan(data, metric="l2", queries=None, *, preset="balanced", **settings):
    """The settings build() would use for `data`, with the reason for each, without building. Pass any
    Plan setting to fix it; ef and prefetch stay None until build() measures them."""
    rows = _rows(data)
    settings = _apply_preset(preset, rows, settings)
    p = Plan(metric=metric).replace(**settings) if settings else Plan(metric=metric)
    core = _plan_auto(rows, p.metric, p.M, p.ef_construction, p.k, p.recall, p.threads, 0, p.seed,
                      queries is not None, p.fixed())
    out = _from_core(core["params"], core["profile"], p.recall, p.threads, p.seed, built=False)
    # The planner records your settings as "set by you"; keep the measured ones you fixed too.
    return dataclasses.replace(out, **{name: getattr(p, name) for name in ("ef", "prefetch", "code_bits", "refine_ef", "measure_nav", "check_walk", "measure_code_bits") if name in p.fixed()})


def build(data, metric="l2", labels=None, plan=None, capacity=None, queries=None, *, preset="balanced", **settings):
    """An index of `data` (rows of vectors) configured for it and for this machine. Any Plan setting
    passed here overrides the automatic choice; `plan` starts from a Plan you made with plan().
    `preset` may be `'balanced'` (default), `'fast'` (skips refine/fill_after for 2-3x faster builds),
    or `'streaming'` (enables `extra_backlinks=2` for arrival-bias protection on incremental growth).
    `capacity` is how many vectors the index can hold (default: the rows of `data`). `labels`
    default to 0..n-1.

    `queries`: a few hundred typical queries, if you have them. The beam width is then calibrated on
    them, which is the most faithful; otherwise on rows of the data held out of the graph until
    calibration is done, which is accurate when your queries look like your data and optimistic
    when they don't (text queries against image vectors, say).

    Returns an epzero.Index whose search() uses the calibrated settings by default; index.plan says
    what was chosen and why. The settings are saved with the index."""
    data = _rows(data)
    settings = _apply_preset(preset, data, settings)
    p = plan if plan is not None else Plan(metric=metric)
    if settings:
        p = p.replace(**settings)
    if queries is not None:
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        if queries.ndim != 2 or queries.shape[1] != data.shape[1] or len(queries) == 0:
            raise ValueError(f"queries must be a non-empty array of shape (n, {data.shape[1]})")
    return _build_auto(data, labels, p.metric, p.M, p.ef_construction, p.k, p.recall, p.threads, capacity or 0, p.seed,
                       queries, p.fixed())


def _index_plan(index):
    return _from_core(index.params, index.profile, 0.95, 0, index.params["seed"], built=True)


def estimate_memory(n, dim, *, metric="l2", quantization="sq8", nav_dim=0, code_bits=8, keep_vectors=True,
                    half_vectors=False, M=16, capacity=None, gpu_rerank="fp16") -> dict:
    """Bytes an index of `n` vectors of `dim` floats needs, by component, before you build it.

    The per-slot cost is measured on the engine's own record layout (two small probe indexes with the same
    settings), so it stays exact as the layout changes; the upper-layer links (1/(M-1) of the nodes on
    average) and the label map are added per vector. `capacity` (default n) is the slots reserved.

    Returns index_bytes (steady state, at capacity), per_vector_bytes, build_peak_bytes (the index plus your
    float32 input array, which build() reads), compaction_peak_bytes (compact() holds the old and the new
    graph), and gpu_bytes for GpuHnswIndex with 8-bit traversal codes plus `gpu_rerank` vectors ("fp16",
    "fp32" or "none") and its layer-0 links. Allocator overhead and query workspaces are not included.
    """
    n, dim, M = int(n), int(dim), int(M)
    if n < 0 or dim < 1 or M < 2:
        raise ValueError("need n >= 0, dim >= 1 and M >= 2")
    capacity = max(int(capacity or n), n, 1)
    rerank = {"fp16": 2, "fp32": 4, "none": 0}
    if gpu_rerank not in rerank:
        raise ValueError("gpu_rerank must be 'fp16', 'fp32' or 'none'")

    def probe(slots: int) -> int:
        return int(Index(dim=dim, metric=metric, max_elements=slots, M=M, quantization=quantization,
                         keep_vectors=keep_vectors, nav_dim=nav_dim, half_vectors=half_vectors,
                         code_bits=code_bits).memory_bytes)

    small, large = probe(1024), probe(2048)
    per_slot = (large - small) / 1024
    fixed = small - 1024 * per_slot
    upper_links = n / (M - 1) * (1 + M) * 4  # links on layers above 0, ids of 4 bytes
    label_map = n * (8 + 4 + 16)               # label -> node id hash entries
    nav_basis = int(nav_dim) * dim * 4
    index_bytes = int(fixed + per_slot * capacity + upper_links + label_map + nav_basis)
    return {
        "index_bytes": index_bytes,
        "per_vector_bytes": float(per_slot + (upper_links + label_map) / max(n, 1)),
        "capacity": capacity,
        "build_peak_bytes": index_bytes + n * dim * 4,
        "compaction_peak_bytes": 2 * index_bytes,
        "gpu_bytes": int(n * (dim * (1 + rerank[gpu_rerank]) + 2 * M * 4)),
    }


def auto_maintain(
    target,
    *,
    queries=None,
    threads: int = 0,
    tombstone_ratio: float = 0.15,
    growth_threshold: float = 0.25,
    nav_drop_threshold: float = 0.05,
    code_error_threshold: float = 0.12,
    shrink_capacity: bool = False,
    dry_run: bool = False,
    max_refine_nodes: int = 0,
    max_compaction_bytes: int | None = None,
    repair_mode: str = "refine",
) -> dict:
    """Zero-knob closed-loop maintenance for an Index, Database, or Collection.

    Inspects `health()` and runs only the needed recovery passes in order:
    1) tombstone compaction (`compact`),
    2) principal-direction refit (`retrain_nav`) or code refit (`requantize`),
    3) arrival-bias link repair (`repair_mode="refine"` runs `refine_growth`;
       `repair_mode="degree_aware"` runs zero-memory degree-aware bounded `repair_tail`), and
    4) optional query-distribution recalibration (`recalibrate`) when `queries` are given.

    Returns `{"actions": [...], "health_before": ..., "health_after": ..., "index": ...}`.
    `dry_run=True` changes nothing and returns `{"actions": [], "planned": [...], ...}`: each planned pass
    with its size (tombstones to compact, tail nodes to refine), judged on the current state, so that the
    passes that take the graph's exclusive lock can be scheduled.
    `refined_nodes` counts nodes visited by link refinement, including older neighbors.
    Snapshots preserve progress. A positive max_refine_nodes limits tail slots per
    pass and skips the extra sweep of older neighbors. Zero means unrestricted.
    max_compaction_bytes defers the entire plan if compaction would require a
    second copy larger than this estimate. This is not a peak RSS limit. For standalone `Index`,
    `compact()` returns a fresh copy stored under `"index"`.
    """
    is_collection = hasattr(target, "index") and hasattr(target, "_labels")
    with target._lock if is_collection else nullcontext():
        if is_collection:
            target._check_open()
        return _maintain(target.index if is_collection else target, target if is_collection else None,
                         queries, threads, tombstone_ratio, growth_threshold, nav_drop_threshold,
                         code_error_threshold, shrink_capacity, dry_run, max_refine_nodes, max_compaction_bytes,
                         repair_mode)


def _refit_plan(idx, health, shifted, has_queries, nav_drop_threshold, code_error_threshold):
    params = getattr(idx, "params", {})
    params = params if isinstance(params, dict) else {}
    quant, keep = params.get("quantization"), params.get("keep_vectors", True)
    built, now = float(health.get("nav_variance_built", 0)), float(health.get("nav_variance_now", 0))
    dropped = built > 0 and built - now >= nav_drop_threshold
    error = float(health.get("code_error", 0))
    if keep and quant == "sq8":
        if dropped and int(params.get("nav_dim", 0)) > 0 and hasattr(idx, "retrain_nav"):
            return [{"action": "retrained_nav", "variance_built": built, "variance_now": now}]
        if error >= code_error_threshold and hasattr(idx, "requantize"):
            return [{"action": "requantized", "code_error": error}]
    return []


def _plan_maintenance(idx, health, shifted, has_queries, tombstone_ratio, growth_threshold, nav_drop_threshold,
                      code_error_threshold, repair_mode="refine"):
    """The passes _maintain would run on the current state, with their sizes."""
    planned = []
    live = int(health.get("live", len(idx)))
    deleted = int(health.get("deleted", getattr(idx, "deleted_count", 0)))
    if deleted > 0 and deleted / max(live + deleted, 1) >= tombstone_ratio and hasattr(idx, "compact"):
        planned.append({"action": "compacted", "tombstones": deleted})
    planned.extend(_refit_plan(idx, health, shifted, has_queries, nav_drop_threshold, code_error_threshold))
    tail = int(idx._growth_tail(growth_threshold)) if hasattr(idx, "_growth_tail") else 0
    if repair_mode == "degree_aware" and hasattr(idx, "repair_tail"):
        starved = (float(health.get("tail_indeg_ratio", 1.0)) < 0.65
                   and float(health.get("low_indeg_frac", 0.0)) >= 0.02)
        if tail or starved:
            planned.append({"action": "repaired_tail", "tail_nodes": tail or max(1, int(round(live * 0.10)))})
    elif tail:
        planned.append({"action": "refined_links", "tail_nodes": tail})
    if has_queries and hasattr(idx, "recalibrate") and (shifted or planned or health.get("growth", 0) >= 1):
        planned.append({"action": "recalibrated"})
    return planned


def _maintain(idx, collection, queries, threads, tombstone_ratio, growth_threshold, nav_drop_threshold,
              code_error_threshold, shrink_capacity, dry_run, max_refine_nodes, max_compaction_bytes,
              repair_mode="refine"):
    if repair_mode not in ("refine", "degree_aware"):
        raise ValueError("repair_mode must be 'refine' or 'degree_aware'")
    for name, limit in (("max_refine_nodes", max_refine_nodes),
                        ("max_compaction_bytes", 0 if max_compaction_bytes is None else max_compaction_bytes)):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= np.iinfo(np.uintp).max:
            raise ValueError(f"{name} must be a non-negative integer that fits size_t")
    for name, value in (("tombstone_ratio", tombstone_ratio), ("nav_drop_threshold", nav_drop_threshold),
                        ("code_error_threshold", code_error_threshold)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    actions: list[str] = []
    if not np.isfinite(growth_threshold) or growth_threshold < 0:
        raise ValueError("growth_threshold must be finite and non-negative")

    q_arr = None
    shifted = False
    if queries is not None:
        q_arr = np.ascontiguousarray(queries, dtype=np.float32)
        if q_arr.ndim != 2 or q_arr.shape[1] != idx.dim or len(q_arr) == 0 or not np.isfinite(q_arr).all():
            raise ValueError(f"queries must be finite with non-empty shape (n, {idx.dim})")
        if hasattr(idx, "check_queries"):
            shifted = bool(idx.check_queries(q_arr, threads=threads).get("shifted", False))

    health_before = idx.health(threads=threads) if hasattr(idx, "health") else {}
    planned = _plan_maintenance(idx, health_before, shifted, q_arr is not None, tombstone_ratio, growth_threshold,
                                nav_drop_threshold, code_error_threshold, repair_mode=repair_mode)
    deferred = []
    for step in planned:
        if step["action"] == "compacted":
            estimate = int(idx.memory_bytes)
            step["estimated_copy_bytes"] = estimate
            if max_compaction_bytes is not None and estimate > max_compaction_bytes:
                deferred.append("max_compaction_bytes")
        elif step["action"] in ("refined_links", "repaired_tail") and max_refine_nodes:
            step["slot_limit"] = min(max_refine_nodes, step["tail_nodes"])
    if dry_run or deferred:
        return {"actions": [], "planned": planned, "deferred": deferred, "refined_nodes": 0,
                "health_before": health_before, "health_after": health_before, "index": idx}
    live = int(health_before.get("live", len(idx)))
    deleted = int(health_before.get("deleted", getattr(idx, "deleted_count", 0)))
    total_slots = max(live + deleted, 1)

    # 1) Tombstone compaction
    if deleted > 0 and (deleted / total_slots) >= tombstone_ratio and hasattr(idx, "compact"):
        if collection is not None:
            collection.compact(threads=threads or 1, shrink_capacity=shrink_capacity)
            idx = collection.index
        else:
            compacted = idx.compact(threads=threads, shrink_capacity=shrink_capacity)
            if isinstance(compacted, Index):
                idx = compacted
        actions.append("compacted")

    # Compaction can change the drift measurements. Recheck before refitting.
    health = idx.health(threads=threads) if "compacted" in actions else health_before
    for step in _refit_plan(idx, health, shifted, q_arr is not None, nav_drop_threshold, code_error_threshold):
        action = step["action"]
        if action == "retrained_nav":
            idx.retrain_nav(threads=threads)
        elif action == "requantized":
            idx.requantize(refine=False, threads=threads)
        actions.append(action)

    # 3) Arrival-bias / growth tail repair
    repair_report = None
    if repair_mode == "degree_aware" and hasattr(idx, "repair_tail"):
        tail = int(idx._growth_tail(growth_threshold)) if hasattr(idx, "_growth_tail") else 0
        starved = (float(health.get("tail_indeg_ratio", 1.0)) < 0.65
                   and float(health.get("low_indeg_frac", 0.0)) >= 0.02)
        refined_nodes = 0
        if tail or starved:
            budget_nodes = (min(max_refine_nodes, tail) if max_refine_nodes else tail) if tail else max_refine_nodes
            repair_report = idx.repair_tail(
                budget_frac=0.10,
                scope="recent_indeg",
                budget_nodes=budget_nodes,
                threads=threads,
            )
            refined_nodes = int(repair_report.get("targets_repaired", 0))
            if refined_nodes:
                actions.append("repaired_tail")
    else:
        refined_nodes = idx._refine_growth(growth_threshold, threads, max_refine_nodes)
        if refined_nodes:
            actions.append("refined_links")

    # 4) Query shift / recalibration
    if q_arr is not None and hasattr(idx, "recalibrate") and (shifted or actions or health_before.get("growth", 0) >= 1):
        idx.recalibrate(q_arr, threads=threads)
        actions.append("recalibrated")

    health_after = idx.health(threads=threads) if hasattr(idx, "health") else {}
    out = {
        "actions": actions,
        "refined_nodes": refined_nodes,
        "remaining_tail": idx._growth_tail(growth_threshold),
        "deferred": [],
        "health_before": health_before,
        "health_after": health_after,
        "index": idx,
    }
    if repair_report is not None:
        out["repair_report"] = repair_report
    return out


Index.plan = property(_index_plan, doc="How this index is configured, and why: an epzero.Plan (saved with it).")
