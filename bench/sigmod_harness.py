#!/usr/bin/env python3
"""Unified SIGMOD reproducible benchmark, ablation, and LaTeX/CSV report harness (Epzero OSS).

Usage:
    python bench/sigmod_harness.py list
    python bench/sigmod_harness.py run --suite all --out bench/results/sigmod_oss --dry-run
    python bench/sigmod_harness.py run --suite arrival_bias --dataset data/sift-128-euclidean.hdf5 --out bench/results/sigmod_oss
    python bench/sigmod_harness.py report --in bench/results/sigmod_oss --out bench/results/sigmod_oss/tables
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np


def _git_sha(root: Path) -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _env_meta() -> dict[str, Any]:
    import epzero

    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "edition": "oss",
        "epzero_version": getattr(epzero, "__version__", "dev"),
        "simd": epzero.simd_level(),
        "machine": epzero.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "git_sha": _git_sha(Path(__file__).resolve().parent.parent),
    }


def _load_dataset(spec: str, seed: int, n: int, dim: int, n_queries: int) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Loads an HDF5 ANN-Benchmarks/VIBE dataset or generates a deterministic synthetic benchmark."""
    if spec == "synthetic":
        rng = np.random.default_rng(seed)
        latent = max(8, min(32, dim // 4))
        basis = rng.standard_normal((latent, dim), dtype=np.float32)
        centers = rng.standard_normal((32, latent), dtype=np.float32) * 3.0
        cid = rng.integers(0, 32, size=n)
        base = centers[cid] @ basis + rng.standard_normal((n, dim), dtype=np.float32) * 0.25
        qcid = rng.integers(0, 32, size=n_queries)
        queries = centers[qcid] @ basis + rng.standard_normal((n_queries, dim), dtype=np.float32) * 0.25
        return np.ascontiguousarray(base, np.float32), np.ascontiguousarray(queries, np.float32), "l2", f"synthetic_{n}x{dim}"

    import h5py

    path = Path(spec)
    with h5py.File(path, "r") as f:
        train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        dist = str(f.attrs.get("distance", "euclidean")).lower()
    metric = "cosine" if dist in ("angular", "cosine") else ("ip" if dist in ("dot", "ip") else "l2")
    return train, test, metric, path.stem


def _exact_topk(base: np.ndarray, queries: np.ndarray, k: int, metric: str) -> np.ndarray:
    b = base.astype(np.float32, copy=False)
    q = queries.astype(np.float32, copy=False)
    if metric == "cosine":
        b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        sims = q @ b.T
        idx = np.argpartition(-sims, kth=min(k, b.shape[0] - 1), axis=1)[:, :k]
        return idx
    if metric == "ip":
        sims = q @ b.T
        return np.argpartition(-sims, kth=min(k, b.shape[0] - 1), axis=1)[:, :k]
    b2 = np.sum(b * b, axis=1)[None, :]
    q2 = np.sum(q * q, axis=1)[:, None]
    dists = q2 + b2 - 2.0 * (q @ b.T)
    return np.argpartition(dists, kth=min(k, b.shape[0] - 1), axis=1)[:, :k]


def _recall_at_k(got: np.ndarray, truth: np.ndarray) -> float:
    hits = 0
    for g, t in zip(got, truth):
        hits += len(set(int(x) for x in g if x >= 0).intersection(int(x) for x in t))
    return hits / max(1, truth.size)


def suite_arrival_bias(base: np.ndarray, queries: np.ndarray, metric: str, k: int, threads: int, seed: int) -> list[dict[str, Any]]:
    """Measures head-vs-tail (early vs late arrival) recall disparity across standard, streaming preset, and refine_links."""
    import epzero

    n, dim = base.shape
    n_eval = min(len(queries), 400)
    truth = _exact_topk(base, queries[:n_eval], k, metric)
    early_cutoff = n // 4
    late_cutoff = (3 * n) // 4

    rows: list[dict[str, Any]] = []
    configs = [
        ("standard_m16", {"M": 16, "extra_backlinks": 0, "refine": False}),
        ("streaming_backlinks2", {"M": 16, "extra_backlinks": 2, "refine": False}),
        ("streaming_backlinks4", {"M": 16, "extra_backlinks": 4, "refine": False}),
        ("standard_plus_refine_tail", {"M": 16, "extra_backlinks": 0, "refine": True}),
    ]
    for name, cfg in configs:
        t0 = time.perf_counter()
        idx = epzero.Index(
            dim=dim,
            metric=metric,
            max_elements=n,
            M=cfg["M"],
            ef_construction=128,
            seed=seed,
            extra_backlinks=cfg["extra_backlinks"],
        )
        # Incremental arrival in 4 epochs.
        chunk = max(1, n // 4)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            idx.add(base[s:e], labels=np.arange(s, e, dtype=np.uint64), threads=threads)
        if cfg["refine"]:
            idx.refine_links(threads=threads, ef=128, first=late_cutoff, around=True)
        build_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        labels, _ = idx.search(queries[:n_eval], k=k, ef=64, threads=1)
        qps = n_eval / max(time.perf_counter() - t1, 1e-9)

        early_hits = early_tot = late_hits = late_tot = 0
        for g, t in zip(labels, truth):
            gset = set(int(x) for x in g if x >= 0)
            for lbl in t:
                il = int(lbl)
                if il < early_cutoff:
                    early_tot += 1
                    early_hits += int(il in gset)
                elif il >= late_cutoff:
                    late_tot += 1
                    late_hits += int(il in gset)
        early_rec = early_hits / max(1, early_tot)
        late_rec = late_hits / max(1, late_tot)
        rows.append(
            {
                "suite": "arrival_bias",
                "method": name,
                "recall": round(_recall_at_k(labels, truth), 5),
                "early_recall": round(early_rec, 5),
                "late_recall": round(late_rec, 5),
                "disparity_gap": round(early_rec - late_rec, 5),
                "qps_1t": round(qps, 1),
                "build_s": round(build_s, 3),
                "memory_mb": round(idx.memory_bytes / (1024 * 1024), 2),
            }
        )
    return rows


def suite_presets(base: np.ndarray, queries: np.ndarray, metric: str, k: int, threads: int, seed: int) -> list[dict[str, Any]]:
    """Compares BuildPreset balanced, fast, streaming, and high_recall on build time, recall, QPS, and RAM."""
    import epzero

    n_eval = min(len(queries), 400)
    truth = _exact_topk(base, queries[:n_eval], k, metric)
    rows: list[dict[str, Any]] = []
    for preset in ("balanced", "fast", "streaming", "high_recall"):
        t0 = time.perf_counter()
        idx = epzero.build(base, metric=metric, preset=preset, k=k, threads=threads, seed=seed)
        build_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        labels, _ = idx.search(queries[:n_eval], k=k, threads=1)
        qps = n_eval / max(time.perf_counter() - t1, 1e-9)
        rows.append(
            {
                "suite": "presets",
                "method": f"preset={preset}",
                "recall": round(_recall_at_k(labels, truth), 5),
                "qps_1t": round(qps, 1),
                "build_s": round(build_s, 3),
                "memory_mb": round(idx.memory_bytes / (1024 * 1024), 2),
                "M": idx.params["M"],
                "code_bits": idx.params["code_bits"],
                "nav_dim": idx.params["nav_dim"],
                "ef": idx.profile["ef"],
            }
        )
    return rows


def suite_shift_fallback(seed: int, threads: int) -> list[dict[str, Any]]:
    """Evaluates zero-sample online distribution-shift fallback on orthogonal subspace queries."""
    import epzero

    rng = np.random.default_rng(seed)
    n, dim, k = 2000, 128, 10
    ca = rng.standard_normal((20, 24), dtype=np.float32) * 3.0
    cb = rng.standard_normal((20, 32), dtype=np.float32) * 4.0
    sub_a = np.zeros((n, dim), dtype=np.float32)
    sub_b = np.zeros((n, dim), dtype=np.float32)
    for i in range(n):
        c = i % 20
        sub_a[i, :24] = ca[c] + rng.standard_normal(24).astype(np.float32) * 0.35
        sub_a[i, 24:] = rng.standard_normal(dim - 24).astype(np.float32) * 0.03
        sub_b[i, 32:64] = cb[c] + rng.standard_normal(32).astype(np.float32) * 0.35
        sub_b[i, :32] = rng.standard_normal(32).astype(np.float32) * 0.03
        sub_b[i, 64:] = rng.standard_normal(dim - 64).astype(np.float32) * 0.03

    corpus = np.vstack([sub_a, sub_b])
    idx = epzero.Index(
        dim=dim,
        metric="l2",
        max_elements=len(corpus),
        M=16,
        ef_construction=100,
        quantization="sq8",
        keep_vectors=True,
        nav_dim=32,
        nav_rotate=True,
        seed=seed,
    )
    idx.train(sub_a, threads=threads)
    idx.add(corpus, labels=np.arange(len(corpus), dtype=np.uint64), threads=threads)

    q_id = sub_a[:100]
    q_ood = sub_b[:100]
    truth_id = _exact_topk(corpus, q_id, k, "l2")
    truth_ood = _exact_topk(corpus, q_ood, k, "l2")

    rows: list[dict[str, Any]] = []
    for tag, qset, truth, fallback in [
        ("in_distribution", q_id, truth_id, True),
        ("orthogonal_ood_no_fallback", q_ood, truth_ood, False),
        ("orthogonal_ood_auto_fallback", q_ood, truth_ood, True),
    ]:
        t0 = time.perf_counter()
        got, _, st = idx.search_stats(qset, k=k, ef=80, rerank=40, threads=1, auto_shift_fallback=fallback)
        qps = len(qset) / max(time.perf_counter() - t0, 1e-9)
        rows.append(
            {
                "suite": "shift_fallback",
                "method": tag,
                "recall": round(_recall_at_k(got, truth), 5),
                "shift_fallbacks": int(st["shift_fallbacks"]),
                "shift_fallback_rate": round(float(st["shift_fallback_rate"]), 4),
                "qps_1t": round(qps, 1),
                "build_s": 0.0,
                "memory_mb": round(idx.memory_bytes / (1024 * 1024), 2),
            }
        )
    return rows


def suite_gpu_hnsw(base: np.ndarray, queries: np.ndarray, metric: str, k: int, threads: int, seed: int) -> list[dict[str, Any]]:
    """Compares GPU HNSW FP32, FP16, SQ8 (4x VRAM), and SQ8 + on-GPU FP16/FP32 exact rerank."""
    import epzero

    if not epzero.gpu_available():
        return []

    n_eval = min(len(queries), 400)
    truth = _exact_topk(base, queries[:n_eval], k, metric)
    cpu = epzero.Index(dim=base.shape[1], metric=metric, max_elements=len(base), M=16, ef_construction=128, seed=seed)
    cpu.add(base, labels=np.arange(len(base), dtype=np.uint64), threads=threads)

    rows: list[dict[str, Any]] = []
    for name, use_fp16, use_sq8, rerank_on_gpu in [
        ("gpu_hnsw_fp32", False, False, False),
        ("gpu_hnsw_fp16", True, False, False),
        ("gpu_hnsw_sq8", False, True, False),
        ("gpu_hnsw_sq8_rerank_fp16", True, True, True),
        ("gpu_hnsw_sq8_rerank_fp32", False, True, True),
    ]:
        t0 = time.perf_counter()
        g = cpu.to_gpu(use_fp16=use_fp16, use_sq8=use_sq8, rerank_on_gpu=rerank_on_gpu)
        build_s = time.perf_counter() - t0
        # Warmup
        g.search(queries[: min(16, n_eval)], k=k, ef=64)
        t1 = time.perf_counter()
        labels, _ = g.search(queries[:n_eval], k=k, ef=64)
        qps = n_eval / max(time.perf_counter() - t1, 1e-9)
        rows.append(
            {
                "suite": "gpu_hnsw",
                "method": name,
                "recall": round(_recall_at_k(labels, truth), 5),
                "qps_1t": round(qps, 1),
                "build_s": round(build_s, 3),
                "memory_mb": round(g.vram_bytes / (1024 * 1024), 2),
                "vram_mb": round(g.vram_bytes / (1024 * 1024), 2),
            }
        )
    return rows


def suite_group_commit(seed: int) -> list[dict[str, Any]]:
    """Measures concurrent durable SyncMode::Always write throughput with WAL group-commit."""
    import concurrent.futures
    import epzero

    rng = np.random.default_rng(seed)
    dim = 64
    rows: list[dict[str, Any]] = []
    for n_threads in (1, 4, 8):
        with tempfile.TemporaryDirectory() as tmp:
            db = epzero.Database.open(tmp, dim=dim, metric="l2", max_elements=4096, sync="always", auto_grow=True)
            per_thread = 25
            vecs = rng.standard_normal((n_threads * per_thread, dim), dtype=np.float32)

            def worker(t: int) -> None:
                base_id = t * per_thread
                for j in range(per_thread):
                    db.upsert(vecs[base_id + j : base_id + j + 1], labels=[base_id + j])

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
                for f in [pool.submit(worker, t) for t in range(n_threads)]:
                    f.result()
            elapsed = max(time.perf_counter() - t0, 1e-9)
            total = n_threads * per_thread
            rows.append(
                {
                    "suite": "group_commit",
                    "method": f"threads={n_threads}",
                    "recall": 1.0,
                    "qps_1t": round(total / elapsed, 1),
                    "build_s": round(elapsed, 3),
                    "memory_mb": round(db.memory_bytes / (1024 * 1024), 2),
                }
            )
    return rows


SUITES = ("arrival_bias", "presets", "shift_fallback", "group_commit", "gpu_hnsw")


def generate_report(in_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for path in sorted(in_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("rows", []):
            row_copy = dict(row)
            row_copy.setdefault("dataset", payload.get("dataset", path.stem))
            records.append(row_copy)

    if not records:
        print(f"No JSON result files found in {in_dir}")
        return

    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_suite.setdefault(str(r["suite"]), []).append(r)

    md_lines = ["# Epzero SIGMOD Benchmark Summary\n"]
    tex_lines = ["% Auto-generated by bench/sigmod_harness.py\n"]

    for suite, srows in sorted(by_suite.items()):
        cols = ["dataset", "method", "recall", "qps_1t", "build_s", "memory_mb"]
        extra = [
            c
            for c in ("early_recall", "late_recall", "disparity_gap", "shift_fallback_rate", "vram_mb", "M", "code_bits", "nav_dim")
            if any(c in r for r in srows)
        ]
        all_cols = cols + extra

        # CSV
        csv_path = out_dir / f"{suite}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(srows)

        # Markdown
        md_lines.append(f"## Suite: `{suite}`\n")
        md_lines.append("| " + " | ".join(all_cols) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(all_cols)) + " |")
        for r in srows:
            md_lines.append("| " + " | ".join(str(r.get(c, "")) for c in all_cols) + " |")
        md_lines.append("")

        # LaTeX booktabs table
        tex_cols = ["dataset", "method", "recall", "qps_1t", "build_s", "memory_mb"]
        suite_tex = suite.replace("_", r"\_")
        tex_lines.append(f"% Table: {suite}")
        tex_lines.append("\\begin{table}[t]")
        tex_lines.append("\\centering")
        tex_lines.append(f"\\caption{{Epzero OSS results for \\texttt{{{suite_tex}}}}}")
        tex_lines.append("\\begin{tabular}{llrrrr}")
        tex_lines.append("\\toprule")
        tex_lines.append("Dataset & Method & Recall@k & QPS (1T) & Build (s) & RAM (MB) \\\\")
        tex_lines.append("\\midrule")
        for r in srows:
            ds = str(r.get("dataset", "")).replace("_", r"\_")
            m = str(r.get("method", "")).replace("_", r"\_")
            tex_lines.append(
                f"{ds} & {m} & {r.get('recall', 0):.4f} & {r.get('qps_1t', 0):.1f} & {r.get('build_s', 0):.2f} & {r.get('memory_mb', 0):.1f} \\\\"
            )
        tex_lines.append("\\bottomrule")
        tex_lines.append("\\end{tabular}")
        tex_lines.append("\\end{table}\n")

    (out_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    (out_dir / "tables.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"Wrote reports to {out_dir} ({len(by_suite)} suites, {len(records)} rows)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Epzero SIGMOD reproducible experiment & table harness.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List available benchmark suites.")

    p_run = sub.add_parser("run", help="Run one or all experiment suites and write JSON results.")
    p_run.add_argument("--suite", default="all", choices=("all",) + SUITES)
    p_run.add_argument("--dataset", default="synthetic", help="'synthetic' or path to HDF5 file")
    p_run.add_argument("--out", required=True, help="Output directory for JSON results")
    p_run.add_argument("--n", type=int, default=4000, help="Synthetic dataset row count")
    p_run.add_argument("--dim", type=int, default=128, help="Synthetic dataset dimensionality")
    p_run.add_argument("--queries", type=int, default=200, help="Synthetic query count")
    p_run.add_argument("--k", type=int, default=10)
    p_run.add_argument("--threads", type=int, default=0)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--dry-run", action="store_true", help="Print execution plan without running benchmarks")

    p_rep = sub.add_parser("report", help="Generate CSV, Markdown, and LaTeX tables from JSON results.")
    p_rep.add_argument("--in", dest="in_dir", required=True)
    p_rep.add_argument("--out", dest="out_dir", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "list":
        print("Available OSS suites:", ", ".join(SUITES))
        return 0
    if args.cmd == "report":
        generate_report(Path(args.in_dir), Path(args.out_dir))
        return 0

    selected = list(SUITES) if args.suite == "all" else [args.suite]
    if args.dry_run:
        plan = {
            "edition": "oss",
            "suites": selected,
            "dataset": args.dataset,
            "k": args.k,
            "threads": args.threads,
            "seed": args.seed,
            "out": args.out,
        }
        print(json.dumps(plan, indent=2))
        return 0

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _env_meta()
    base, queries, metric, ds_name = _load_dataset(args.dataset, args.seed, args.n, args.dim, args.queries)
    for suite in selected:
        if suite == "arrival_bias":
            rows = suite_arrival_bias(base, queries, metric, args.k, args.threads, args.seed)
        elif suite == "presets":
            rows = suite_presets(base, queries, metric, args.k, args.threads, args.seed)
        elif suite == "shift_fallback":
            rows = suite_shift_fallback(args.seed, args.threads)
        elif suite == "group_commit":
            rows = suite_group_commit(args.seed)
        elif suite == "gpu_hnsw":
            rows = suite_gpu_hnsw(base, queries, metric, args.k, args.threads, args.seed)
        else:
            raise ValueError(f"unknown suite {suite}")
        out_path = out_dir / f"{ds_name}_{suite}.json"
        out_path.write_text(
            json.dumps({"meta": meta, "dataset": ds_name, "metric": metric, "suite": suite, "rows": rows}, indent=2),
            encoding="utf-8",
        )
        print(f"[{suite}] wrote {len(rows)} rows -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
