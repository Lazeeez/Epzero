"""Build, verify, repartition and recover a disk-backed sharded snapshot."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import ShardedIndex


def main(argv=None):
    parser = argparse.ArgumentParser(prog="epzero-shards", description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    build = cmds.add_parser("build")
    build.add_argument("folder")
    build.add_argument("vectors", help="path to a 2-D NumPy .npy matrix")
    build.add_argument("--rows-per-shard", type=int, default=1_000_000)
    build.add_argument("--budget-mib", type=int)
    build.add_argument("--threads", type=int, default=1)
    build.add_argument("--metric", default="l2", choices=["l2", "cosine", "ip"])
    build.add_argument("--quantization", default="none")
    build.add_argument("--mapped", action="store_true")
    for name in ("verify", "repartition", "activate", "calibrate"):
        sub = cmds.add_parser(name)
        sub.add_argument("folder")
        if name == "verify":
            sub.add_argument("--generation")
        if name == "activate":
            sub.add_argument("generation")
            sub.add_argument("--expected-generation", required=True)
        if name == "repartition":
            sub.add_argument("--rows-per-shard", type=int, required=True)
            sub.add_argument("--threads", type=int, default=1)
        if name == "calibrate":
            sub.add_argument("queries", help="a small representative .npy query matrix")
            sub.add_argument("--target", type=float, default=0.95)
            sub.add_argument("--k", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            data = np.load(args.vectors, mmap_mode="r", allow_pickle=False)
            budget = args.budget_mib * 1024**2 if args.budget_mib is not None else None
            idx = ShardedIndex.build(args.folder, data, rows_per_shard=args.rows_per_shard,
                                     memory_bytes=budget, mapped=args.mapped, metric=args.metric,
                                     threads=args.threads, quantization=args.quantization)
        else:
            idx = ShardedIndex.open(args.folder, generation=getattr(args, "generation", None))
            if args.command == "repartition":
                idx = idx.repartition(args.rows_per_shard, threads=args.threads)
            elif args.command == "activate":
                idx.activate(expected_generation=args.expected_generation)
            elif args.command == "calibrate":
                queries = np.load(args.queries, allow_pickle=False)
                report = idx.calibrate(queries, k=args.k, target=args.target)
                print(json.dumps({"generation": idx.generation, **report}))
                return 0
        print(json.dumps(idx.verify()))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"epzero-shards: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
