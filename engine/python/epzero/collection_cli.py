"""Local collection lifecycle for documents with caller-supplied embeddings.

Input JSONL rows: {"id": "document-id", "vector": [0.1, 0.2], "text": "optional text"}.
This command does not generate embeddings. Updates coordinate across cooperating CLI processes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from . import ir, snapshots


def read_documents(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError(f"line {number}: need a nonempty string id")
            if not isinstance(row.get("vector"), list) or not row["vector"]:
                raise ValueError(f"line {number}: need a nonempty vector array")
            if any(type(v) not in (int, float) for v in row["vector"]):
                raise ValueError(f"line {number}: vector elements must be numbers")
            if "text" in row and not isinstance(row["text"], str):
                raise ValueError(f"line {number}: text must be a string")
            if "text" in row:
                row["text"].encode("utf-8")
            rows.append(row)
    if not rows:
        raise ValueError("input contains no documents")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("document ids must be unique within the input")
    if any(("text" in r) != ("text" in rows[0]) for r in rows):
        raise ValueError("give text for every document or for none")
    vectors = np.asarray([r["vector"] for r in rows], dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("vectors must have equal dimensions and finite values")
    texts = [r["text"] for r in rows] if "text" in rows[0] else None
    return ids, vectors, texts


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    embed = commands.add_parser("embed", help="encode text JSONL using an already downloaded local model")
    embed.add_argument("documents", type=Path)
    embed.add_argument("output", type=Path)
    embed.add_argument("--batch-size", type=int, default=32)
    encode_query = commands.add_parser("encode-query", help="print a query vector for --vector")
    encode_query.add_argument("text")
    for command in (embed, encode_query):
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--device", default="cpu")
        command.add_argument("--prefix", default="", help="model-specific document or query instruction")
    build = commands.add_parser("build", help="create a collection in a new folder")
    build.add_argument("folder", type=Path)
    build.add_argument("documents", type=Path)
    build.add_argument("--metric", choices=["l2", "cosine", "ip"], default="cosine")
    update = commands.add_parser("upsert", help="insert documents or replace matching ids and save")
    update.add_argument("folder", type=Path)
    update.add_argument("documents", type=Path)
    update.add_argument("--batch-id", help="retry an identical import without publishing another snapshot")
    remove = commands.add_parser("remove", help="remove document ids and save")
    remove.add_argument("folder", type=Path)
    remove.add_argument("ids", nargs="+")
    query = commands.add_parser("query", help="return ranked document ids and scores")
    query.add_argument("folder", type=Path)
    query.add_argument("--vector", help="JSON vector, e.g. '[0.1, 0.2]'")
    query.add_argument("--text")
    query.add_argument("--mode", choices=["dense", "keyword", "hybrid"], default="dense")
    query.add_argument("--k", type=int, default=10)
    inspect = commands.add_parser("inspect", help="show live documents, retired labels, and snapshot disk use")
    inspect.add_argument("folder", type=Path)
    compact = commands.add_parser("compact", help="rebuild without graph tombstones and save; needs temporary memory for both graphs")
    compact.add_argument("folder", type=Path)
    compact.add_argument("--threads", type=int, default=1)
    compact.add_argument("--shrink-capacity", action="store_true", help="reserve only enough graph slots for live documents")
    prune = commands.add_parser("prune", help="preview cleanup; --apply performs it")
    prune.add_argument("folder", type=Path)
    prune.add_argument("--keep", type=int, default=2)
    prune.add_argument("--apply", action="store_true")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("embed", "encode-query"):
            from .ingest import local_encoder, encode_jsonl, checked_vectors
            if args.command == "embed" and args.output.exists():
                raise FileExistsError(args.output)
            encoder = local_encoder(args.model, device=args.device, prefix=args.prefix)
            output = encode_jsonl(args.documents, args.output, encoder, batch_size=args.batch_size) if args.command == "embed" else checked_vectors(encoder, [args.text])[0].tolist()
        elif args.command == "build":
            ids, vectors, texts = read_documents(args.documents)
            # Refuse an existing folder so build never overwrites an unrelated or live collection.
            args.folder.mkdir(parents=True, exist_ok=False)
            with snapshots.folder_lock(args.folder, write=True):
                collection = ir.Collection.build(ids, vectors, texts=texts, metric=args.metric)
                collection._save_snapshot(args.folder)
            output = {"documents": len(collection), "folder": str(args.folder)}
        elif args.command in ("upsert", "remove", "compact"):
            documents = read_documents(args.documents) if args.command == "upsert" else None
            # One lock covers load-modify-publish: concurrent cooperating CLI writers cannot lose updates.
            with snapshots.folder_lock(args.folder, write=True):
                collection = ir.Collection._load_snapshot(args.folder)
                if documents is not None:
                    ids, vectors, texts = documents
                    applied = collection.add(ids, vectors, texts=texts, batch_id=args.batch_id)
                    changed = len(ids) if applied else 0
                elif args.command == "remove":
                    changed = collection.remove(args.ids)
                else:
                    compaction = collection.compact(threads=args.threads, shrink_capacity=args.shrink_capacity)
                if documents is None or applied:
                    collection._save_snapshot(args.folder)
                output = {"documents": len(collection), "compaction": compaction} if args.command == "compact" else {
                    "documents": len(collection), "changed": changed}
        elif args.command == "query":
            if args.k < 1:
                raise ValueError("k must be positive")
            vector = None if args.vector is None else np.asarray([json.loads(args.vector)], dtype=np.float32)
            collection = ir.Collection.load(args.folder)
            if vector is not None and (vector.ndim != 2 or vector.shape[1] != collection.index.dim or not np.isfinite(vector).all()):
                raise ValueError("query vector must have the collection's dimension and finite values")
            output = collection.retrieve(["query"], vectors=vector,
                texts=None if args.text is None else [args.text], mode=args.mode, k=args.k)["query"]
        elif args.command == "inspect":
            with snapshots.folder_lock(args.folder):
                collection = ir.Collection._load_snapshot(args.folder)
                entries = snapshots._inventory(args.folder)
                output = {"documents": len(collection), "dimensions": collection.index.dim,
                          "keyword_search": collection.text is not None,
                          "label_slots": collection._next_label,
                          "retired_label_slots": collection._next_label - len(collection),
                          "live_label_entries": len(collection._ids),
                          "native_tombstones": collection.index.deleted_count,
                          "native_capacity": collection.index.capacity,
                          "native_bytes": collection.index.memory_bytes,
                          "text_storage": None if collection.text is None else collection.text.storage_stats,
                          "snapshot_bytes": sum(e["bytes"] for e in entries), "snapshots": entries}
        else:
            output = ir.Collection.prune_snapshots(args.folder, keep=args.keep, dry_run=not args.apply)
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, OverflowError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
