"""Information retrieval with Epzero: collections keyed by document id, dense, keyword (BM25) and hybrid
retrieval, TREC run files, relevance judgements and the standard measures.

    from epzero import ir

    collection = ir.Collection.build(doc_ids, vectors, texts=texts, metric="cosine")
    run = collection.retrieve(query_ids, vectors=query_vectors, texts=query_texts, k=100, mode="hybrid")
    ir.write_run(run, "run.txt", tag="epzero-hybrid")          # TREC format, for CLEF, TREC or BEIR
    print(ir.evaluate(run, ir.read_qrels("qrels.txt")))         # nDCG@10, R@100, MAP, MRR@10

Runs are ranked by score (ties by document id, descending) and nDCG uses linear gains. By default,
every query with at least one relevant judgment is scored; evaluate also supports judged and explicit
query populations. A query missing from the run scores 0.
"""

from __future__ import annotations

import json
import math
import os
import uuid
from functools import wraps
from threading import RLock
from collections.abc import Iterable, Sequence

import numpy as np

from . import auto
from . import snapshots
from . import collection_ids
from ._core import Index, TextIndex, fuse_rankings

Run = dict[str, list[tuple[str, float]]]   # query id -> [(document id, score)], best first
Qrels = dict[str, dict[str, int]]           # query id -> {document id: relevance}

DEFAULT_MEASURES = ("nDCG@10", "R@100", "MAP", "MRR@10")


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


def _sync_file(path: str) -> None:
    # Native writers have closed their streams; flush their data before publishing the manifest.
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def _sync_directory(path: str) -> None:
    # Windows does not provide directory fsync through Python. Atomic publication still protects
    # against a process interruption there; power-loss durability depends on the filesystem.
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Collection:
    """Documents with string ids, their vectors and optionally their text, searchable by vector, by keyword
    or by both (reciprocal rank fusion). Documents can be added and removed after the build.

    Wrapper operations are serialized per object. Direct access to `index` and `text` requires
    caller coordination. Independent loaded objects do not share in-memory updates; saving uses
    last-writer-wins publication, not a multi-process document transaction.
    """

    def __init__(self, index: Index, text: TextIndex | None, doc_ids: list[str | None]):
        self._lock = RLock()
        self.index = index
        self.text = text
        self._ids, self._next_label = collection_ids.decode(doc_ids, 1)  # Live label -> document ID only.
        self._labels = {doc: label for label, doc in self._ids.items()}

    @classmethod
    def build(cls, doc_ids: Sequence[str], vectors: np.ndarray, texts: Sequence[str] | None = None,
              metric: str = "cosine", **settings) -> Collection:
        """Indexes `vectors` with epzero.build (settings such as recall=, queries= or M= pass through), and
        `texts` with BM25 when given."""
        doc_ids = [str(d) for d in doc_ids]
        if len(set(doc_ids)) != len(doc_ids):
            raise ValueError("document ids must be unique")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if len(vectors) != len(doc_ids) or (texts is not None and len(texts) != len(doc_ids)):
            raise ValueError("one vector (and text) per document id")
        index = auto.build(vectors, metric=metric, **settings)
        text = None
        if texts is not None:
            text = TextIndex()
            text.add(np.arange(len(doc_ids), dtype=np.int64), list(texts))
        return cls(index, text, list(doc_ids))

    @_serialized
    def __len__(self) -> int:
        return len(self._labels)

    @_serialized
    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._labels

    @_serialized
    def add(self, doc_ids: Sequence[str], vectors: np.ndarray, texts: Sequence[str] | None = None) -> None:
        """Adds documents; an id already present is replaced. The index grows as needed.

        Input is validated before mutation, and old documents remain live until their replacements
        have been indexed. A failed native insertion is cleaned up, but may leave graph tombstones.
        """
        doc_ids = [str(d) for d in doc_ids]
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.index.dim:
            raise ValueError(f"expected an array of shape (n, {self.index.dim})")
        if len(vectors) != len(doc_ids) or len(set(doc_ids)) != len(doc_ids):
            raise ValueError("one vector per unique document id")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors must be finite")
        if (texts is None) != (self.text is None):
            raise ValueError("give texts exactly when the collection was built with them")
        if texts is not None:
            texts = list(texts)
            if len(texts) != len(doc_ids):
                raise ValueError("one text per document id")
            for text in texts:
                if not isinstance(text, str):
                    raise TypeError("texts must contain strings")
                text.encode("utf-8")  # pybind11's conversion must not fail after vectors are inserted
        if not doc_ids:
            return
        first = self._next_label
        if len(doc_ids) > collection_ids.LABEL_LIMIT - first:
            raise OverflowError("collection label space exhausted")
        labels = np.arange(len(doc_ids), dtype=np.int64) + first
        # Reserve labels even if native insertion fails partway through: tombstoned labels must
        # never be reused. Keeping the old labels live also protects failed replacements.
        self._next_label += len(doc_ids)
        try:
            self.index.add(vectors, labels=labels)
            if self.text is not None:
                self.text.add(labels, texts)
        except Exception:
            for label in labels:
                self.index.remove(int(label))
                if self.text is not None:
                    self.text.remove(int(label))
            raise
        self.remove([d for d in doc_ids if d in self._labels])
        self._ids.update({int(label): doc for label, doc in zip(labels, doc_ids)})
        self._labels.update({d: int(l) for d, l in zip(doc_ids, labels)})

    @_serialized
    def remove(self, doc_ids: Iterable[str]) -> int:
        """Removes documents; returns how many were present."""
        removed = 0
        for doc_id in doc_ids:
            label = self._labels.pop(str(doc_id), None)
            if label is None:
                continue
            self.index.remove(label)
            if self.text is not None:
                self.text.remove(label)
            self._ids.pop(label)
            removed += 1
        return removed

    @_serialized
    def compact(self, *, threads: int = 1, shrink_capacity: bool = False) -> dict:
        """Rebuild the native graph without tombstones; publish with save() when ready.

        Keeps document labels and keyword scores intact, removing unused text storage.
        Native capacity is retained unless shrink_capacity=True. Rebuilding can change approximate search results and temporarily holds
        both graphs. A failure constructing the replacement leaves the original graph in use.
        """
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        if type(shrink_capacity) is not bool:
            raise ValueError("shrink_capacity must be a boolean")
        before_bytes = int(self.index.memory_bytes)
        before_deleted = int(self.index.deleted_count)
        before_text = None if self.text is None else self.text.storage_stats
        replacement = self.index.compact(threads=threads, shrink_capacity=shrink_capacity)
        replacement_text = None if self.text is None else self.text.compact()
        if len(replacement) != len(self._labels) or replacement.deleted_count != 0:
            raise ValueError("compacted index has inconsistent document counts")
        if replacement_text is not None and len(replacement_text) != len(self._labels):
            raise ValueError("compacted text has inconsistent document counts")
        after_bytes = int(replacement.memory_bytes)
        # Release excess Python hash-table capacity left by a previous larger live population.
        ids, labels = dict(self._ids), dict(self._labels)
        self.index = replacement
        self.text = replacement_text
        self._ids, self._labels = ids, labels
        return {"removed_tombstones": before_deleted, "native_bytes_before": before_bytes,
                "native_bytes_after": after_bytes, "peak_native_bytes_lower_bound": before_bytes + after_bytes,
                "native_capacity": self.index.capacity, "historical_label_slots": self._next_label,
                "live_label_entries": len(self._ids), "shrink_capacity": shrink_capacity,
                "text_before": before_text,
                "text_after": None if self.text is None else self.text.storage_stats}

    @_serialized
    def retrieve(self, query_ids: Sequence[str], vectors: np.ndarray | None = None, texts: Sequence[str] | None = None,
                 k: int = 100, mode: str = "dense", candidates: int | None = None, rrf_k: float = 60.0,
                 weights: tuple[float, float] = (1.0, 1.0), ef: int | None = None, threads: int = 0) -> Run:
        """A run: for each query, the k best documents. mode "dense" uses `vectors`, "keyword" uses `texts`
        (BM25), and "hybrid" fuses both by reciprocal rank fusion, each contributing `candidates` results
        (default 2k), weighted by `weights` (dense, keyword)."""
        query_ids = [str(q) for q in query_ids]
        if mode not in ("dense", "keyword", "hybrid"):
            raise ValueError("mode must be 'dense', 'keyword' or 'hybrid'")
        if mode != "keyword" and (vectors is None or len(vectors) != len(query_ids)):
            raise ValueError(f"mode '{mode}' needs one query vector per query id")
        if mode != "dense" and (texts is None or len(texts) != len(query_ids) or self.text is None):
            raise ValueError(f"mode '{mode}' needs query texts and a collection built with texts")
        depth = k if mode == "dense" else max(k, candidates or 2 * k)
        dense = None
        if mode != "keyword":
            # ef None: the calibrated beam width (at least the depth), with the profile's re-rank.
            dense = self.index.search(np.ascontiguousarray(vectors, dtype=np.float32), k=depth, threads=threads,
                                      ef=None if ef is None else max(ef, depth))
        run: Run = {}
        for i, qid in enumerate(query_ids):
            if mode == "dense":
                pairs = [(int(l), -float(d)) for l, d in zip(*[x[i] for x in dense]) if l >= 0]
            else:
                keyword_labels, keyword_scores = self.text.search(texts[i], k=depth)
                if mode == "keyword":
                    pairs = list(zip(keyword_labels.tolist(), keyword_scores.tolist()))
                else:
                    dense_labels = [int(l) for l in dense[0][i] if l >= 0]
                    fused, scores = fuse_rankings([dense_labels, keyword_labels.tolist()], k=k, rrf_k=rrf_k,
                                                  weights=list(weights))
                    pairs = list(zip(fused.tolist(), scores.tolist()))
            run[qid] = [(self._ids[l], s) for l, s in pairs[:k] if l in self._ids]
        return run

    @_serialized
    def save(self, folder: str) -> None:
        """Publishes a complete snapshot through an atomically replaced collection.json manifest.

        Previous and interrupted generations are retained, so existing readers can finish loading.
        Folder locks coordinate cooperating readers/writers. A failure before publication preserves the previous
        snapshot; a failure after publication may leave the new, complete snapshot visible.
        """
        with snapshots.folder_lock(folder, write=True, create=True):
            self._save_snapshot(folder)

    def _save_snapshot(self, folder):
        folder = os.fspath(folder)
        os.makedirs(folder, exist_ok=True)
        generation = "generation-" + uuid.uuid4().hex
        path = os.path.join(folder, generation)
        os.mkdir(path)
        self.index.save(os.path.join(path, "vectors.epzero"))
        _sync_file(os.path.join(path, "vectors.epzero"))
        if self.text is not None:
            self.text.save(os.path.join(path, "text.epzero"))
            _sync_file(os.path.join(path, "text.epzero"))
        with open(os.path.join(path, "ids.json"), "w", encoding="utf-8") as f:
            json.dump(collection_ids.encode(self._ids, self._next_label), f)
            f.flush()
            os.fsync(f.fileno())
        _sync_directory(path)
        _sync_directory(folder)
        manifest = {"version": 2, "generation": generation, "text": self.text is not None}
        temporary = os.path.join(folder, "." + generation + ".json")
        with open(temporary, "x", encoding="utf-8") as f:
            json.dump(manifest, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, os.path.join(folder, "collection.json"))
        _sync_directory(folder)

    @classmethod
    def load(cls, folder: str) -> Collection:
        """Loads one committed generation, or a legacy folder without a manifest.

        An invalid manifest is an error; it never causes a fallback to an older snapshot.
        """
        with snapshots.folder_lock(folder):
            return cls._load_snapshot(folder)

    @staticmethod
    def snapshot_inventory(folder):
        """Inspect generation disk usage without deleting snapshots."""
        return snapshots.inventory(folder)

    @staticmethod
    def prune_snapshots(folder, *, keep=2, dry_run=True):
        """Preview or remove unused generations; see epzero.snapshots.prune for retention semantics."""
        return snapshots.prune(folder, keep=keep, dry_run=dry_run)

    @classmethod
    def _load_snapshot(cls, folder):
        folder = os.fspath(folder)
        try:
            manifest = snapshots.manifest(folder)
        except FileNotFoundError:
            manifest = None
        else:
            folder = os.path.join(folder, manifest["generation"])
        with open(os.path.join(folder, "ids.json"), encoding="utf-8") as f:
            ids, next_label = collection_ids.decode(json.load(f, object_pairs_hook=collection_ids.unique_object),
                                                    manifest["version"] if manifest is not None else 1)
        text_path = os.path.join(folder, "text.epzero")
        has_text = manifest["text"] if manifest is not None else os.path.exists(text_path)
        text = TextIndex.load(text_path) if has_text else None
        index = Index.load(os.path.join(folder, "vectors.epzero"))
        if len(index) != len(ids) or (text is not None and len(text) != len(ids)):
            raise ValueError("collection document counts do not match")
        if next_label < len(index) + index.deleted_count:
            raise ValueError("collection next_label is behind native insertion history")
        if any(label not in index or (text is not None and label not in text) for label in ids):
            raise ValueError("collection live labels do not match native components")
        result = cls(index, text, [])
        result._ids, result._next_label = ids, next_label
        result._labels = {doc: label for label, doc in ids.items()}
        return result


# ---- TREC files ----

def write_run(run: Run, path: str, tag: str = "epzero") -> None:
    """A TREC run file, preserving binary64 scores through a text round trip."""
    if any(c.isspace() for c in tag):
        raise ValueError("the run tag must not contain whitespace")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for qid, ranked in run.items():
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.17g} {tag}\n")


def read_run(path: str) -> Run:
    """Reads a TREC run file, ordered by each query's ranks."""
    rows: dict[str, list[tuple[int, str, float]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, doc_id, rank, score = parts[:5]
            rows.setdefault(qid, []).append((int(rank), doc_id, float(score)))
    return {qid: [(d, s) for _, d, s in sorted(r)] for qid, r in rows.items()}


def read_qrels(path: str) -> Qrels:
    """Reads relevance judgements: TREC (`query 0 document relevance`) or BEIR's TSV with a header
    (`query-id corpus-id score`). Rejects fractional/nonfinite labels and duplicate judgments."""
    qrels: Qrels = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] in ("query-id", "query_id", "qid"):
                continue
            if len(parts) == 4:
                qid, _, doc_id, rel = parts
            elif len(parts) == 3:
                qid, doc_id, rel = parts
            else:
                raise ValueError(f"{path}: unexpected line {line.strip()!r}")
            value = float(rel)
            if not math.isfinite(value) or not value.is_integer():
                raise ValueError(f"{path}: relevance must be a finite integer, got {rel!r}")
            if doc_id in qrels.get(qid, {}):
                raise ValueError(f"{path}: duplicate judgment for {qid!r}, {doc_id!r}")
            qrels.setdefault(qid, {})[doc_id] = int(value)
    return qrels


# ---- Measures ----

def _measure(name: str, ranked: list[str], judged: dict[str, int]) -> float:
    relevant = {d for d, r in judged.items() if r > 0}
    base, _, cut = name.partition("@")
    depth = int(cut) if cut else len(ranked)
    top = ranked[:depth]
    if base == "nDCG":
        dcg = sum(judged.get(d, 0) / math.log2(i + 2) for i, d in enumerate(top) if judged.get(d, 0) > 0)
        ideal = sorted((r for r in judged.values() if r > 0), reverse=True)[:depth]
        idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
        return dcg / idcg if idcg > 0 else 0.0
    if base == "R":
        return sum(1 for d in top if d in relevant) / len(relevant) if relevant else 0.0
    if base == "P":
        return sum(1 for d in top if d in relevant) / depth
    if base == "MAP":
        hits, total = 0, 0.0
        for i, d in enumerate(top):
            if d in relevant:
                hits += 1
                total += hits / (i + 1)
        return total / len(relevant) if relevant else 0.0
    if base in ("MRR", "RR"):
        return next((1.0 / (i + 1) for i, d in enumerate(top) if d in relevant), 0.0)
    raise ValueError(f"unknown measure {name}: use nDCG@k, R@k, P@k, MAP or MRR@k")


def evaluate(run: Run, qrels: Qrels, measures: Sequence[str] = DEFAULT_MEASURES, per_query: bool = False,
             *, population: str = "positive", query_ids: Sequence[str] | None = None):
    """Mean measures, or {measure: {query: value}} with per_query.

    population='positive' preserves the historical positive-judgment cohort. 'judged' includes
    every qrels query, and 'explicit' uses query_ids (including unjudged queries). Missing runs and
    zero-IDCG queries score zero. These policies are explicit choices, not a claim of official
    benchmark compatibility.
    """
    if population not in ("positive", "judged", "explicit"):
        raise ValueError("population must be positive, judged or explicit")
    if (query_ids is not None) != (population == "explicit"):
        raise ValueError("query_ids must be supplied exactly for population='explicit'")
    if population == "explicit":
        queries = list(query_ids)
        if len(queries) != len(set(queries)):
            raise ValueError("query_ids must be unique")
    elif population == "judged":
        queries = list(qrels)
    else:
        queries = [q for q, judged in qrels.items() if any(r > 0 for r in judged.values())]
    values = {m: {} for m in measures}
    for qid in queries:
        # trec_eval's order, whatever the run's: by score, ties by document id, both descending.
        ranked = [d for d, _ in sorted(run.get(qid, []), key=lambda p: (p[1], p[0]), reverse=True)]
        for m in measures:
            values[m][qid] = _measure(m, ranked, qrels.get(qid, {}))
    if per_query:
        return values
    return {m: (sum(v.values()) / len(v) if v else 0.0) for m, v in values.items()}


# ---- Datasets ----

def load_beir(folder: str, split: str = "test"):
    """A BEIR dataset folder (corpus.jsonl, queries.jsonl, qrels/<split>.tsv): returns (corpus, queries,
    qrels), where corpus maps a document id to "title text" and queries maps a query id to its text,
    keeping only the queries that have judgements in `split`."""
    corpus = {}
    with open(os.path.join(folder, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[str(doc["_id"])] = (doc.get("title", "") + " " + doc.get("text", "")).strip()
    qrels = read_qrels(os.path.join(folder, "qrels", f"{split}.tsv"))
    queries = {}
    with open(os.path.join(folder, "queries.jsonl"), encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if str(q["_id"]) in qrels:
                queries[str(q["_id"])] = q["text"]
    return corpus, queries, qrels
