"""Bounded, immutable dense shards. Row numbers are stable global labels."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import uuid

import numpy as np

from . import _core, snapshots
from .auto import estimate_memory
from .ir import _sync_directory, _sync_file


def _positive(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(x)


def _digest(path):
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _publish(root, generation):
    tmp = root / (".current-" + uuid.uuid4().hex)
    with tmp.open("x", encoding="ascii") as f:
        f.write(generation)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, root / "CURRENT")
    _sync_directory(root)


class ShardedIndex:
    """A snapshot of dense row-numbered vectors. Readers pin one generation.

    Pass a NumPy array or memory-mapped .npy matrix to build(). Rebuilding
    publishes only after every new shard is durable. Old generations remain
    available for pinned readers and rollback. Use a dedicated local folder.
    """

    @classmethod
    def build(cls, folder, data, *, rows_per_shard=1_000_000, memory_bytes=None,
              metric="l2", quantization="none", M=16, ef_construction=96,
              threads=1, mapped=False, nav_dim=0, expected_generation=None):
        if mapped and not hasattr(_core.Index, "open_mmap"):
            raise ValueError("mapped shards require Epzero Pro")
        if getattr(data, "ndim", None) != 2:
            raise ValueError("expected a sliceable (rows, dim) array")
        rows, dim = (_positive(v, "shape") for v in data.shape)
        size = min(rows, _positive(rows_per_shard, "rows_per_shard"))
        threads = _positive(threads, "threads")
        M = _positive(M, "M")
        ef_construction = _positive(ef_construction, "ef_construction")
        if M < 2 or ef_construction < M:
            raise ValueError("need ef_construction >= M >= 2")
        if memory_bytes is not None:
            # The estimate includes input and graph. Leave 25% for temporary
            # buffers. This is a planning target, not a process RSS limit.
            budget = _positive(memory_bytes, "memory_bytes") * 3 // 4
            estimate = estimate_memory(size, dim, metric=metric, quantization=quantization,
                                       M=M, nav_dim=nav_dim)
            if estimate["build_peak_bytes"] > budget:
                cost = estimate["per_vector_bytes"] + 4 * dim + 8
                fixed = max(0, estimate["index_bytes"] - size * estimate["per_vector_bytes"])
                size = min(size, int((budget - fixed) // cost))
                if size < 1:
                    raise ValueError("memory budget too small for a shard")
        count = (rows + size - 1) // size
        # Balanced partitions avoid a tiny final training set.
        if count > 100_000 or (quantization != "none" and rows // count < 64):
            raise ValueError("too many shards or too few training rows per compressed shard")
        root = Path(folder)
        generation = uuid.uuid4().hex
        with snapshots.folder_lock(root, write=True, create=True):
            current = root / "CURRENT"
            if current.exists():
                token = current.read_text(encoding="ascii")
                if not re.fullmatch(r"[0-9a-f]{32}", token) or not (root / token / "manifest.json").is_file():
                    raise ValueError("folder is not a sharded index")
            else:
                token = None
            if expected_generation is not None and token != expected_generation:
                raise RuntimeError("current generation changed")
            directory = root / generation
            directory.mkdir()
            parts = []
            for i in range(count):
                start, stop = rows * i // count, rows * (i + 1) // count
                batch = np.ascontiguousarray(data[start:stop], dtype=np.float32)
                if batch.shape != (stop - start, dim) or not np.isfinite(batch).all():
                    raise ValueError(f"invalid vectors in shard {i}")
                graph = _core.Index(dim, metric=metric, max_elements=len(batch), M=M,
                                    ef_construction=ef_construction, quantization=quantization,
                                    nav_dim=nav_dim)
                if quantization != "none":
                    graph.train(batch, threads=threads)
                graph.add(batch, labels=np.arange(start, stop, dtype=np.int64), threads=threads)
                path = directory / f"{i}.epz"
                graph.save(str(path), **({"mmap_layout": True} if mapped else {}))
                del graph, batch
                _sync_file(path)
                parts.append({"bytes": path.stat().st_size, "sha256": _digest(path)})
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps(dict(version=1, rows=rows, dim=dim, mapped=bool(mapped),
                                                metric=metric, quantization=quantization, M=M,
                                                ef_construction=ef_construction, nav_dim=nav_dim, parts=parts)),
                                encoding="utf-8")
            _sync_file(manifest)
            _sync_directory(directory)
            _sync_directory(root)
            result = cls.open(root, generation=generation)
            _publish(root, generation)
            return result

    @classmethod
    def open(cls, folder, *, generation=None):
        root = Path(folder)
        if generation is None:
            generation = (root / "CURRENT").read_text(encoding="ascii")
        if not re.fullmatch(r"[0-9a-f]{32}", generation):
            raise ValueError("invalid generation")
        directory = root / generation
        spec = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if spec["version"] != 1 or type(spec["mapped"]) is not bool:
            raise ValueError("unknown shard format")
        if spec["mapped"] and not hasattr(_core.Index, "open_mmap"):
            raise ValueError("mapped shards require Epzero Pro")
        obj = cls()
        obj._root, obj.generation = root.resolve(), generation
        obj._parts = spec["parts"]
        obj.rows = _positive(spec["rows"], "rows")
        obj.dim = _positive(spec["dim"], "dim")
        obj.mapped = spec["mapped"]
        obj.metric = spec["metric"]
        obj.quantization = spec["quantization"]
        obj._options = {name: spec[name] for name in
                        ("metric", "quantization", "mapped", "M", "ef_construction", "nav_dim")}
        if not isinstance(obj._parts, list) or not 1 <= len(obj._parts) <= obj.rows:
            raise ValueError("invalid shard count")
        for i, part in enumerate(obj._parts):
            if (obj._path(i).stat().st_size != part["bytes"]
                    or not re.fullmatch(r"[0-9a-f]{64}", part["sha256"])):
                raise ValueError(f"invalid shard {i}")
        return obj

    def __len__(self):
        return self.rows

    @property
    def shards(self):
        return len(self._parts)

    def _path(self, i):
        return self._root / self.generation / f"{i}.epz"

    def _load(self, i):
        graph = (_core.Index.open_mmap if self.mapped else _core.Index.load)(str(self._path(i)))
        expected = self.rows * (i + 1) // self.shards - self.rows * i // self.shards
        if len(graph) != expected or graph.params["dim"] != self.dim or graph.params["metric"] != self.metric:
            raise ValueError(f"shard {i} does not match manifest")
        return graph

    def verify(self):
        """Validate every digest and open each shard before trusting a restored snapshot."""
        for i, part in enumerate(self._parts):
            if _digest(self._path(i)) != part["sha256"]:
                raise ValueError(f"checksum mismatch in shard {i}")
            self._load(i)
        return {"rows": self.rows, "shards": self.shards, "generation": self.generation,
                "bytes": sum(p["bytes"] for p in self._parts)}

    def activate(self, *, expected_generation):
        """Publish a verified generation only if CURRENT has not changed."""
        with snapshots.folder_lock(self._root, write=True):
            if (self._root / "CURRENT").read_text(encoding="ascii") != expected_generation:
                raise RuntimeError("current generation changed")
            type(self).open(self._root, generation=self.generation).verify()
            _publish(self._root, self.generation)

    def repartition(self, rows_per_shard, *, threads=1):
        """Rebuild from stored vectors while existing readers keep their snapshot.

        The source and destination shards need memory simultaneously. A cosine
        graph stores normalized vectors. Rebuilding can change approximate recall.
        """
        parent = self

        class Source:
            ndim = 2
            shape = (parent.rows, parent.dim)

            def __getitem__(self, interval):
                start, stop = interval.start, interval.stop
                out = np.empty((stop - start, parent.dim), dtype=np.float32)
                i = ((start + 1) * parent.shards - 1) // parent.rows
                pos = start
                while pos < stop:
                    end = min(stop, parent.rows * (i + 1) // parent.shards)
                    graph = parent._load(i)
                    for b in range(pos, end, 8192):
                        e = min(b + 8192, end)
                        out[b - start:e - start] = graph.get_vectors(np.arange(b, e, dtype=np.int64))
                    del graph
                    i += 1
                    pos = end
                return out

        self.verify()
        return type(self).build(self._root, Source(), rows_per_shard=rows_per_shard,
                                threads=threads, expected_generation=self.generation, **self._options)

    def search(self, queries, k=10, *, ef=128, rerank=None, workers=1,
               filter=None, exact=False, exact_threshold=4096):
        """Search at most workers graphs at once. Merge by distance then ID.

        A filter is a one-dimensional sequence of global row IDs. Empty
        partitions are skipped. Short allowlists use exact per-shard search.
        """
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self.dim or not len(q) or not np.isfinite(q).all():
            raise ValueError("expected a non-empty matrix of finite queries with matching dimension")
        k = _positive(k, "k")
        ef = max(k, _positive(ef, "ef"))
        if rerank is None and self.quantization != "none":
            # Quantizers are trained independently. Compare original distances
            # when merging hits from different shards.
            rerank = ef
        workers = min(self.shards, _positive(workers, "workers"))
        if exact_threshold < 0:
            raise ValueError("exact_threshold cannot be negative")
        ids = np.full((len(q), k), -1, dtype=np.int64)
        distances = np.full((len(q), k), np.inf, dtype=np.float32)
        allowed = None
        if filter is not None:
            labels = np.asarray(filter)
            if labels.ndim != 1 or (labels.size and labels.dtype.kind not in "iu"):
                raise ValueError("expected one-dimensional integer labels")
            allowed = np.unique(labels[(labels >= 0) & (labels < self.rows)]).astype(np.int64)

        def search_part(i):
            start, stop = self.rows * i // self.shards, self.rows * (i + 1) // self.shards
            selected = None
            if allowed is not None:
                lo, hi = np.searchsorted(allowed, [start, stop])
                if lo == hi:
                    return None
                selected = allowed[lo:hi]
            graph = self._load(i)
            mask = None if selected is None else graph.filter(selected)
            depth = min(k, stop - start if selected is None else len(selected))
            if exact or (selected is not None and len(selected) <= exact_threshold):
                return graph.exact_search(q, k=depth, filter=mask)
            hits = graph.search(q, k=depth, ef=ef, rerank=rerank, filter=mask)
            if (hits[0] < 0).any():
                return graph.exact_search(q, k=depth, filter=mask)
            return hits

        def merge(result):
            nonlocal ids, distances
            if result is None:
                return
            both_ids = np.concatenate((ids, result[0]), axis=1)
            both_distances = np.concatenate((distances, result[1]), axis=1)
            order = np.lexsort((both_ids, both_distances), axis=1)[:, :k]
            ids = np.take_along_axis(both_ids, order, axis=1)
            distances = np.take_along_axis(both_distances, order, axis=1)

        if workers == 1:
            for i in range(self.shards):
                merge(search_part(i))
        else:
            # Process bounded waves so a slow early shard cannot buffer all results.
            with ThreadPoolExecutor(workers) as pool:
                for begin in range(0, self.shards, workers):
                    for result in pool.map(search_part, range(begin, min(begin + workers, self.shards))):
                        merge(result)
        return ids, distances

    def calibrate(self, queries, *, k=10, target=0.95, efforts=(64, 128, 256, 512),
                  workers=1, filter=None):
        """Choose the first measured beam meeting a sampled recall target.

        Pass held-out representative queries. Validate separately on a disjoint
        sample. The returned search arguments fall back to exact on a miss.
        """
        if not 0 < target <= 1:
            raise ValueError("target must be in (0, 1]")
        truth = self.search(queries, k, exact=True, workers=workers, filter=filter)[0]
        denominator = int((truth >= 0).sum())
        if not denominator:
            raise ValueError("no eligible rows for calibration")
        report = []
        for ef in sorted(set(max(k, _positive(v, "ef")) for v in efforts)):
            args = {"ef": ef, "rerank": ef if self.quantization != "none" else 0}
            labels = self.search(queries, k, workers=workers, filter=filter, **args)[0]
            matches = sum(len((set(a) & set(b)) - {-1}) for a, b in zip(labels, truth))
            recall = matches / denominator
            report.append(dict(**args, recall=recall))
            if recall >= target:
                return {"search": args, "measurements": report}
        return {"search": {"exact": True}, "measurements": report}
