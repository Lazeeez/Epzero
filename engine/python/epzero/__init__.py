"""Epzero: an HNSW vector database written from scratch in C++20 with optional native CUDA GPU acceleration.

    import numpy as np
    import epzero

    index = epzero.build(vectors, metric="cosine")   # configured for the data and this machine
    labels, distances = index.search(queries, k=10)  # at the effort calibrated for recall 0.95
    print(index.plan)                                # every setting, and why; pass any to override

`build` chooses compression, the build passes, the re-rank and the beam width from the data, and
times prefetching on this CPU (see epzero.auto); the settings are saved with the index. `Index` is
the same engine configured by hand (with payload-aware shortcut links, 4-bit Extended RaBitQ, and
direct int8 ingestion); `Database` adds a write-ahead log and crash recovery; `RecallGuard` holds
live recall targets; `TextIndex` (BM25), `SparseIndex` (SPLADE / Block-Max WAND), `MultiVectorIndex`
(ColBERT MaxSim), and `BinaryIndex` (32x bit-packed Hamming HNSW) cover modern RAG modalities;
`GpuIndex` and `GpuHnswIndex` provide native CUDA Tensor-Core and CAGRA-style GPU search.
"""

from importlib.metadata import PackageNotFoundError, version

from ._core import (
    BinaryIndex,
    Database,
    Filter,
    GpuHnswIndex,
    GpuIndex,
    Index,
    Metadata,
    MultiGpuHnswIndex,
    MultiGpuIndex,
    MultiVectorIndex,
    RecallGuard,
    SparseIndex,
    TextIndex,
    fuse_rankings,
    gpu_available,
    gpu_device_count,
    gpu_device_info,
    hybrid_search,
    machine,
    simd_level,
)
from .auto import Plan, auto_maintain, build, estimate_memory, plan
from .ir import Collection
from .sharded import ShardedIndex

__edition__ = "oss"

try:
    __version__ = version("epzero")
except PackageNotFoundError:  # running from a source tree
    __version__ = "1.6.0"

from .server import EpzeroServer  # noqa: E402

__all__ = [
    "BinaryIndex",
    "Collection",
    "Database",
    "EpzeroServer",
    "Filter",
    "GpuHnswIndex",
    "GpuIndex",
    "Index",
    "Metadata",
    "MultiGpuHnswIndex",
    "MultiGpuIndex",
    "MultiVectorIndex",
    "Plan",
    "RecallGuard",
    "ShardedIndex",
    "SparseIndex",
    "TextIndex",
    "auto_maintain",
    "build",
    "estimate_memory",
    "fuse_rankings",
    "gpu_available",
    "gpu_device_count",
    "gpu_device_info",
    "hybrid_search",
    "machine",
    "plan",
    "simd_level",
    "__edition__",
    "__version__",
]
