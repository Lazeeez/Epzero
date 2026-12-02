"""VIBE adapter for Epzero (https://pypi.org/project/epzero/).

Copied into vibe/algorithms/epzero/ in the VIBE repository. Each index is configured by epzero.build:
8-bit codes, a walk on principal directions where the vectors' variance allows, the build passes and
the re-rank. VIBE then sweeps the beam width. On out-of-distribution datasets, fit_ood hands Epzero
VIBE's sample queries, which it calibrates its search on instead of rows of the data.
"""

import dataclasses
import json

import numpy as np

import epzero

from ..base.module import BaseANN

LEARN_SAMPLE = 1000


class Epzero(BaseANN):
    def __init__(self, metric, M, efConstruction):
        # "normalized" vectors are unit length, so the inner product ranks them as cosine does.
        self.metric = {"euclidean": "l2", "cosine": "cosine", "normalized": "ip", "ip": "ip"}[metric]
        self.M = M
        self.efConstruction = efConstruction
        self.ef = 10
        self.learn_count = 0
        self.index = None

    def fit(self, X):
        self._fit(X, None)

    def _fit(self, X, learn):
        X = np.ascontiguousarray(X, dtype=np.float32)
        # VIBE builds every index on a single thread.
        self.index = epzero.build(X, metric=self.metric, M=self.M, ef_construction=self.efConstruction,
                                  threads=1, seed=42, queries=learn)
        self.learn_count = 0 if learn is None else len(learn)

    def fit_ood(self, X_train, X_learn, X_learn_neighbors):
        rows = np.random.default_rng(0).choice(len(X_learn), min(len(X_learn), LEARN_SAMPLE), replace=False)
        learn = np.ascontiguousarray(X_learn[np.sort(rows)], dtype=np.float32) if len(rows) else None
        self._fit(X_train, learn)

    def set_query_arguments(self, ef):
        self.ef = ef

    def query(self, v, n):
        labels, _ = self.index.search(np.ascontiguousarray(v[None, :], dtype=np.float32), k=n, ef=max(self.ef, n), threads=1)
        return labels[0][labels[0] >= 0]

    def get_additional(self):
        # HDF5 attributes accept scalar strings. The stored plan's threads field is a
        # reload default in 0.6.0, not build provenance; record actual adapter limits separately.
        return {"epzero_version": epzero.__version__, "epzero_plan": json.dumps(
            dataclasses.asdict(self.index.plan), sort_keys=True), "epzero_learning_queries": self.learn_count,
            "epzero_learning_seed": 0, "epzero_learning_limit": LEARN_SAMPLE,
            "epzero_build_threads": 1, "epzero_query_threads": 1, "epzero_build_seed": 42}

    def __str__(self):
        plan = dataclasses.asdict(self.index.plan) if self.index is not None else None
        return "Epzero(" + json.dumps({"version": epzero.__version__, "metric": self.metric,
            "M": self.M, "efConstruction": self.efConstruction, "ef": self.ef,
            "build_threads": 1, "query_threads": 1, "build_seed": 42,
            "learn_count": self.learn_count, "learn_seed": 0, "learn_limit": LEARN_SAMPLE,
            "plan": plan}, sort_keys=True) + ")"
