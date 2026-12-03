"""Batched text-to-vector JSONL preparation with a caller-selected encoder."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np


def local_encoder(model, *, device="cpu", prefix=""):
    """Load an already downloaded Sentence Transformers model; never download implicitly."""
    path = Path(model).resolve()
    if not path.is_dir():
        raise ValueError("--model must name an existing local Sentence Transformers model directory")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ValueError('text embedding needs sentence-transformers; install the embeddings extra for this package build') from error
    encoder = SentenceTransformer(str(path), device=device, local_files_only=True, trust_remote_code=False)
    def encode(texts):
        return encoder.encode([prefix + text for text in texts], prompt="", convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
    return encode


def checked_vectors(encode, texts, dimension=None):
    vectors = np.asarray(encode(texts), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] < 1:
        raise ValueError("encoder must return one nonempty vector per text")
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors.astype(np.float64), axis=1) == 0):
        raise ValueError("encoder returned nonfinite or zero vectors")
    if dimension is not None and vectors.shape[1] != dimension:
        raise ValueError("encoder dimension changed between batches")
    return vectors


def encode_jsonl(source, output, encode, *, batch_size=32):
    """Encode {id,text} rows into Collection CLI {id,text,vector} rows.

    Text and vectors are batched. A set of IDs is retained to reject duplicates. The destination
    must not exist; it is published only after the entire input succeeds. Model identity is the
    caller's responsibility: use the same model and document/query prefix convention at query time.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    seen, pending, count, dimension = set(), [], 0, None
    fd, temporary = tempfile.mkstemp(prefix=".embeddings-", suffix=".jsonl", dir=output.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as target:
            def flush():
                nonlocal count, dimension
                vectors = checked_vectors(encode, [row["text"] for row in pending], dimension)
                dimension = vectors.shape[1]
                for row, vector in zip(pending, vectors):
                    target.write(json.dumps({**row, "vector": vector.tolist()}, ensure_ascii=False, allow_nan=False) + "\n")
                count += len(pending)
                pending.clear()
            with Path(source).open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"line {line_number}: invalid JSON: {error.msg}") from error
                    if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                        raise ValueError(f"line {line_number}: need a nonempty string id")
                    if not isinstance(row.get("text"), str) or not row["text"].strip():
                        raise ValueError(f"line {line_number}: need nonempty text")
                    if row["id"] in seen:
                        raise ValueError(f"line {line_number}: duplicate document id {row['id']!r}")
                    seen.add(row["id"])
                    pending.append({"id": row["id"], "text": row["text"]})
                    if len(pending) == batch_size:
                        flush()
            if pending:
                flush()
            if not count:
                raise ValueError("input contains no documents")
            target.flush()
            os.fsync(target.fileno())
        # An atomic no-overwrite publication: a racing writer cannot be silently replaced.
        # On Windows os.rename() already refuses to overwrite an existing destination and avoids
        # hard-link restrictions (CreateHardLinkW can fail with WinError 5 in restricted environments).
        if os.name == "nt":
            os.rename(temporary, output)
        else:
            os.link(temporary, output)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"documents": count, "dimensions": dimension, "output": str(output)}
