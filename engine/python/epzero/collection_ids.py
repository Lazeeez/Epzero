"""Versioned collection document metadata; native labels are never reused.

Version 1 is a dense list indexed by label. Version 2 stores only live (label, document ID)
pairs and a monotonic next-label counter. Native bindings transport labels as signed int64.
"""
from __future__ import annotations

LABEL_LIMIT = 1 << 63  # Exclusive bound on usable labels; an exhausted counter may equal it.


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate collection metadata field: {key}")
        result[key] = value
    return result


def decode(value, version):
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unsupported collection metadata version")
    if version == 1:
        if not isinstance(value, list) or len(value) > LABEL_LIMIT:
            raise ValueError("invalid collection document ids")
        next_label = len(value)
        rows = ((label, doc) for label, doc in enumerate(value) if doc is not None)
    else:
        if not isinstance(value, dict) or set(value) != {"next_label", "documents"}:
            raise ValueError("invalid collection document metadata fields")
        next_label, rows = value["next_label"], value["documents"]
        if type(next_label) is not int or not 0 <= next_label <= LABEL_LIMIT or not isinstance(rows, list):
            raise ValueError("invalid collection next_label or documents")
    live, ids = {}, set()
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError("invalid collection label/document pair")
        label, doc = row
        if type(label) is not int or not 0 <= label < next_label or not isinstance(doc, str):
            raise ValueError("invalid collection label or document id")
        if label in live or doc in ids:
            raise ValueError("duplicate collection label or document id")
        live[label] = doc
        ids.add(doc)
    return live, next_label


def encode(live, next_label):
    """Serialize current live labels, in canonical order; size follows live entries, not history."""
    return {"next_label": next_label, "documents": [[label, doc] for label, doc in sorted(live.items())]}
