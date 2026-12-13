"""Rebuild the small, deliberately curated photo preview from the shipped CLIP data.

Run with Python + NumPy when replacing the Open Images collection or preset queries.
The site only needs the committed output. No photo pixels or model files are copied.
"""
import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "public/data/openimages"
ENGINE = ROOT / "src/lib/engine"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    manifest = read(DATA / "manifest.json")
    meta = read(DATA / manifest["files"]["meta"])
    presets = read(ENGINE / "example-vectors.json")
    dim, count = manifest["dim"], manifest["count"]
    # Reverse pipeline/progressive_vectors.py's sequence of PCA blocks.
    vectors = np.zeros((count, dim), dtype=np.float32)
    axes = np.empty((dim, dim), dtype=np.float32)
    with (DATA / manifest["files"]["vectors"]).open("rb") as stream:
        lo = 0
        for stage in manifest["vectors"]["stages"]:
            hi = stage["dims"]
            width = hi - lo
            scales = np.fromfile(stream, "<f4", width)
            axes[lo:hi] = np.fromfile(stream, "<f2", width * dim).reshape(width, dim)
            codes = np.fromfile(stream, "i1", count * width).reshape(count, width)
            vectors[:, lo:hi] = codes * scales
            lo = hi
        assert lo == dim and not stream.read(1)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    sample = []
    used = set()
    for query in read(ENGINE / "example-queries.json"):
        text = np.frombuffer(base64.b64decode(presets[query]), "<f4")
        ranked = np.argsort(-(vectors @ (axes @ text)))
        for photo in [i for i in ranked if i not in used][:4]:
            used.add(photo)
            assert meta["licenses"][meta["license"][photo]] == "https://creativecommons.org/licenses/by/2.0/"
            path = meta["path"][photo].split("/", 1)[1]
            owner = meta["owner"][photo]
            photo_id = path.split("/")[-1].split("_")[0]
            original = owner if owner.startswith("https://") else f"https://www.flickr.com/photos/{owner}/{photo_id}/"
            vector = vectors[photo] @ axes
            codes = np.rint(vector * (127 / np.max(np.abs(vector)))).astype("i1")
            labels = [meta["labelNames"][i] for i in meta["labels"][photo]]
            sample.append(dict(path=path, original=original, author=meta["author"][photo],
                               title=" · ".join(labels) or meta["title"][photo] or "Untitled",
                               vector=base64.b64encode(codes).decode("ascii")))
    (ENGINE / "preview-sample.json").write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
