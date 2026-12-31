import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import epzero
from epzero import ir


def clustered(n, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(20, dim))
    return (centers[rng.integers(0, 20, n)] + 0.3 * rng.normal(size=(n, dim))).astype(np.float32)


WORDS = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "theta"]


@pytest.fixture(scope="module")
def collection():
    vectors = clustered(2000)
    ids = [f"doc-{i}" for i in range(len(vectors))]
    texts = [f"{WORDS[i % 8]} {WORDS[(i // 8) % 8]} item{i}" for i in range(len(vectors))]
    return ir.Collection.build(ids, vectors, texts=texts, metric="l2", seed=1), vectors


def test_duplicate_query_ids_after_normalization(collection):
    c, vectors = collection
    with pytest.raises(ValueError, match="query_ids must be unique"):
        c.retrieve([1, "1"], vectors=vectors[:2])


def test_hybrid_binary_weight_changes_ranking():
    query = np.ones((1, 64), dtype=np.float32)
    vectors = np.vstack([query, query])
    vectors[0, 0] = -0.01  # Best cosine match, one sign differs.
    vectors[1, 0] = 100  # All signs match, poor cosine match.
    c = ir.Collection.build(["dense", "binary"], vectors, texts=["same", "same"], binary=True)
    for weight, first in ((0, "dense"), (10, "binary")):
        run = c.retrieve(["q"], vectors=query, texts=["same"], k=2, mode="hybrid", binary_weight=weight)
        assert run["q"][0][0] == first
    run = c.retrieve(["q"], vectors=query, k=2, mode="hybrid", binary_weight=10)
    assert run["q"][0][0] == "binary"


def test_dense_retrieval_finds_the_document_itself(collection):
    c, vectors = collection
    run = c.retrieve(["q1", "q2"], vectors=vectors[[5, 700]], k=10)
    assert run["q1"][0][0] == "doc-5" and run["q2"][0][0] == "doc-700"
    assert len(run["q1"]) == 10
    scores = [s for _, s in run["q1"]]
    assert scores == sorted(scores, reverse=True)  # higher is better, as TREC expects


@pytest.mark.parametrize("mode", ["dense", "binary"])
def test_distance_pages_ignore_padding_and_retired_labels(mode):
    vectors = clustered(8, dim=64)
    c = ir.Collection.build([str(i) for i in range(8)], vectors, binary=True)
    c.remove(["3", "5"])
    queries = ["a", "b"]
    args = dict(query_ids=queries, vectors=vectors[:2], mode=mode, ef=64)
    full = c.retrieve(k=12, **args)
    page = c.retrieve(k=8, offset=4, **args)
    for q in queries:
        assert {doc for doc, _ in full[q]} == {"0", "1", "2", "4", "6", "7"}
        assert page[q] == full[q][4:]
        assert all(type(score) is float for _, score in page[q])
    assert c.retrieve(k=2, offset=8, **args) == {"a": [], "b": []}


def test_keyword_and_hybrid(collection):
    c, vectors = collection
    keyword = c.retrieve(["q"], texts=["item123"], k=5, mode="keyword")
    assert keyword["q"][0][0] == "doc-123"
    hybrid = c.retrieve(["q"], vectors=vectors[[123]], texts=["item123"], k=5, mode="hybrid")
    assert hybrid["q"][0][0] == "doc-123"
    with pytest.raises(ValueError, match="query texts"):
        c.retrieve(["q"], vectors=vectors[[1]], mode="hybrid")
    with pytest.raises(ValueError, match="mode"):
        c.retrieve(["q"], vectors=vectors[[1]], mode="sparse")


def test_add_replace_remove_and_save(tmp_path):
    everything = clustered(350, seed=2)
    vectors, new = everything[:300], everything[300:]
    c = ir.Collection.build([f"d{i}" for i in range(300)], vectors, texts=["t"] * 300, metric="l2")
    c.add([f"n{i}" for i in range(50)], new, texts=["fresh"] * 50)
    assert len(c) == 350 and "n7" in c
    assert c.retrieve(["q"], vectors=new[[7]], k=1)["q"][0][0] == "n7"
    c.add(["d0"], new[[7]] + 0.001, texts=["moved"])  # replaces d0
    assert len(c) == 350
    assert {d for d, _ in c.retrieve(["q"], vectors=new[[7]], k=2)["q"]} == {"n7", "d0"}
    assert c.remove(["n7", "absent"]) == 1 and "n7" not in c
    assert all(d != "n7" for d, _ in c.retrieve(["q"], vectors=new[[7]], k=20)["q"])
    c.save(tmp_path / "c")
    loaded = ir.Collection.load(tmp_path / "c")
    assert len(loaded) == 349
    assert loaded.retrieve(["q"], vectors=new[[7]], k=1) == c.retrieve(["q"], vectors=new[[7]], k=1)
    with pytest.raises(ValueError, match="unique"):
        ir.Collection.build(["a", "a"], vectors[:2])


@pytest.fixture
def small_collection():
    vectors = np.eye(4, dtype=np.float32)
    index = ir.Index(dim=4, metric="l2", max_elements=32)
    index.add(vectors, labels=np.arange(4, dtype=np.int64))
    text = ir.TextIndex()
    text.add(np.arange(4, dtype=np.int64), ["original", "second", "third", "fourth"])
    return ir.Collection(index, text, ["a", "b", "c", "d"]), vectors


@pytest.mark.parametrize("vectors,texts,error", [
    (np.zeros((1, 3)), ["replacement"], ValueError),
    (np.zeros(4), ["replacement"], ValueError),
    (np.zeros((1, 1, 4)), ["replacement"], ValueError),
    (np.full((1, 4), np.nan), ["replacement"], ValueError),
    (np.full((1, 4), np.inf), ["replacement"], ValueError),
    (np.zeros((1, 4)), [], ValueError),
    (np.zeros((1, 4)), [123], TypeError),
    (np.zeros((1, 4)), ["\ud800"], UnicodeEncodeError),
])
def test_invalid_replacement_preserves_original(small_collection, vectors, texts, error):
    c, original = small_collection
    before = c.retrieve(["q"], vectors=original[[0]], k=4)
    with pytest.raises(error):
        c.add(["a"], vectors, texts=texts)
    assert len(c) == len(c.index) == len(c.text) == 4
    assert c._ids == {0: "a", 1: "b", 2: "c", 3: "d"} and c._next_label == 4
    assert c.retrieve(["q"], vectors=original[[0]], k=4) == before
    assert c.retrieve(["q"], texts=["original"], mode="keyword")["q"][0][0] == "a"


@pytest.mark.parametrize("component", ["index", "text"])
def test_partial_native_add_failure_preserves_original_and_allows_retry(small_collection, tmp_path, component):
    c, vectors = small_collection
    native = getattr(c, component)

    class FailingAdd:
        def __getattr__(self, name):
            return getattr(native, name)

        def add(self, *args, **kwargs):
            if component == "index":
                native.add(args[0][:1], labels=kwargs["labels"][:1])
            else:
                native.add(args[0][:1], args[1][:1])
            raise RuntimeError("injected partial insertion")

    setattr(c, component, FailingAdd())
    with pytest.raises(RuntimeError, match="injected"):
        c.add(["a", "new"], vectors[:2] + 2, texts=["replacement", "newword"])
    setattr(c, component, native)
    assert len(c) == len(c.index) == len(c.text) == 4
    assert "a" in c and "new" not in c
    assert c.retrieve(["q"], vectors=vectors[[0]], k=1)["q"][0][0] == "a"
    assert c.retrieve(["q"], texts=["replacement newword"], mode="keyword")["q"] == []
    # A failed batch can leave unused labels and tombstones; those still round-trip safely.
    c.save(tmp_path)
    c = ir.Collection.load(tmp_path)
    c.add(["a", "new"], vectors[:2] + 2, texts=["replacement", "newword"])
    assert len(c) == len(c.index) == len(c.text) == 5
    assert c.retrieve(["q"], vectors=vectors[[0]] + 2, k=1)["q"][0][0] == "a"
    assert c.retrieve(["q"], texts=["original"], mode="keyword")["q"] == []


@pytest.mark.parametrize("stage", ["vectors", "text", "ids", "publish"])
def test_failed_save_keeps_previous_generation(small_collection, tmp_path, monkeypatch, stage):
    c, vectors = small_collection
    c.save(tmp_path)
    before = (tmp_path / "collection.json").read_bytes()
    c.add(["a"], vectors[[0]] + 2, texts=["replacement"])

    def fail(*args, **kwargs):
        raise OSError("injected interrupted save")

    with monkeypatch.context() as patch:
        if stage in ("vectors", "text"):
            name = "index" if stage == "vectors" else "text"
            native = getattr(c, name)

            class FailingSave:
                def save(self, path):
                    native.save(path)
                    fail()

            patch.setattr(c, name, FailingSave())
        elif stage == "ids":
            patch.setattr(ir.json, "dump", fail)
        else:
            patch.setattr(ir.os, "replace", fail)
        with pytest.raises(OSError, match="injected"):
            c.save(tmp_path)
    assert (tmp_path / "collection.json").read_bytes() == before
    loaded = ir.Collection.load(tmp_path)
    assert loaded.retrieve(["q"], vectors=vectors[[0]], k=1)["q"][0][0] == "a"
    assert loaded.retrieve(["q"], texts=["original"], mode="keyword")["q"][0][0] == "a"
    c.save(tmp_path)
    loaded = ir.Collection.load(tmp_path)
    assert loaded.retrieve(["q"], texts=["original"], mode="keyword")["q"] == []
    assert loaded.retrieve(["q"], texts=["replacement"], mode="keyword")["q"][0][0] == "a"


def test_error_after_publication_loads_complete_new_generation(small_collection, tmp_path, monkeypatch):
    c, vectors = small_collection
    c.save(tmp_path)
    c.add(["a"], vectors[[0]] + 2, texts=["replacement"])
    replace = ir.os.replace

    def publish_then_fail(source, target):
        replace(source, target)
        raise OSError("injected after publication")

    monkeypatch.setattr(ir.os, "replace", publish_then_fail)
    with pytest.raises(OSError, match="after publication"):
        c.save(tmp_path)
    loaded = ir.Collection.load(tmp_path)
    assert loaded.retrieve(["q"], vectors=vectors[[0]] + 2, k=1)["q"][0][0] == "a"
    assert loaded.retrieve(["q"], texts=["replacement"], mode="keyword")["q"][0][0] == "a"


@pytest.mark.parametrize("publication", ["before", "after"])
def test_process_exit_during_save_preserves_a_complete_snapshot(small_collection, tmp_path, publication):
    c, vectors = small_collection
    c.save(tmp_path)
    # Abrupt exit bypasses Python exception handling and cleanup, unlike an injected exception.
    script = """
import os, sys
import numpy as np
import epzero
epzero.__path__.insert(0, sys.argv[3])
import epzero
from epzero import ir
c = ir.Collection.load(sys.argv[1])
c.add(["a"], np.array([[3, 2, 2, 2]], dtype=np.float32), texts=["replacement"])
replace = ir.os.replace
def crash(source, target):
    if sys.argv[2] == "after":
        replace(source, target)
    os._exit(23)
ir.os.replace = crash
c.save(sys.argv[1])
"""
    child = subprocess.run([sys.executable, "-c", script, str(tmp_path), publication,
                            str(Path(ir.__file__).parent)], capture_output=True, text=True, timeout=30)
    assert child.returncode == 23, child.stdout + child.stderr
    loaded = ir.Collection.load(tmp_path)
    query = vectors[[0]] + (2 if publication == "after" else 0)
    word = "replacement" if publication == "after" else "original"
    assert len(loaded) == len(loaded.index) == len(loaded.text) == 4
    assert loaded.retrieve(["q"], vectors=query, k=1)["q"][0][0] == "a"
    assert loaded.retrieve(["q"], texts=[word], mode="keyword")["q"][0][0] == "a"


@pytest.mark.parametrize("has_text", [False, True])
def test_legacy_collection_load_and_upgrade(small_collection, tmp_path, has_text):
    c, vectors = small_collection
    c.remove(["b"])
    c.index.save(str(tmp_path / "vectors.epzero"))
    if has_text:
        c.text.save(str(tmp_path / "text.epzero"))
    (tmp_path / "ids.json").write_text(json.dumps(["a", None, "c", "d"]))
    loaded = ir.Collection.load(tmp_path)
    assert (loaded.text is not None) == has_text
    assert loaded.retrieve(["q"], vectors=vectors[[0]], k=1)["q"][0][0] == "a"
    loaded.add(["new"], vectors[[1]], texts=["newword"] if has_text else None)
    loaded.save(tmp_path)
    assert "new" in ir.Collection.load(tmp_path)


def test_dense_save_does_not_resurrect_previous_text_index(small_collection, tmp_path):
    c, _ = small_collection
    c.save(tmp_path)
    dense = ir.Collection(c.index, None, ["a", "b", "c", "d"])
    dense.save(tmp_path)
    assert ir.Collection.load(tmp_path).text is None


@pytest.mark.parametrize("change", [
    {"version": 3}, {"version": True}, {"generation": "../outside"},
    {"generation": "C:\\outside"}, {"text": "true"},
])
def test_invalid_manifest_is_rejected(small_collection, tmp_path, change):
    c, _ = small_collection
    c.save(tmp_path)
    path = tmp_path / "collection.json"
    manifest = json.loads(path.read_text())
    manifest.update(change)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="manifest"):
        ir.Collection.load(tmp_path)


def test_missing_committed_file_does_not_fall_back_to_legacy(small_collection, tmp_path):
    c, _ = small_collection
    c.index.save(str(tmp_path / "vectors.epzero"))
    c.text.save(str(tmp_path / "text.epzero"))
    (tmp_path / "ids.json").write_text(json.dumps(["a", "b", "c", "d"]))
    c.save(tmp_path)
    manifest = json.loads((tmp_path / "collection.json").read_text())
    (tmp_path / manifest["generation"] / "ids.json").unlink()
    with pytest.raises(FileNotFoundError):
        ir.Collection.load(tmp_path)


@pytest.mark.parametrize("ids", [["a", "a", "c", "d"], ["a"], [1, "b", "c", "d"], {}])
def test_invalid_saved_ids_are_rejected(small_collection, tmp_path, ids):
    c, _ = small_collection
    c.save(tmp_path)
    manifest = json.loads((tmp_path / "collection.json").read_text())
    (tmp_path / manifest["generation"] / "ids.json").write_text(json.dumps(ids))
    with pytest.raises(ValueError, match="collection"):
        ir.Collection.load(tmp_path)


def test_run_files_round_trip(tmp_path):
    run = {"1": [("a", 3.0), ("b", 2.5)], "2": [("c", -0.1)]}
    ir.write_run(run, tmp_path / "run.txt", tag="test")
    lines = (tmp_path / "run.txt").read_text().splitlines()
    assert lines[0] == "1 Q0 a 1 3 test"
    assert ir.read_run(tmp_path / "run.txt") == run
    with pytest.raises(ValueError):
        ir.write_run(run, tmp_path / "x.txt", tag="two words")


def test_qrels_formats(tmp_path):
    (tmp_path / "trec.txt").write_text("1 0 a 2\n1 0 b 0\n2 0 c 1\n")
    (tmp_path / "beir.tsv").write_text("query-id\tcorpus-id\tscore\n1\ta\t2\n1\tb\t0\n2\tc\t1\n")
    expected = {"1": {"a": 2, "b": 0}, "2": {"c": 1}}
    assert ir.read_qrels(tmp_path / "trec.txt") == expected == ir.read_qrels(tmp_path / "beir.tsv")


def test_run_precision_does_not_reverse_relevance(tmp_path):
    run = {"q": [("a", 0.12345644), ("z", 0.12345641)]}
    qrels = {"q": {"a": 1, "z": 0}}
    path = tmp_path / "close-scores.run"
    ir.write_run(run, path)
    loaded = ir.read_run(path)
    assert loaded == run
    assert ir.evaluate(loaded, qrels, ["nDCG@1"])["nDCG@1"] == 1


@pytest.mark.parametrize("value", ["0.5", "nan", "inf", "-inf"])
def test_fractional_and_nonfinite_qrels_rejected(tmp_path, value):
    path = tmp_path / "qrels"
    path.write_text(f"q 0 d {value}\n")
    with pytest.raises(ValueError, match="finite integer"):
        ir.read_qrels(path)


def test_explicit_evaluation_populations():
    run = {"q": [("a", 1)]}
    qrels = {"q": {"a": 1}, "zero": {"a": 0}}
    assert ir.evaluate(run, qrels)["MAP"] == 1
    assert ir.evaluate(run, qrels, population="judged")["MAP"] == 0.5
    result = ir.evaluate(run, qrels, population="explicit", query_ids=["q", "zero", "unjudged"])
    assert result["MAP"] == pytest.approx(1 / 3)
    assert result["R@100"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="exactly"):
        ir.evaluate(run, qrels, query_ids=["q"])
    with pytest.raises(ValueError, match="unique"):
        ir.evaluate(run, qrels, population="explicit", query_ids=["q", "q"])


def test_measures_by_hand():
    qrels = {"q": {"a": 2, "b": 1, "c": 0}, "none": {"x": 0}}
    run = {"q": [("z", 3), ("a", 2), ("c", 1), ("b", 0)]}
    m = ir.evaluate(run, qrels, ["nDCG@10", "MAP", "MRR@10", "R@2", "P@2"])
    idcg = 2 + 1 / math.log2(3)
    assert m["nDCG@10"] == pytest.approx((2 / math.log2(3) + 1 / math.log2(5)) / idcg)
    assert m["MAP"] == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert m["MRR@10"] == pytest.approx(0.5)
    assert m["R@2"] == pytest.approx(0.5) and m["P@2"] == pytest.approx(0.5)
    # A judged query missing from the run scores 0; one with nothing relevant is not counted.
    assert ir.evaluate({}, qrels)["nDCG@10"] == 0.0
    assert set(ir.evaluate(run, qrels, per_query=True)["MAP"]) == {"q"}


def test_measures_match_trec_eval():
    pytrec_eval = pytest.importorskip("pytrec_eval")
    rng = np.random.default_rng(4)
    docs = [f"d{i}" for i in range(60)]
    qrels = {f"q{i}": {d: int(rng.integers(0, 3)) for d in rng.choice(docs, 15, replace=False)} for i in range(30)}
    qrels = {q: j for q, j in qrels.items() if any(r > 0 for r in j.values())}
    run = {}
    for q in qrels:
        ranked = rng.choice(docs, 40, replace=False)
        run[q] = [(d, float((40 - i) // 3)) for i, d in enumerate(ranked)]  # ties, broken as trec_eval does
    ours = ir.evaluate(run, qrels, ["nDCG@10", "MAP", "R@20", "P@5"], per_query=True)
    theirs = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "map", "recall.20", "P.5"}).evaluate(
        {q: dict(r) for q, r in run.items()})
    for q in qrels:
        assert ours["nDCG@10"][q] == pytest.approx(theirs[q]["ndcg_cut_10"])
        assert ours["MAP"][q] == pytest.approx(theirs[q]["map"])
        assert ours["R@20"][q] == pytest.approx(theirs[q]["recall_20"])
        assert ours["P@5"][q] == pytest.approx(theirs[q]["P_5"])


def test_load_beir(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        "\n".join(json.dumps(d) for d in [{"_id": "1", "title": "T", "text": "body"}, {"_id": 2, "text": "two"}]) + "\n")
    (tmp_path / "queries.jsonl").write_text(
        "\n".join(json.dumps(q) for q in [{"_id": "a", "text": "first"}, {"_id": "b", "text": "unjudged"}]) + "\n")
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\na\t1\t1\n")
    corpus, queries, qrels = ir.load_beir(tmp_path)
    assert corpus == {"1": "T body", "2": "two"}
    assert queries == {"a": "first"} and qrels == {"a": {"1": 1}}


def test_retrieve_validates_params_and_gates_modalities(tmp_path):
    vecs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    mvs = [np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)]
    col_no_mv = ir.Collection.build(["a", "b"], vecs, texts=["alpha", "beta"], metric="cosine")
    with pytest.raises(ValueError, match="multivector_queries"):
        col_no_mv.retrieve(["q"], vectors=vecs[:1], multivector_queries=[mvs[0]], mode="dense", k=1)
    for bad in ({"k": 0}, {"k": True}, {"rrf_k": -1.0}, {"rrf_k": float("nan")},
                {"weights": (float("nan"), 1.0)}, {"binary_weight": float("nan")}, {"sparse_weight": -0.5}):
        with pytest.raises(ValueError):
            col_no_mv.retrieve(["q"], vectors=vecs[:1], mode="dense", **bad)

    # mode="dense" + multivector_queries must NOT leak texts into fusion.
    col_mv = ir.Collection.build(["a", "b"], vecs, texts=["alpha", "beta"], multivectors=mvs, metric="cosine")
    res = col_mv.retrieve(["q"], vectors=vecs[:1], texts=["beta"], multivector_queries=[mvs[0]], mode="dense", k=1)
    assert res["q"][0][0] == "a"

    # Empty run precision measure without @cut returns 0.0 rather than ZeroDivisionError.
    assert ir.evaluate({}, {"q": {"a": 1}}, ["P"])["P"] == 0.0

    # Database checkpoint_mb validation + requantize + Index.add_int8 auto-grow.
    with pytest.raises(ValueError, match="checkpoint_mb"):
        epzero.Database.open(tmp_path / "bad1", dim=4, checkpoint_mb=-1.0)
    with pytest.raises(ValueError, match="checkpoint_mb"):
        epzero.Database.open(tmp_path / "bad2", dim=4, checkpoint_mb=float("nan"))

    rng = np.random.default_rng(7)
    idx_i8 = epzero.Index(dim=8, metric="l2", max_elements=4)
    i8_vecs = rng.integers(-100, 100, size=(20, 8), dtype=np.int8)
    idx_i8.add_int8(i8_vecs)
    assert len(idx_i8) == 20 and idx_i8.capacity >= 20

    base = rng.standard_normal((32, 8)).astype(np.float32)
    with ir.Collection.open(str(tmp_path / "dur_sq8"), dim=8, metric="l2", quantization="sq8") as dcol:
        dcol.train(base[:16])
        dcol.add([f"d{i}" for i in range(16)], base[:16])
        dcol.add([f"d{i}" for i in range(16, 32)], base[16:] + 6.0)
        rep = dcol.requantize(refine=True)
        assert rep["code_error_before"] > rep["code_error_after"]
