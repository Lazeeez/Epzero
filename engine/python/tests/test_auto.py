import warnings

import numpy as np
import pytest

import epzero


def test_growth_refinement_tracks_each_new_tail_once():
    data = np.random.default_rng(31).normal(size=(500, 16)).astype(np.float32)
    idx = epzero.build(data[:200], M=8, ef_construction=40, threads=1, quantization="none")
    idx.add(data[200:400])
    first = epzero.auto_maintain(idx, threads=1)
    assert "refined_links" in first["actions"] and 200 <= first["refined_nodes"] <= 400
    assert epzero.auto_maintain(idx, threads=1)["refined_nodes"] == 0
    idx.add(data[400:450])
    assert epzero.auto_maintain(idx, threads=1)["refined_nodes"] == 0
    idx.add(data[450:])
    next_pass = epzero.auto_maintain(idx, threads=1)
    assert "refined_links" in next_pass["actions"] and 100 <= next_pass["refined_nodes"] <= 500
    assert epzero.auto_maintain(idx, threads=1)["actions"] == []


def test_maintenance_compacts_collection_sidecars_and_checks_queries_first(tmp_path):
    ids = [str(i) for i in range(20)]
    vectors = np.random.default_rng(18).normal(size=(20, 4)).astype(np.float32)
    with epzero.Collection.open(tmp_path, dim=4, text=True, sparse=True, multivector_dim=4) as col:
        col.add(ids, vectors, texts=ids, sparse_vectors=[([1], [1])] * 20, multivectors=vectors[:, None, :])
        col.remove(ids[:10])
        with pytest.raises(ValueError, match="queries"):
            epzero.auto_maintain(col, queries=[[1, 0]])
        assert col.index.deleted_count == 10
        report = epzero.auto_maintain(col)
        assert "compacted" in report["actions"] and report["index"] is col.index
        assert col.sparse.storage_stats["document_slots"] == 10
        assert (tmp_path / "docs.wal").stat().st_size == 0
    with epzero.Collection.open(tmp_path) as col:
        assert len(col.sparse) == len(col.multivector) == len(col) == 10
        assert col.maintain()["actions"] == []


def clustered(n, dim, latent, seed=0):
    """Rows near a `latent`-dimensional subspace: most of the variance in few directions."""
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(latent, dim))
    centers = rng.normal(size=(30, latent))
    x = centers[rng.integers(0, 30, n)] + 0.4 * rng.normal(size=(n, latent))
    return (x @ basis + 0.05 * rng.normal(size=(n, dim))).astype(np.float32)


def recall(index, base, queries, k):
    truth = np.argsort(((queries[:, None, :] - base[None, :, :]) ** 2).sum(-1), axis=1)[:, :k]
    found, _ = index.search(queries, k=k)
    return np.mean([len(set(f) & set(t)) / k for f, t in zip(found, truth)])


def test_plan_keeps_short_vectors_whole():
    p = epzero.plan(clustered(2000, 64, 8))
    assert p.nav_dim == 0 and p.quantization == "sq8" and p.refine and p.fast_build
    assert "below" in p.reasons["nav_dim"]
    assert p.ef is None and p.prefetch is None  # measured when building


def test_plan_walks_on_directions_when_few_hold_the_variance():
    p = epzero.plan(clustered(3000, 512, 16))
    assert 0 < p.nav_dim <= 512 // 4 and p.nav_dim % 32 == 0
    assert p.rerank > 0 and p.rerank_z > 0 and p.fill_after


def test_plan_skips_directions_when_variance_is_spread():
    rng = np.random.default_rng(1)
    p = epzero.plan(rng.normal(size=(3000, 512)).astype(np.float32))
    assert p.nav_dim == 0 and "only" in p.reasons["nav_dim"]


def test_settings_override_the_plan_and_are_marked():
    p = epzero.plan(clustered(2000, 64, 8), refine=False, M=24, ef=50)
    assert not p.refine and p.M == 24 and p.ef == 50
    assert p.reasons["refine"] == "set by you"
    with pytest.raises(TypeError, match="unknown settings: nav"):
        p.replace(nav=3)
    with pytest.raises(TypeError, match="unknown settings"):
        epzero.plan(clustered(100, 8, 4), refin=False)


def test_nav_rotate_is_kept_and_rotates_only_with_directions(tmp_path):
    rows = clustered(3100, 512, 16)
    base, queries = rows[:3000], rows[3000:]
    plain = epzero.build(base, nav_dim=128, code_bits=4, ef=64, nav_rotate=False, threads=4)
    turned = epzero.build(base, nav_dim=128, code_bits=4, ef=64, nav_rotate=True, threads=4)
    assert turned.plan.nav_rotate and turned.plan.reasons["nav_rotate"] == "set by you"
    assert not plain.plan.nav_rotate and plain.plan.reasons["nav_rotate"] == "set by you"
    default4 = epzero.plan(base, nav_dim=128, code_bits=4)  # 4-bit walks rotate unless told otherwise
    assert default4.nav_rotate and default4.reasons["nav_rotate"].startswith("on: ")
    default8 = epzero.plan(base, nav_dim=128)
    assert not default8.nav_rotate and default8.reasons["nav_rotate"].startswith("off: 8-bit")
    assert recall(turned, base, queries, 10) >= recall(plain, base, queries, 10) - 0.02
    path = tmp_path / "turned.epz"
    turned.save(str(path))
    again = epzero.Index.load(str(path))
    assert np.array_equal(again.search(queries, k=10, ef=64)[0], turned.search(queries, k=10, ef=64)[0])
    short = epzero.plan(clustered(2000, 64, 8), nav_rotate=True)  # no directions: nothing to rotate
    assert short.nav_dim == 0 and not short.nav_rotate and short.reasons["nav_rotate"].startswith("off")


def test_build_reaches_the_recall_target():
    rows = clustered(4100, 48, 12)
    base, queries = rows[:4000], rows[4000:]  # unseen rows of the same distribution
    index = epzero.build(base, recall=0.95, threads=4)
    plan = index.plan
    assert plan.ef is not None and plan.prefetch is not None
    assert plan.measured["recall at calibration"] >= 0.95
    assert recall(index, base, queries, 10) >= 0.93  # unseen queries: close to the target
    assert len(index) == len(base) and 5 in index


def test_build_with_directions():
    base = clustered(3000, 512, 16)
    index = epzero.build(base, threads=4)
    assert index.plan.nav_dim > 0 and index.profile["rerank"] > 0
    assert index.plan.measured["recall at calibration"] >= 0.95


def test_explicit_settings_skip_calibration_and_tuning():
    base = clustered(2000, 32, 8)
    index = epzero.build(base, ef=40, prefetch=(4, 1), refine=False, threads=2)
    assert index.plan.ef == 40 and index.plan.prefetch == (4, 1) and not index.plan.refine
    assert "recall at calibration" not in index.plan.measured
    assert index.prefetch == (4, 1)


def test_a_plan_can_be_edited_and_built():
    base = clustered(2000, 32, 8)
    p = epzero.plan(base).replace(rerank=40, recall=0.9)
    index = epzero.build(base, plan=p, threads=2)
    assert index.plan.rerank == 40 and index.plan.recall == pytest.approx(0.9)
    assert index.plan.reasons["rerank"] == "set by you"


def test_search_uses_the_profile_unless_told_otherwise():
    base = clustered(2000, 32, 8)
    index = epzero.build(base, threads=2, k=5)
    labels, _ = index.search(base[:3])
    assert labels.shape == (3, 5)
    labels, _ = index.search(base[:3], k=20, ef=100)
    assert labels.shape == (3, 20)


def test_hand_built_index_keeps_the_old_defaults():
    base = clustered(500, 16, 4)
    index = epzero.Index(dim=16, max_elements=500)
    index.add(base)
    assert index.profile["ef"] == 64 and index.profile["k"] == 10 and index.profile["notes"] == {}
    assert index.search(base[:2])[0].shape == (2, 10)


def test_save_and_load_keep_the_settings(tmp_path):
    base = clustered(2000, 32, 8)
    index = epzero.build(base, threads=2, recall=0.9)
    path = str(tmp_path / "auto.epz")
    index.save(path)
    loaded = epzero.Index.load(path)
    assert loaded.plan == index.plan and loaded.plan.reasons == index.plan.reasons
    assert loaded.prefetch == index.prefetch  # the same machine
    assert np.array_equal(loaded.search(base[:20])[0], index.search(base[:20])[0])


def test_custom_labels_and_capacity():
    base = clustered(1000, 32, 8)
    labels = np.arange(1000, dtype=np.int64) * 3 + 7
    index = epzero.build(base, labels=labels, capacity=1500, threads=2)
    found, _ = index.search(base[:1], k=1)
    assert found[0, 0] == 7
    index.add(clustered(400, 32, 8, seed=3), labels=np.arange(400) + 10_000)
    assert len(index) == 1400


def test_calibration_holds_rows_out_of_the_graph_then_adds_them():
    base = clustered(3000, 48, 12)
    index = epzero.build(base, threads=2)
    assert len(index) == len(base)
    found, _ = index.search(base, k=1)
    assert np.mean(found[:, 0] == np.arange(len(base))) > 0.99  # every row, held out or not, is in


def test_calibration_on_your_queries():
    rows = clustered(3200, 48, 12)
    base, queries = rows[:3000], rows[3000:]
    index = epzero.build(base, queries=queries, recall=0.9, threads=2)
    assert "your queries" in index.plan.reasons["ef"]
    assert recall(index, base, queries, 10) >= 0.9
    with pytest.raises(ValueError):
        epzero.build(base, queries=queries[:, :10])


def test_bad_input():
    with pytest.raises(ValueError):
        epzero.build(np.zeros((0, 8), dtype=np.float32))
    with pytest.raises(ValueError):
        epzero.build(np.zeros((10, 8), dtype=np.float32), recall=1.5)
    with pytest.raises(ValueError):
        epzero.build(np.ones((10, 8), dtype=np.float32), quantization="sq9")


def test_machine_is_named():
    assert "/" in epzero.machine()


def test_explain_and_trace_use_the_profile():
    base = clustered(3000, 512, 16)
    index = epzero.build(base, threads=4)
    assert index.plan.nav_dim > 0
    labels, _ = index.search(base[:20], k=1)
    hit = int(np.sum(labels[:, 0] == np.arange(20)))
    explained = [index.explain(base[i], 1, i)["cause"] for i in range(20)]
    assert explained.count("returned") == hit  # the same search as search() runs
    assert index.trace(base[0], k=1)["results"][0][0] == labels[0, 0]


def test_recalibrate_and_health_after_growth():
    rows = clustered(8300, 32, 8)
    base, more, queries = rows[:2000], rows[2000:8000], rows[8000:]
    index = epzero.build(base, capacity=8000, threads=2)
    assert index.health()["advice"] == []
    index.add(more, labels=np.arange(2000, 8000), recalibrate=False)  # keep the stale beam to test the advice
    health = index.health()
    assert health["growth"] == pytest.approx(3.0) and "recalibrate" in health["advice"][0]
    result = index.recalibrate(queries, threads=2)
    assert result["recall"] >= 0.95 and index.profile["ef"] == result["ef"]
    assert index.plan.reasons["ef"].startswith("recalibrated") and index.health()["advice"] == []
    assert recall(index, np.vstack([base, more]), queries, 10) >= 0.93


def test_requantize_after_drift():
    rows = clustered(6300, 32, 8)
    base, more, queries = rows[:3000], rows[3000:6000].copy(), rows[6000:].copy()
    shift = np.where(np.arange(32) % 2 == 0, 4 * rows.std(), 0).astype(np.float32)  # later rows drift
    more += shift
    queries += shift
    index = epzero.build(base, capacity=6000, threads=2)
    assert index.health()["code_error"] < 0.001
    index.add(more, labels=np.arange(3000, 6000))
    health = index.health()
    assert health["code_error"] > 0.01 and any(a.startswith("requantize()") for a in health["advice"])
    result = index.requantize(threads=2)
    assert result["code_error_before"] > 0.01 and result["code_error_after"] < 0.001
    assert not any(a.startswith("requantize()") for a in index.health()["advice"])
    index.recalibrate(queries, threads=2)
    assert recall(index, np.vstack([base, more]), queries, 10) >= 0.93
    with pytest.raises(Exception, match="SQ8"):
        epzero.build(base, quantization="none").requantize()


def test_recall_guard_starts_from_the_profile():
    base = clustered(3000, 32, 8)
    index = epzero.build(base, recall=0.9, threads=2)
    guard = epzero.RecallGuard(index, sample_rate=1.0, min_samples=10**9)
    guard.search(base[:5], k=10)
    guard.drain()
    report = guard.report()
    assert report[0]["ef"] == index.profile["ef"]


def test_get_vector():
    base = clustered(100, 16, 4)
    index = epzero.build(base, threads=1)
    assert np.allclose(index.get_vector(5), base[5], atol=1e-6)
    with pytest.raises(KeyError):
        index.get_vector(1000)


def test_four_bit_codes_only_when_asked():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(3000, 160)).astype(np.float32)  # 160 codes: enough for 4 bits to be worth trying
    assert epzero.plan(base).reasons["code_bits"].startswith("8: set code_bits=4")
    measured = epzero.plan(base, measure_code_bits=True)
    assert measured.measure_code_bits and measured.reasons["code_bits"].startswith("8 or 4")
    assert epzero.plan(base, code_bits=4).reasons["code_bits"] == "set by you"


def test_half_vectors_only_when_asked():
    base = clustered(3000, 64, 12)
    assert not epzero.plan(base).half_vectors
    index = epzero.build(base, half_vectors=True, threads=2)
    assert index.plan.half_vectors and index.params["half_vectors"]
    assert index.plan.measured["recall at calibration"] >= 0.95
    plain = epzero.Index(dim=64, quantization="sq8", half_vectors=True, max_elements=3000)
    plain.train(base)
    plain.add(base)
    assert plain.search(base[:1], k=1)[0][0, 0] == 0


def test_check_queries_tells_shifted_queries_apart():
    rows = clustered(5200, 48, 12)
    base, alike = rows[:5000], rows[5000:]
    index = epzero.build(base, threads=2)
    same = index.check_queries(alike)
    assert not same["shifted"] and 0.7 < same["ratio"] < 1.3 and same["advice"] == []
    shifted = index.check_queries(alike + 4.0 * np.random.default_rng(3).normal(size=alike.shape).astype(np.float32))
    assert shifted["shifted"] and shifted["ratio"] > 1.5 and "recalibrate" in shifted["advice"][0]
    calibrated = epzero.build(base, queries=alike, threads=2)  # already calibrated on queries: no advice
    assert calibrated.check_queries(alike + 4.0)["advice"] == []


def test_search_warns_once_when_queries_look_unlike_the_data(tmp_path):
    rows = clustered(5200, 48, 12)
    base, alike = rows[:5000], rows[5000:]
    shifted = alike + 4.0 * np.random.default_rng(3).normal(size=alike.shape).astype(np.float32)

    def warnings_from(index, queries, one_by_one=False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for part in (queries if one_by_one else [queries, queries]):
                index.search(np.atleast_2d(part), k=5)
        return [str(w.message) for w in caught]

    index = epzero.build(base, threads=2)
    index.save(str(tmp_path / "index.bin"))
    found = warnings_from(index, shifted)
    assert len(found) == 1 and "queries=sample" in found[0]
    assert warnings_from(epzero.Index.load(str(tmp_path / "index.bin")), shifted[:100], one_by_one=True)  # survives a save
    assert warnings_from(epzero.build(base, threads=2), alike) == []
    assert warnings_from(epzero.build(base, queries=shifted, threads=2), shifted) == []  # calibrated on them
    fixed = epzero.build(base, threads=2)
    fixed.recalibrate(shifted)
    assert warnings_from(fixed, shifted) == []
    by_hand = epzero.Index(dim=48, max_elements=5000)  # nothing was calibrated, so nothing is misleading
    by_hand.add(base)
    assert warnings_from(by_hand, shifted) == []


def _clustered(n, dim, seed):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(64, dim)).astype(np.float32)
    return (centers[rng.integers(0, 64, n)] + 0.3 * rng.normal(size=(n, dim))).astype(np.float32)


def test_growth_recalibrates_the_beam_on_new_rows():
    data = _clustered(9000, 32, 7)
    idx = epzero.build(data[:1000], threads=2)
    assert idx.profile["calibrated_size"] == 1000
    idx.add(data[1000:1500])  # 1.5x: not yet due
    assert idx.profile["calibrated_size"] == 1000
    idx.add(data[1500:9000])  # past twice the calibrated size
    assert idx.profile["calibrated_size"] >= 8500
    assert "when the index grew from 1000" in idx.plan.reasons["ef"]
    assert len(idx) == 9000 and all(idx.get_vector(i) is not None for i in (1500, 1501, 8999))
    assert idx.profile["recall_measured"] >= 0.95

    kept = epzero.build(data[:1000], threads=2)
    kept.add(data[1000:9000], recalibrate=False)
    assert kept.profile["calibrated_size"] == 1000

    fixed = epzero.build(data[:1000], ef=40, threads=2)
    fixed.add(data[1000:9000])
    assert fixed.plan.ef == 40 and fixed.profile["calibrated_size"] in (0, 1000)

    small = epzero.build(data[:1000], threads=2)
    for start in range(1000, 2400, 100):  # batches too small to hold rows back
        small.add(data[start:start + 100])
    assert small.profile["calibrated_size"] == 1000


def test_recalibration_keeps_the_growth_refinement_tail():
    """Recalibrating after growth, automatically or by hand, must not mark the grown tail as refined."""
    data = np.random.default_rng(32).normal(size=(2400, 16)).astype(np.float32)
    for manual in (False, True):
        idx = epzero.build(data[:600], M=8, ef_construction=40, threads=1, quantization="none")
        idx.add(data[600:2400], recalibrate=not manual)
        if manual:
            idx.recalibrate(data[:200], threads=1)
        assert idx.profile["calibrated_size"] >= 1900
        report = epzero.auto_maintain(idx, threads=1)
        assert "refined_links" in report["actions"] and report["refined_nodes"] >= 1800, (manual, report)
        assert epzero.auto_maintain(idx, threads=1)["refined_nodes"] == 0


def test_maintenance_dry_run_plans_without_changing_anything():
    data = np.random.default_rng(33).normal(size=(1600, 16)).astype(np.float32)
    idx = epzero.build(data[:400], M=8, ef_construction=40, threads=1, quantization="none")
    idx.add(data[400:1600], recalibrate=False)
    for label in range(0, 300):
        idx.remove(label)
    plan = epzero.auto_maintain(idx, threads=1, dry_run=True)
    assert plan["actions"] == [] and len(idx) == 1300 and idx.deleted_count == 300
    planned = {step["action"]: step for step in plan["planned"]}
    assert planned["compacted"]["tombstones"] == 300
    assert planned["refined_links"]["tail_nodes"] == 1200
    assert epzero.auto_maintain(idx, threads=1, dry_run=True)["planned"] == plan["planned"]  # still pending
    done = epzero.auto_maintain(idx, threads=1)
    assert "compacted" in done["actions"]


def test_recall_guard_reports_its_coverage():
    data = clustered(3000, 16, 9)
    index = epzero.build(data[:2800], threads=1)
    guard = epzero.RecallGuard(index, sample_rate=0.5, min_samples=10**9)
    guard.search(data[2800:], k=5)
    guard.drain()
    cov = guard.coverage()
    assert cov["observed"] == 200 and 60 <= cov["checked"] + cov["dropped"] <= 140


@pytest.mark.parametrize("settings", [
    {"quantization": "none"},
    {"quantization": "sq8"},
    {"quantization": "sq8", "nav_dim": 32},
    {"quantization": "sq8", "nav_dim": 32, "code_bits": 4},
    {"quantization": "sq8", "half_vectors": True},
])
def test_memory_estimate_matches_a_filled_index(settings):
    n, dim = 6000, 64
    data = clustered(n, dim, 16, 3)
    idx = epzero.Index(dim=dim, max_elements=n, M=12, **settings)
    if settings["quantization"] != "none":
        idx.train(data)
    idx.add(data)
    est = epzero.estimate_memory(n, dim, M=12, **settings)
    assert abs(est["index_bytes"] - idx.memory_bytes) / idx.memory_bytes < 0.05, (est, idx.memory_bytes)
    assert est["compaction_peak_bytes"] == 2 * est["index_bytes"]
    assert est["build_peak_bytes"] == est["index_bytes"] + n * dim * 4
    assert epzero.estimate_memory(n, dim, M=12, capacity=2 * n, **settings)["index_bytes"] > est["index_bytes"]


def test_bounded_growth_resumes_after_snapshot(tmp_path):
    data = np.random.default_rng(46).normal(size=(1600, 16)).astype("f")
    idx = epzero.build(data[:400], M=8, ef_construction=40, threads=1, quantization="none")
    idx.add(data[400:])
    assert idx._growth_tail(.25) == 1200
    path = str(tmp_path / "graph")
    for remaining in (1200, 700, 200, 0):
        idx.save(path)
        idx = epzero.Index.load(path)
        assert idx._growth_tail(.25) == remaining
        plan = epzero.auto_maintain(idx, threads=1, max_refine_nodes=500, dry_run=True)
        if remaining:
            assert plan["planned"][0]["slot_limit"] == min(remaining, 500)
        done = epzero.auto_maintain(idx, threads=1, max_refine_nodes=500)
        assert done["refined_nodes"] == min(remaining, 500)
        assert done["remaining_tail"] == max(remaining - 500, 0)


def test_compaction_preflight_and_invalid_limits_are_read_only(tmp_path):
    data = np.random.default_rng(47).normal(size=(40, 16)).astype("f")
    ids = list(map(str, range(40)))
    with epzero.Collection.open(tmp_path, dim=16) as col:
        col.add(ids, data)
        col.remove(ids[:12])
        for bad in (-1, 1.5, True, 2**80):
            with pytest.raises(ValueError):
                col.maintain(max_refine_nodes=bad)
        report = col.maintain(max_compaction_bytes=0)
        assert report["actions"] == [] and report["deferred"] == ["max_compaction_bytes"]
        assert report["planned"][0]["estimated_copy_bytes"] > 0
        assert col.index.deleted_count == 12
