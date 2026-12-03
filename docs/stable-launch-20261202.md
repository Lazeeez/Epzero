# Epzero stable-release and public-benchmark plan

Status checked 3 December 2026. `epzero==1.0.0` (`Production/Stable`) is now published on PyPI (`v1.0.0`). Public benchmark acceptance and independent execution remain external outcomes, not tasks that can be marked complete by running our own scripts.

## Release scope

Target 1.0 is the embedded Python vector-search library and local collection CLI. The distributed cluster, browser demonstration and research-only algorithms are separate experimental surfaces. A library release does not certify a managed database service, cluster consistency under every failure, or a latency SLA.

The existing collection PR (`3ead9888`) and stable contract PR (`fdc7ea7f`) have been merged onto `main`, followed by engine/SIMD optimizations, concurrency/durability/cluster bug fixes, adapter cleanups (`9961d521`), and docs/website updates (`fc862baa`). `v1.0.0` has been tagged and published to PyPI (`Production/Stable`). Next: run PACE `1.0.0` server benchmarks and VIBE Singularity container validation against the published `epzero==1.0.0` wheel, then submit the upstream VIBE PR.

## Work remaining

| Deliverable | Current evidence | Completion condition |
| --- | --- | --- |
| Product changes | Released on PyPI as `epzero==1.0.0` (`v1.0.0`); multi-OS CI and wheels green | Done for `1.0.0`. |
| Public API and persistence contract | Published on `main` (`docs/python-1.0-contract.md`) with migration and compatibility tests | Done for `1.0.0`. |
| Stable metadata | `epzero==1.0.0` (`Production/Stable`) live on PyPI | Done for `1.0.0`. |
| Distribution validation | `v1.0.0` wheels and sdist built, validated via `verify_sdist.py --tag v1.0.0`, and published | Done for `1.0.0`. |
| Benchmark disclosures | Updated across README, PyPI README, BENCHMARKS.md, and website (`epzero.dev`) | Keep distinguishing maintainer-run, submitted, and independent evidence as `1.0.0` PACE runs land. |
| VIBE adapter | Pinned to `epzero==1.0.0` (`vibe/epzero/image.def` and `public-benchmark.yml`); `check_walk=True` on OOD + zero-copy `query()`; 6/6 upstream runner tests green | Run Singularity validation on PACE (`scripts/pace/vibe-images.sbatch` + `vibe.sbatch`), attach results to PR, and submit upstream PR. |
| Public performance evidence | Maintainer PACE runs (`0.5`/`0.6`) + local Windows A/B runs (`1.0.0`) | Run `scripts/pace/round16-1.0.sh` on PACE, publish reproducible `1.0.0` JSON outputs, hardware and failures; label who ran them. |
| General availability | `v1.0.0` published on PyPI and website updated | Create GitHub Release notes for `v1.0.0` if not yet published. |

## Public benchmark priorities

[VIBE](https://github.com/vector-index-bench/vibe) is the first submission target. Its [new-method guide](https://github.com/vector-index-bench/vibe/blob/main/docs/new_method.md) accepts algorithm contributions, generally one implementation per algorithm; another implementation needs a significant addition such as quantization. Present Epzero's quantized traversal and full-vector reranking precisely. Acceptance is a maintainer decision. An integration PR is not a published ranking.

[ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks) now states it is no longer actively maintained and recommends VIBE. Retain the legacy adapter for reproduction rather than treating it as the primary submission route. Big-ANN's streaming and filtered workloads are a subsequent research/system evaluation target; VIBE's static index results do not validate those features.

The updated VIBE adapter now pins released `epzero==1.0.0`. It builds and searches with one thread, records the package version and stored plan, and explicitly records actual build/query thread limits because the stored plan's `threads` field is a reload default, not provenance. OOD learning is limited to a fixed 1,000-query sample supplied by VIBE with `check_walk=True`; the evaluation query set is not passed to fitting, and a subsequent ordinary fit clears this learning state. Do not attribute historical `0.5`/`0.6` timings to `1.0.0`.

Use VIBE commit `f6618700f07c6b78d146ec90abaf69c42b75b16c` for the first validation. Initial public workload coverage should include AGNews (text, Euclidean), ImageNet-CLIP (normalized image vectors), and LAION-CLIP (OOD text-to-image). Preserve the declared parameter grid and k=100; k=10 is a separately labeled run. No test-query tuning or selected-only reporting. These datasets have already informed development, so this is benchmark integration, not untouched scientific confirmation.

The six local tests exercise all four metric mappings through the real upstream query runner, exact-neighbor sanity checks, nonmutation, learning-state reset, and HDF5 metadata. They are synthetic correctness checks, not throughput results. Local Docker is unavailable; container execution still needs CI or PACE.

## Release gates

1. Freeze the stable public API and persistence contract; disclose legacy migration and experimental surfaces.
2. Assemble final source with no research payload, development data or credentials. Build all supported wheels and source distribution from this source; retain artifact hashes.
3. Pass native sanitizers/fuzzing, Python integrations, released-0.6.0 compatibility and documented local CLI workflows. Failures or missing platform coverage remain explicit.
4. Validate benchmark integration and publish reproducible maintainer evidence. Independent leaderboard inclusion is tracked separately and never implied by a local run.
5. Review the concrete release diff, changelog, migration instructions and artifact receipts. Publish the matching version/tag and update the live site without relabeling historical results.

Research experiments 7458177, 7478691, 7478692 and 7478693 are separate from these library release gates. They remain necessary for the pending paper's claims, not for ordinary collection persistence and ingestion functionality.
