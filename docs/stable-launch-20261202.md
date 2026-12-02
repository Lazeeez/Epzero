# Epzero stable-release and public-benchmark plan

Status checked 3 December 2026. The public package is still 0.6.0 Beta. A release branch is preparation, not publication. Public benchmark acceptance and independent execution are external outcomes, not tasks that can be marked complete by running our own scripts.

## Release scope

Target 1.0 is the embedded Python vector-search library and local collection CLI. The distributed cluster, browser demonstration and research-only algorithms are separate experimental surfaces. A library release does not certify a managed database service, cluster consistency under every failure, or a latency SLA.

The existing collection PR adds atomic generation publication, stable document IDs, compaction, local ingestion and migration coverage. Its exact commit passed 20 wheel builds and the source suite, plus 10 PR checks. The final 1.0 source and artifacts must pass their own release run before publishing.

## Work remaining

| Deliverable | Current evidence | Completion condition |
| --- | --- | --- |
| Product changes | PR #1; all checks green | Reviewed final release source includes the changes. |
| Public API and persistence contract | Existing implementation and compatibility tests | Publish supported surface, deprecation rules, migration steps and concurrency limits. |
| Stable metadata | Public 0.6.0 is Beta | Final 1.0 candidate passes gates; published package has Production/Stable classifier and matching version/tag. |
| Distribution validation | Development candidate passed 20 wheels; source suite 260/260 | Repeat on final candidate, inspect package metadata/license and install CLI examples. |
| Benchmark disclosures | Local README/PyPI-description/website edits; Svelte check clean | Deploy descriptions that distinguish maintainer-run, submitted, accepted and independently executed evidence. |
| VIBE adapter | 0.6.0 pin; six tests against current upstream runner | Linux/container validation and reproducible public-dataset run; reviewed upstream contribution. |
| Public performance evidence | Historical maintainer runs only | Publish raw run outputs, versions, configuration, hardware and failures; label who ran them. |
| General availability | Not published | Matching release tag, artifacts, changelog, migration guide and live documentation. |

## Public benchmark priorities

[VIBE](https://github.com/vector-index-bench/vibe) is the first submission target. Its [new-method guide](https://github.com/vector-index-bench/vibe/blob/main/docs/new_method.md) accepts algorithm contributions, generally one implementation per algorithm; another implementation needs a significant addition such as quantization. Present Epzero's quantized traversal and full-vector reranking precisely. Acceptance is a maintainer decision. An integration PR is not a published ranking.

[ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks) now states it is no longer actively maintained and recommends VIBE. Retain the legacy adapter for reproduction rather than treating it as the primary submission route. Big-ANN's streaming and filtered workloads are a subsequent research/system evaluation target; VIBE's static index results do not validate those features.

The updated VIBE adapter pins released Epzero 0.6.0 so reviewers can install it now. It builds and searches with one thread, records the package version and stored plan, and explicitly records actual build/query thread limits because the 0.6.0 stored plan's `threads` field is a reload default, not provenance. OOD learning is limited to a fixed 1,000-query sample supplied by VIBE; the evaluation query set is not passed to fitting. A subsequent ordinary fit clears this learning state. Upgrade the adapter pin and rerun after the stable release; do not attribute 0.6.0 timings to 1.0.

Use VIBE commit `f6618700f07c6b78d146ec90abaf69c42b75b16c` for the first validation. Initial public workload coverage should include AGNews (text, Euclidean), ImageNet-CLIP (normalized image vectors), and LAION-CLIP (OOD text-to-image). Preserve the declared parameter grid and k=100; k=10 is a separately labeled run. No test-query tuning or selected-only reporting. These datasets have already informed development, so this is benchmark integration, not untouched scientific confirmation.

The six local tests exercise all four metric mappings through the real upstream query runner, exact-neighbor sanity checks, nonmutation, learning-state reset, and HDF5 metadata. They are synthetic correctness checks, not throughput results. Local Docker is unavailable; container execution still needs CI or PACE.

## Release gates

1. Freeze the stable public API and persistence contract; disclose legacy migration and experimental surfaces.
2. Assemble final source with no research payload, development data or credentials. Build all supported wheels and source distribution from this source; retain artifact hashes.
3. Pass native sanitizers/fuzzing, Python integrations, released-0.6.0 compatibility and documented local CLI workflows. Failures or missing platform coverage remain explicit.
4. Validate benchmark integration and publish reproducible maintainer evidence. Independent leaderboard inclusion is tracked separately and never implied by a local run.
5. Review the concrete release diff, changelog, migration instructions and artifact receipts. Publish the matching version/tag and update the live site without relabeling historical results.

Research experiments 7458177, 7478691, 7478692 and 7478693 are separate from these library release gates. They remain necessary for the pending paper's claims, not for ordinary collection persistence and ingestion functionality.
