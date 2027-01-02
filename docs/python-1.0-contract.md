# Python 1.x compatibility and support contract

[Documentation](README.md) · [Quickstart](quickstart.md) · [Known limitations](limitations.md)

The 1.x compatibility policy applies to the embedded Python library, including OSS 1.6.0. Check `epzero.__version__` and the [release notes](../engine/CHANGELOG.md) before relying on a new feature.

## Supported surface

The documented Python APIs exported by `epzero`, collection operations documented in `epzero.ir`, the `epzero-collection` CLI, and the documented LangChain/LlamaIndex/Haystack adapters are the supported library surface. Underscore-prefixed symbols, native binding internals, benchmark drivers, and implementation details of automatic tuning are not public APIs. C++ source is available, but this contract does not promise binary ABI compatibility.

Within 1.x, patches preserve documented calling conventions and fix correctness issues. Minor versions may add optional arguments and capabilities. Removing or incompatibly changing a supported API requires a documented deprecation and a subsequent major release, except where retaining behavior would preserve a security vulnerability or data-corruption bug. Such exceptions need explicit release notes and migration guidance. Automatic tuning choices, approximate rankings, floating-point values, timing and memory consumption are not bitwise or performance compatibility promises.

Optional framework integrations are tested against the dependency versions recorded by release CI. Their upstream APIs can change; latest-version compatibility is verified by tests, not inferred from an unbounded dependency requirement. Report the resolved framework versions with integration issues.

## Tested distribution matrix

Release CI covers CPython 3.10–3.13 on Linux x86-64 and ARM64, macOS Intel and Apple Silicon, and Windows x86-64. Linux wheels use manylinux_2_28; macOS wheels target 13.3 or later. Other Python versions, musl Linux, Windows ARM64 and source-build toolchains require separate validation and are not covered by this wheel matrix.

## Persistence and migration

The native vector/text snapshot formats remain compatible with the 0.6.0 formats used by the released compatibility fixture. The release includes tests loading those original fixture bytes. Collection saves write version-2 metadata with only live IDs; older readers cannot read that metadata. Legacy and version-1 folders load, and their next save migrates them. Keep a consistent copy of the complete old collection before upgrading; restoring it is the downgrade path. Do not copy individual index/text/ID files from different generations.

A collection save stages a complete generation and publishes its manifest atomically. Cooperating CLI writers lock the entire load/update/save operation. Read-only retrieval and lookups can overlap on one Collection. Mutations and maintenance are exclusive. Independently loaded objects can still overwrite each other's state when they save; this is not a transactional multi-writer document store. Network-filesystem and sudden-power-loss durability are not certified. The native Database WAL is distinct from collection generation persistence.

Snapshot parsing has bounds checks, allocation limits and fuzz coverage. This reduces risk; it is not a guarantee that arbitrary hostile files are safe. Prefer trusted snapshots and set applicable resource limits. Compaction and migration may temporarily require memory for both old and new structures. Snapshot pruning removes retained generations and must follow the documented preview/locking procedure.

## Quality and operational limits

Recall calibration estimates behavior on sampled queries. It does not guarantee per-query recall, future workload recall or equal retrievability of all arrival cohorts. Maintenance and repair options remain opt-in where documented. Measure the workload before making them a default.

The distributed cluster and browser demo are experimental surfaces outside this Python 1.x support contract. A stable library does not imply a hosted service, operational SLA, multi-tenant security boundary or certified high availability.

Support is through the repository's issue tracker, with a minimal reproducer, OS/Python/package versions and relevant configuration. No response-time SLA is promised. Do not attach private documents, credentials or production snapshots to public issues. Each release records known issues, migration changes and the validation it actually passed.
