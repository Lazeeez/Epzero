# Collection deployment decision — 2 December 2026

The supported product target for this iteration is a local embedded retrieval library and CLI.
Keep HNSW as the graph engine while the research comparison remains unresolved. No measured result
justifies replacing the graph with a new architecture or adopting the Python exact-buffer pilot
as a production implementation.

## Concurrency and persistence

Use one owned Collection object per in-process application, or the cooperating CLI commands for
folder-based updates. Wrapper operations serialize access to one object. CLI writers lock the
entire load/update/publish operation. A saved generation is the durable unit; unfinished updates
are discarded on restart before publication. Separately loaded Python objects are last-writer-wins.

The native `Database` class has vector WAL functionality, but it does not make Collection's
document IDs and keyword index transactional. Do not combine these APIs and describe the result
as a transactional document database. A shared service would need one authoritative writer,
idempotent update IDs, atomic vector/text/document journal records, recovery replay, and a defined
read-consistency contract. That is a separate design with different operational requirements.

Decision: do not add a hosted service or document WAL in this iteration. Neither is necessary for
the local product or arrival-cohort experiments. Revisit when an application needs concurrent
clients, per-document durable acknowledgments, or throughput beyond serialized snapshot writes.

## Operating a local collection

1. Keep the encoder model snapshot, its prefix convention and original source documents alongside
   the application. `embed` prepares vectors but Collection does not enforce model identity.
2. Publish updates with `upsert`; inspect tombstones, capacity, live metadata and text storage.
3. Run compaction with `--shrink-capacity` when reclaiming historical capacity is worth a rebuild.
   It needs old and new structures in memory simultaneously; reserved headroom may be useful for
   write-heavy applications. No automatic graph threshold has been fitted to the toy probes.
4. Preview snapshot cleanup, then apply it. Capacity reclamation and disk retention are separate.
5. Back up the committed manifest and its referenced generation together while coordinating with
   cleanup. Retain the installed package version and encoder configuration with the backup.

Local process-exit tests do not certify power-loss durability or a network filesystem. Do not
delete `.collection.lock` while any process uses the folder. Older readers must upgrade for v2
metadata and do not participate in the new locking protocol.

## Release validation boundaries

Linux source-built wheels, native tests, mixed workload observations, compatibility fixtures and
recovery tests are recorded with hashes in the independent-work checkpoint. A local Linux wheel
is not a manylinux certification. The Windows candidate was built with MSVC 14.44 and a workspace-local
Microsoft Windows SDK 10.0.26100.3916, then passed 167 collection tests (two platform skips),
82 research tests and a 24-cycle recovery probe with eight deliberate process exits. Linux passed
169 collection tests, 82 research tests and 128 native tests. These are CPython 3.11 Windows and
CPython 3.12 Linux checks, not validation of every supported platform. Use platform wheel CI before publishing.
No release, remote service or package registry upload is performed by this work.
The Python package is identified as `0.7.0.dev0` so the candidate cannot be mistaken for the
released `0.6.0` package. Older experiment records retain the versions actually used in those runs.

The subsequent [source-release check](release-validation-20261202.md) rebuilt the corrected source
archive in isolation and passed all 260 packaged Python tests on Linux, with LangChain, LlamaIndex,
Haystack and the TREC metric reference installed. Source/wheel artifacts now include the repository
license. The release workflow adds source-archive testing before publication; the remaining
platform matrix still needs a real CI run.
