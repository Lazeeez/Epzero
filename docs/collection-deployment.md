# Deploying and upgrading a local Collection

[Documentation](README.md) · [Quickstart](quickstart.md) · [Known limitations](limitations.md)

Epzero supports an embedded document collection, a snapshot CLI and a local REST server. The
document write and upgrade behavior described here applies to OSS 1.6.0.

## Concurrency and persistence

Use `Collection.build()` and `save()` when a whole saved generation is the unit you want to publish.
CLI writers lock the load/update/publish operation. In Python, `save(folder, if_unmodified=True)`
detects another writer publishing a newer generation.

Use `Collection.open(folder, dim=..., sync="always")` for incremental document writes. Hold one
Collection handle per folder. The native Database journals vectors, and the document journal records
which labels and modalities belong to each document. REST uses the same write path. Validation errors
leave the preceding document visible. A storage error can explicitly report a committed change or an
uncertain outcome. Close and reopen the folder, then read the affected IDs before retrying. REST uses
HTTP 500 for journal I/O errors. Clients needing exactly-once retries still need request identifiers.
Close the Collection before moving its folder. A separately retained `collection.index` also owns
the native vector journal and should be released before moving or deleting the folder on Windows.

Recovery reads one record at a time. An incomplete final record in `docs.wal` can be truncated.
If a complete record in `docs.wal` or the legacy `sidecars.wal` fails its checksum, opening stops
and preserves the journal. Keep a copy of the folder and restore from a verified backup before
resuming writes. Discarding the remainder could lose valid records after the damaged one.

### Replace a document that now has fewer chunks

Pass obsolete IDs to `add` so the shorter version and the removal of old chunks
share one document journal record. In this example the old version had three chunks.

```python
docs.add(["guide#0"], vectors, texts=["Revised guide"],
         retire_ids=["guide#1", "guide#2"], batch_id="guide-revision-7")
```

The new batch must contain at least one document and its IDs must be disjoint from
`retire_ids`. Missing IDs are harmless. Retries must name the same set of obsolete IDs,
even after those IDs have been removed. Use `remove` when deleting the entire document.

### Check a journal before reopening

Stop the writer and copy the folder. Run the following command against the copy.

```sh
epzero-collection check-journal trial-copy/docs/docs.wal
```

The command reads one frame at a time and never starts recovery. It also accepts a legacy
`sidecars.wal`. Exit code 0 means all frames passed the length, checksum and JSON object checks,
including an empty journal. Code 1 reports `incomplete` or `corrupt` with the first affected byte
offset, the number of verified records and the unverified byte count. Code 2 indicates an input
or I/O error. The unverified region may include intact later writes. Keep it for investigation.
This check does not validate document semantics, native vector logs or consistency with snapshots.

## Upgrading a 1.2.1 REST folder

1. Stop the old writer and copy the entire collection folder to a backup, including `vectors/`,
   both journals and the snapshots. Use a separate working copy for a trial upgrade.
2. In the upgraded library, open that copy by its collection folder name. The first open imports the
   valid prefix of `sidecars.wal`, drops sidecar entries for retired document labels and publishes the
   modality settings in `durable.json`. Both the Python and REST entry points do this. The importer
   scans stored sidecar labels and writes new snapshots, so allow time and free disk space on first open.
3. Inspect the recovery report, compare the count with the application and run a known query for each
   modality. With the default sync mode, a single replacement records all supplied modalities together.

   ```python
   from epzero import Collection

   with Collection.open("trial-copy/docs") as docs:
       print(len(docs), docs.recovery)
       docs.checkpoint()
   ```

The report's `legacy_server_sidecars` entry counts imported records, ignored tail bytes and stale
entries removed. The legacy journal is retained. Subsequent opens use the document journal.
Opening an incomplete checkpoint reports the missing file. Restore the matching folder before retrying.
To roll back to the older server, restore the complete pre-upgrade backup. Running an older writer
against the upgraded folder can separate dense and sparse state again.

`rejected_legacy_metadata_adds` counts an older failure where metadata validation rejected an add
and its proposed vectors are absent. Recovery preserves the prior live version and reports the count
until checkpoint. Conflicting vector evidence raises a recovery error. A 1.2.1 request that actually
wrote a dense row while omitting a sidecar needs application data to reconstruct the missing embedding.

## Operating a local collection

1. Keep the encoder model snapshot, its prefix convention and original source documents alongside
   the application. Record the model with the collection: `Collection.open(folder, embedding={"model": ...,
   "revision": ..., "normalize": True, "query_prefix": ...})` (REST: `"embedding"` when creating). A later open
   with a different fingerprint raises; vectors from another model cannot be detected by their dimension.
2. Publish updates with `upsert`; inspect tombstones, capacity, live metadata and text storage. Give each
   import batch a `batch_id` (REST: `batch_id` or an `Idempotency-Key` header): after a lost response, resend
   it unchanged, and it is applied once. A durable collection remembers its last 65,536 batch ids.
3. Run compaction with `--shrink-capacity` when reclaiming historical capacity is worth a rebuild.
   It needs old and new structures in memory simultaneously; reserved headroom may be useful for
   write-heavy applications. No automatic graph threshold has been fitted to the toy probes.
4. Preview snapshot cleanup, then apply it. Capacity reclamation and disk retention are separate. Preview
   maintenance the same way: `collection.maintain(dry_run=True)` lists the passes and their sizes; the
   structural ones (compaction, link refinement) take the graph's exclusive lock while they run.
   `epzero.estimate_memory(n, dim, ...)` gives the steady-state and compaction-peak bytes to plan headroom.
5. Back up the committed manifest and its referenced generation together while coordinating with
   cleanup. Retain the installed package version and encoder configuration with the backup.

Local process-exit tests do not certify power-loss durability or a network filesystem. Do not
delete `.collection.lock` while any process uses the folder. Older readers must upgrade for v2
metadata and do not participate in the new locking protocol.

## Validate the release in a staging copy

Use a closed backup for migration testing. Verify label membership, the document journal, metadata filters and retry behavior after reopening. Exercise an interrupted import and a restart on the intended filesystem before moving traffic. Do not infer ingestion throughput or recovery time from the [static CPU comparison](fashion-cpu-20261212.md).

## Retrying imports and scheduling maintenance

Use one stable ID per logical import. For example, run
`epzero-collection upsert my-index documents.jsonl --batch-id catalog-042`.
An identical retry reports zero changes and keeps the current generation. Reusing the
ID for different input fails. Python accepts `Collection.add(..., batch_id="catalog-042")`.
REST accepts a string `batch_id` or one `Idempotency-Key` header. If both are supplied they must
agree. Each collection remembers up to 65,536 batches. After eviction, a retry can apply again.

Back up the complete closed folder before upgrading. A durable checkpoint names and hashes
its active ledger in `durable.json`. Keep both ledger files when present. A missing or changed
active ledger prevents opening the checkpoint. Restore a consistent backup in that case.
Use the pre-upgrade backup to roll back. Older readers can ignore newer retry and cursor state.

```python
limits = dict(max_refine_nodes=5000, max_compaction_bytes=2 * 1024**3)
preview = collection.maintain(dry_run=True, **limits)
print(preview["planned"], preview.get("deferred", []))
```

Call `collection.maintain(**limits)` in a maintenance window. If the estimated cost of a second
graph exceeds the compaction allowance, the whole plan is deferred. The estimate uses the current
graph size and excludes temporary allocations. A positive refinement limit processes at most
that many tail slots, skipping deleted slots and the extra sweep of older neighbors. Run again
while `remaining_tail` is positive. Zero restores unrestricted refinement. A snapshot preserves
progress. These controls do not cap elapsed time, process memory, or the cost of a refit.

## Degree-aware tail repair

Chronologically grown collections can accumulate an under-connected arrival tail without tripping
global recall thresholds. Inspect connectivity directly or run bounded zero-memory repair:

```python
print(collection.in_degree_stats())

# Direct bounded repair (checkpoints automatically on durable collections)
report = collection.repair_tail(budget_frac=0.10, scope="recent_indeg", min_safe_indeg=4)

# Or opt into degree-aware repair inside closed-loop maintenance
maint = collection.maintain(repair_mode="degree_aware")
```

When serving over HTTP with `epzero-serve`, trigger the same bounded repair with
`POST /collections/{name}/repair` (accepting `budget_frac`, `budget_nodes`, `scope`,
`backlinks_per_target`, `ef_repair`, `min_safe_indeg`, and `threads`) and scrape
`epzero_collection_low_indeg_frac` and `epzero_collection_tail_indeg_ratio` from `/metrics`.
