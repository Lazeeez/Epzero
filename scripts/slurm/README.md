# CPU benchmark workflows

- **Check the published tables locally.** Follow the [two verification commands](../../BENCHMARKS.md#recompute-the-public-comparison). No scheduler access is needed.
- **Rerun the paired comparison.** Use the [paired harness](https://github.com/Lazeeez/Epzero/tree/main/scripts/slurm/paired) with OSS 1.3.0 and a licensed Pro 1.4.0 wheel. Keep the original packet private for result validation.
- **Check a runner integration.** Start with the [VIBE guide](../../vibe/README.md). Keep exploratory profiling and smoke tests separate from release results.

Review partition names, storage paths, resource limits and dependencies before submitting any batch scripts.
