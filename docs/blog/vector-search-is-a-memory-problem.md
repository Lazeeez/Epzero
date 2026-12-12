# Vector search is a memory problem

*How to measure the trade between vector size, graph traversal and recall.*

A graph search visits a small fraction of a collection. Each visit brings a list of neighbours and some representation of a vector into the processor. Two searches can evaluate the same number of distances and still take different amounts of time. A compact code may fit in cache where a full vector needs another trip to memory.

## Count bytes before timing

For a vector with 784 components, multiply the component count by the number of bits per component, then divide by eight. These are calculated payload sizes.

| Representation | Result | Calculation |
| --- | ---: | --- |
| 32-bit float | 3,136 bytes | 784 × 32 ÷ 8 |
| 8-bit code | 784 bytes | 784 × 8 ÷ 8 |
| 4-bit code | 392 bytes | 784 × 4 ÷ 8 |

Add graph links, labels, alignment, quantizer parameters and any full vectors retained for reranking before estimating the process footprint.

## Compare results at the depth you need

Our [Fashion-MNIST pilot](../fashion-cpu-20261212.md) uses OSS 1.3.0 and Pro 1.4.0 on one laptop. A useful detail appears when you switch from ten to one hundred neighbours. At a minimum recall of 0.95 the external implementations return about 99 of the exact 100 neighbours on average. The selected Epzero settings return about 95. Both clear the floor. The extra four neighbours may matter more than the throughput difference.

[Explore the measured settings](https://epzero.dev/benchmarks) and try a stricter floor. A missing entry tells you that at least one build failed to qualify on the tested grid. It says nothing about untested configurations.

## Test the memory hypothesis directly

Hold the graph, query set and CPU affinity fixed. Alternate full-vector and compressed searches, record latency and hardware cache misses, and count distance computations. Repeat with reranking enabled. If fewer cache misses coincide with more graph visits, report both. Timing alone cannot tell you which change mattered.

Keep a separate set of queries for the final comparison. Include filters, unusual queries and recently inserted items. A good average may mask exactly the cases your users care about. You can try a live search [in your browser](https://epzero.dev/try).
