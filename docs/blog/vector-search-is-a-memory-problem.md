# Vector search is a memory problem

*What fits in RAM, why smaller vectors can still take longer to search, and how to read a recall benchmark.*

A graph search visits a small fraction of a collection. Each visit brings a list of neighbours and some representation of a vector into the processor. Two searches can evaluate the same number of distances and still take different amounts of time. A compact code may fit in cache where a full vector needs another trip to memory.

## Count bytes before timing

For a vector with 784 components, multiply the component count by the number of bits per component, then divide by eight. These are calculated payload sizes.

| Representation | Result | Calculation |
| --- | ---: | --- |
| 32-bit float | 3,136 bytes | 784 × 32 ÷ 8 |
| 8-bit code | 784 bytes | 784 × 8 ÷ 8 |
| 4-bit code | 392 bytes | 784 × 4 ÷ 8 |

Add graph links, labels, alignment, quantizer parameters and any full vectors retained for reranking before estimating the process footprint.

For one million vectors, the 32-bit payload alone takes 3.136 GB. Packing the same components into four bits takes 392 MB. If you keep both representations in memory for reranking, the combined payload is 3.528 GB. Where you keep the originals matters as much as which code you choose.

<!-- payload-calculator -->

## Compare results at the depth you need

Our [Fashion-MNIST pilot](../fashion-cpu-20261212.md) uses OSS 1.3.0 and Pro 1.4.0 on a private system. A useful detail appears when you switch from ten to one hundred neighbours. At a minimum recall of 0.95 the external implementations return about 99 of the exact 100 neighbours on average. The selected Epzero settings return about 95. Both clear the floor. The extra four neighbours may matter more than the throughput difference.

Look at two rows in that comparison. Pro SAH4-half handled 11,045 queries per second at 95.19% recall. Glass SQ4 handled 10,552 at 99.37%. Those are medians across three builds, using one search thread and 1,000 queries. We selected the fastest qualifying settings on the timed queries, so the results describe this workload. They cannot isolate the effect of compression.

[Open these settings](https://epzero.dev/benchmarks?dataset=fashion&k=100&recall=0.95#pro-benchmarks) and try a stricter floor. A missing entry tells you that at least one build failed to qualify on the tested grid. It says nothing about untested configurations.

## Test the memory hypothesis directly

A smaller vector reduces the bytes required for each distance calculation. It can also change the order in which the search visits neighbours. If the compressed search takes a longer route, it may read more graph links and spend more time reranking. That is why dividing the vector size by eight does not predict an eightfold gain in throughput.

Hold the graph, query set and CPU affinity fixed. Alternate full-vector and compressed searches, record latency and hardware cache misses, and count distance computations. Repeat with reranking enabled. If fewer cache misses coincide with more graph visits, report both. Timing alone cannot tell you which change mattered.

Keep a separate set of queries for the final comparison. Include filters, unusual queries and recently inserted items. A good average may mask exactly the cases your users care about. You can try a live search [in your browser](https://epzero.dev/try).
