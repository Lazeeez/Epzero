// End-to-end, bounded-memory retrieval over independently persisted shards.
// bench_sharded <new-directory> <shards> <rows-per-shard> <dim> <threads> [M ef_construction queries]
// All snapshots coexist before the reopen pass. Only one shard is resident.
// Exact and approximate per-shard top-k merge by distance and global label.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "epzero/brute_force.h"
#include "epzero/hnsw.h"
#include "epzero/parallel.h"

using namespace epzero;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Hits = std::vector<SearchResult>;
constexpr std::size_t k = 10;
constexpr std::uint64_t first = 1ULL << 33;

static double elapsed(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

static void merge_hits(Hits& best, const Hits& more) {
  best.insert(best.end(), more.begin(), more.end());
  std::sort(best.begin(), best.end(), [](const auto& a, const auto& b) {
    return a.distance == b.distance ? a.label < b.label : a.distance < b.distance;
  });
  if (best.size() > k) best.resize(k);
}

int main(int argc, char** argv) try {
  if (argc != 6 && argc != 9)
    throw std::invalid_argument("expected new-directory shards rows dim threads [M ef_construction queries]");
  const std::size_t links = argc == 9 ? std::stoul(argv[6]) : 8;
  const std::size_t efc = argc == 9 ? std::stoul(argv[7]) : 32;
  const std::size_t queries = argc == 9 ? std::stoul(argv[8]) : 32;
  if (links < 2 || links > 256 || efc < links || efc > 4096 || !queries || queries > 10000)
    throw std::invalid_argument("invalid graph parameters or query count");
  const fs::path dir(argv[1]);
  const auto shards = std::stoull(argv[2]), n = std::stoull(argv[3]);
  const std::size_t dim = std::stoul(argv[4]), threads = std::stoul(argv[5]);
  if (!shards || shards > 10000 || n < 1000 || n > 100000000 || !dim || dim > 4096 ||
      !threads || threads > 256 || n * dim > SIZE_MAX / sizeof(float))
    throw std::invalid_argument("invalid workload size");
  if (!fs::create_directory(dir)) throw std::invalid_argument("use a fresh snapshot directory");
  auto path = [&](std::size_t s) { return (dir / (std::to_string(s) + ".epz")).string(); };
  const auto start = Clock::now();
  std::mt19937 gen(8921);
  std::normal_distribution<float> noise;
  std::vector<float> centers(64 * dim);
  for (auto& x : centers) x = noise(gen);
  auto generate = [&](float* row) {
    const auto offset = (gen() % 64) * dim;
    for (std::size_t j = 0; j < dim; ++j) row[j] = centers[offset + j] + 0.4f * noise(gen);
  };
  std::vector<float> query(queries * dim);
  for (std::size_t q = 0; q < queries; ++q) generate(query.data() + q * dim);
  std::vector<Hits> truth(queries);
  struct Probe {
    std::size_t ef;
    std::vector<Hits> hits;
    double time = 0;
  };
  std::array<Probe, 3> probes{Probe{64, {}}, Probe{256, {}}, Probe{1024, {}}};
  for (auto& probe : probes) probe.hits.resize(queries);
  double build = 0, save = 0, reopen = 0;
  std::uintmax_t bytes = 0;
  const auto edits = n / 1000;
  // Reconstruct the changed rows independently after reopening each shard
  // without keeping a second copy of the corpus in RAM.
  auto edited_rows = [&](std::size_t shard) {
    std::mt19937 edit_gen(123456 + static_cast<std::uint32_t>(shard));
    std::normal_distribution<float> change;
    std::vector<float> edited(edits * dim);
    for (std::size_t i = 0; i < edits; ++i) {
      const auto base = (edit_gen() % 64) * dim;
      for (std::size_t j = 0; j < dim; ++j)
        edited[i * dim + j] = centers[base + j] + 0.4f * change(edit_gen);
    }
    return edited;
  };
  for (std::size_t s = 0; s < shards; ++s) {
    const std::uint64_t offset = first + s * n;
    std::vector<float> data(n * dim);
    for (std::size_t i = 0; i < n; ++i) generate(data.data() + i * dim);
    auto t = Clock::now();
    HnswIndex index({.dim = dim, .metric = Metric::L2, .max_elements = static_cast<std::size_t>(n + edits),
                     .M = links, .ef_construction = efc});
    parallel_for(0, n, threads, [&](std::size_t i) { index.add(offset + i, data.data() + i * dim); });
    // Refresh old content and retire a label, replacing it with a new one.
    const auto changed = edited_rows(s);
    std::copy(changed.begin(), changed.end(), data.begin());
    for (std::size_t i = 0; i < edits; ++i) {
      if (!index.remove(offset + i)) throw std::runtime_error("lost original label");
      index.add(i ? offset + i : first + shards * n + s, data.data() + i * dim);
    }
    build += elapsed(t);
    parallel_for(0, queries, threads, [&](std::size_t q) {
      auto nearest = brute_force_search(data.data(), n, dim, query.data() + q * dim, k, Metric::L2);
      for (auto& hit : nearest) hit.label = hit.label ? offset + hit.label : first + shards * n + s;
      merge_hits(truth[q], nearest);
    });
    t = Clock::now();
    index.save(path(s));
    save += elapsed(t);
    bytes += fs::file_size(path(s));
    std::cout << "saved " << s+1 << "/" << shards << " elapsed_s=" << elapsed(start) << std::endl;
  }
  for (std::size_t s = 0; s < shards; ++s) {
    const std::uint64_t offset = first + s * n, replacement = first + shards * n + s;
    const auto t = Clock::now();
    auto index = HnswIndex::load(path(s));
    reopen += elapsed(t);
    if (index->live_count() != n || index->contains(offset) || !index->contains(replacement))
      throw std::runtime_error("unexpected label state after reopen");
    const auto expected = edited_rows(s);
    std::vector<float> stored(dim);
    for (std::size_t i = 0; i < edits; ++i) {
      if (!index->get_vector(i ? offset + i : replacement, stored.data()) ||
          !std::equal(stored.begin(), stored.end(), expected.data() + i * dim))
        throw std::runtime_error("changed row differs after reload");
    }
    const std::uint64_t acl[] = {offset, replacement, offset + 1, replacement, 0};
    const auto filter = index->make_filter(acl, 5);
    if (filter.allowed() != 2) throw std::runtime_error("incorrect access list");
    for (std::size_t q = 0; q < queries; ++q) {
      const auto* row = query.data() + q * dim;
      const auto allowed = index->search(row, k, {.ef = 64, .filter = &filter});
      if (allowed.size() != 2 || allowed[0].label == allowed[1].label ||
          !std::all_of(allowed.begin(), allowed.end(), [&](auto h) {
            return h.label == replacement || h.label == offset + 1;
          })) throw std::runtime_error("access list mismatch");
      for (auto& probe : probes) {
        const auto before = Clock::now();
        auto hits = index->search(row, k, {.ef = probe.ef});
        probe.time += elapsed(before);
        for (auto h : hits)
          if (h.label != replacement && (h.label <= offset || h.label >= offset + n))
            throw std::runtime_error("unexpected result label");
        merge_hits(probe.hits[q], hits);
      }
    }
    std::cout << "reopened " << s+1 << "/" << shards << std::endl;
  }
  auto recall = [&](const std::vector<Hits>& found) {
    std::size_t count = 0;
    for (std::size_t q = 0; q < queries; ++q)
      for (auto a : truth[q])
        count += std::any_of(found[q].begin(), found[q].end(), [&](auto b) { return a.label == b.label; });
    return static_cast<double>(count) / (queries * k);
  };
  std::cout << "{\"rows\":" << shards*n << ",\"dim\":" << dim << ",\"shards\":" << shards
            << ",\"M\":" << links << ",\"ef_construction\":" << efc << ",\"threads\":" << threads
            << ",\"edits\":" << shards*edits << ",\"queries\":" << queries << ",\"k\":" << k
            << ",\"build_s\":" << build << ",\"save_s\":" << save << ",\"reopen_s\":" << reopen
            << ",\"bytes\":" << bytes;
  for (auto& probe : probes)
    std::cout << ",\"recall" << probe.ef << "\":" << recall(probe.hits)
              << ",\"search_ms" << probe.ef << "\":" << 1000 * probe.time / queries;
  std::cout << ",\"elapsed_s\":" << elapsed(start) << "}" << std::endl;
  for (std::size_t s = 0; s < shards; ++s) fs::remove(path(s));
  fs::remove(dir);
  return 0;
} catch (const std::exception& err) {
  std::cerr << err.what() << '\n';
  return 1;
}
