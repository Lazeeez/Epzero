// Shared helpers for the fuzz targets: a scratch directory per process and a small index shape.
#pragma once

#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "epzero/hnsw.h"

namespace epzero::fuzz {

constexpr std::size_t kDim = 4;
constexpr std::size_t kMaxElements = 64;

inline HnswParams small_params() {
  return {.dim = kDim, .metric = Metric::L2, .max_elements = kMaxElements, .M = 4, .ef_construction = 16};
}

// A directory of this process's own (fuzzers can run several jobs side by side).
inline std::filesystem::path scratch(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path() / ("epzero-fuzz-" + std::to_string(getpid())) / name;
  std::filesystem::create_directories(dir);
  return dir;
}

inline void write_bytes(const std::filesystem::path& path, const std::uint8_t* data, std::size_t size) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
}

// Whatever was loaded must also be safe to use: a search touches every structure it rebuilt.
inline void exercise(const HnswIndex& index) {
  // Loaded snapshots need not have the same dimension as small_params().
  std::vector<float> query(index.params().dim);
  for (std::size_t i = 0; i < query.size(); ++i) query[i] = 0.1f * static_cast<float>(1 + i % kDim);
  for (const auto& hit : index.search(query.data(), 5, {.ef = 16})) (void)hit;
}

}  // namespace epzero::fuzz
