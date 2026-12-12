// Fuzzes the sparse, multi-vector and binary index loaders: arbitrary bytes as one of their snapshot files
// must either load into an index that is safe to search, or throw. Never crash, read out of bounds or hit
// undefined behavior. The first byte picks the loader; the rest is the file.
#include <exception>
#include <vector>

#include "common.h"
#include "epzero/binary.h"
#include "epzero/multivector.h"
#include "epzero/sparse.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  if (size == 0) return 0;
  static const auto path = epzero::fuzz::scratch("modalities") / "input.epzero";
  epzero::fuzz::write_bytes(path, data + 1, size - 1);
  try {
    switch (data[0] % 3) {
      case 0: {
        const auto index = epzero::SparseIndex::load(path.string());
        const std::uint32_t terms[3] = {0, 7, 1u << 20};
        const float weights[3] = {1.0f, 0.5f, 2.0f};
        for (const auto& hit : index.search(terms, weights, 3, 5)) (void)hit;
        break;
      }
      case 1: {
        const auto index = epzero::MultiVectorIndex::load(path.string());
        const std::size_t dim = index.dim();
        if (dim == 0 || dim > 4096) break;
        const std::vector<float> query(2 * dim, 0.25f);
        for (const auto& hit : index.search(query.data(), 2, 5)) (void)hit;
        for (const auto& hit : index.search(query.data(), 2, 5, 2)) (void)hit;
        break;
      }
      default: {
        const auto index = epzero::BinaryIndex::load(path.string());
        const std::size_t bits = index.dim_bits();
        if (bits == 0 || bits > 1 << 16) break;
        const std::vector<float> query(bits, 0.5f);
        for (const auto& hit : index.search_float(query.data(), bits, 5)) (void)hit;
        break;
      }
    }
  } catch (const std::exception&) {
    // Rejected cleanly: the expected outcome for corrupt input.
  }
  return 0;
}
