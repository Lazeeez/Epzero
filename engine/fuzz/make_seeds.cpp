// Writes one valid input per fuzz target, so fuzzing starts from real files and mutates them,
// rather than having to discover the formats from nothing:
//   fuzz_seeds <dir>  ->  <dir>/snapshot/valid, <dir>/graph/valid, <dir>/wal/valid, <dir>/text/valid
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

#include "common.h"
#include "epzero/binary.h"
#include "epzero/database.h"
#include "epzero/multivector.h"
#include "epzero/sparse.h"
#include "epzero/metadata.h"
#include "epzero/text.h"

namespace fs = std::filesystem;
using namespace epzero::fuzz;

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: fuzz_seeds <corpus dir>\n");
    return 2;
  }
  const fs::path out = argv[1];
  for (const char* name : {"snapshot", "graph", "wal", "text", "metadata", "modalities", "collection"}) fs::create_directories(out / name);

  std::vector<float> vectors(40 * kDim);
  for (std::size_t i = 0; i < vectors.size(); ++i) vectors[i] = static_cast<float>((i * 7919) % 101) / 101.0f;

  epzero::HnswIndex index(small_params());
  for (std::size_t i = 0; i < 40; ++i) index.add(i, vectors.data() + i * kDim);
  index.save((out / "snapshot" / "valid").string());

  // Format v4: 8-bit codes and a profile (search settings, reasons, a machine name).
  epzero::HnswParams quantized = small_params();
  quantized.quantization = epzero::Quantization::SQ8;
  epzero::HnswIndex profiled(quantized);
  profiled.train(vectors.data(), 40);
  for (std::size_t i = 0; i < 40; ++i) profiled.add(i, vectors.data() + i * kDim);
  epzero::IndexProfile profile;
  profile.ef = 24;
  profile.rerank = 30;
  profile.rerank_z = 3.0f;
  profile.recall_target = 0.95f;
  profile.refined = true;
  profile.machine = "fuzz/scalar";
  profile.notes = {{"ef", "calibrated"}, {"nav_dim", "off"}};
  profiled.set_profile(profile);
  profiled.save((out / "snapshot" / "valid-profile").string());

  const auto graph = index.export_graph();
  std::ofstream(out / "graph" / "valid", std::ios::binary)
      .write(reinterpret_cast<const char*>(graph.data()), static_cast<std::streamsize>(graph.size()));

  // A log with upserts, a replacement and a remove.
  const fs::path dir = scratch("seed-wal");
  fs::remove_all(dir);
  {
    epzero::DatabaseOptions options;
    options.checkpoint_bytes = 0;
    auto db = epzero::Database::open(dir.string(), small_params(), options);
    for (std::size_t i = 0; i < 12; ++i) db->upsert(i, vectors.data() + i * kDim);
    db->upsert(3, vectors.data() + 20 * kDim);
    db->remove(5);
  }
  fs::copy_file(dir / "wal.log", out / "wal" / "valid", fs::copy_options::overwrite_existing);
  fs::remove_all(dir.parent_path());

  epzero::TextIndex text;
  text.add(1, "red car by the river");
  text.add(2, "night city lights, city traffic");
  text.add(7, "café über 42");
  text.save((out / "text" / "valid").string());  // version 2: stemmed
  epzero::TextIndex plain({.stemmer = epzero::TextIndex::Stemmer::None});
  plain.add(1, "red car by the river");
  plain.add(7, "café über 42");
  plain.save((out / "text" / "valid-v1").string());

  // The first byte selects the reader in fuzz_modalities.
  const auto seed = [&](const auto& source, char kind, const char* name) {
    const auto path = out / "modality.tmp";
    source.save(path.string());
    {
      std::ifstream input(path, std::ios::binary);
      std::ofstream output(out / "modalities" / name, std::ios::binary);
      output.put(kind) << input.rdbuf();
      if (!output) throw std::runtime_error("could not write modality seed");
    }
    fs::remove(path);
  };
  epzero::SparseIndex sparse;
  const std::uint32_t term = 7;
  sparse.add(1, &term, vectors.data() + 1, 1);
  seed(sparse, 0, "sparse");
  epzero::MultiVectorIndex multi({.dim = kDim});
  multi.add(1, vectors.data(), 2);
  seed(multi, 1, "multi");
  epzero::BinaryIndex binary({.dim_bits = kDim});
  binary.add_float(1, vectors.data(), kDim);
  seed(binary, 2, "binary");

  epzero::MetadataIndex meta;
  meta.set(1, {{"source", std::string("faq")}, {"year", std::int64_t{2021}}, {"public", true}});
  meta.set(2, {{"source", std::string("blog")}, {"score", 0.5}});
  meta.save((out / "metadata" / "valid").string());
  // Collection IDs are a Python-level format. These seeds also feed its mutation/property tests;
  // they are not native index snapshots and must not be passed to the snapshot fuzz target.
  std::ofstream(out / "collection" / "valid-v1.json") << R"(["first",null,"third"])";
  std::ofstream(out / "collection" / "valid-v2.json") << R"({"next_label":11,"documents":[[0,"first"],[9,"tenth"]]})";
  std::ofstream(out / "collection" / "empty-exhausted-v2.json") << R"({"next_label":9223372036854775808,"documents":[]})";
  std::printf("seeds written to %s\n", out.string().c_str());
  return 0;
}
