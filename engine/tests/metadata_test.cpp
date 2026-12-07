#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#include "epzero/metadata.h"

namespace epzero {
namespace {

using L = std::vector<std::uint64_t>;

MetadataIndex sample() {
  MetadataIndex m;
  m.set(1, {{"source", std::string("faq")}, {"year", std::int64_t{2021}}, {"public", true}});
  m.set(2, {{"source", std::string("blog")}, {"year", std::int64_t{2024}}, {"score", 0.5}});
  m.set(3, {{"source", std::string("faq")}, {"year", 2024.0}, {"public", false}});
  m.set(4, {{"source", std::string("docs")}, {"score", 0.9}});
  return m;
}

TEST(Metadata, EqualityAnyOfAndConjunction) {
  const auto m = sample();
  EXPECT_EQ(m.select({{.field = "source", .any_of = {std::string("faq")}}}), (L{1, 3}));
  EXPECT_EQ(m.select({{.field = "source", .any_of = {std::string("faq"), std::string("docs")}}}), (L{1, 3, 4}));
  // Integers and decimals compare as numbers.
  EXPECT_EQ(m.select({{.field = "year", .any_of = {std::int64_t{2024}}}}), (L{2, 3}));
  EXPECT_EQ(m.select({{.field = "source", .any_of = {std::string("faq")}}, {.field = "year", .any_of = {2024.0}}}), (L{3}));
  EXPECT_EQ(m.select({{.field = "public", .any_of = {true}}}), (L{1}));
  EXPECT_TRUE(m.select({{.field = "missing", .any_of = {std::string("x")}}}).empty());
  EXPECT_EQ(m.select({}), (L{1, 2, 3, 4}));
}

TEST(Metadata, RangesPresenceAndNegation) {
  const auto m = sample();
  EXPECT_EQ(m.select({{.field = "year", .min = 2022.0}}), (L{2, 3}));
  EXPECT_EQ(m.select({{.field = "year", .max = 2024.0, .max_exclusive = true}}), (L{1}));
  EXPECT_EQ(m.select({{.field = "score", .min = 0.5, .max = 0.9, .min_exclusive = true}}), (L{4}));
  EXPECT_EQ(m.select({{.field = "score"}}), (L{2, 4}));  // has the field
  // Negation keeps labels that have the field but fail the condition.
  EXPECT_EQ(m.select({{.field = "source", .any_of = {std::string("faq")}, .negate = true}}), (L{2, 4}));
  EXPECT_EQ(m.select({{.field = "year", .min = 2022.0, .negate = true}}), (L{1}));
  // A range with listed values keeps only the listed values in range.
  EXPECT_EQ(m.select({{.field = "year", .any_of = {std::int64_t{2021}, std::int64_t{2024}}, .min = 2022.0}}), (L{2, 3}));
}

TEST(Metadata, ReplaceRemoveAndGet) {
  auto m = sample();
  m.set(1, {{"source", std::string("blog")}});
  EXPECT_EQ(m.select({{.field = "source", .any_of = {std::string("faq")}}}), (L{3}));
  EXPECT_TRUE(m.select({{.field = "public", .any_of = {true}}}).empty());
  EXPECT_TRUE(m.remove(3));
  EXPECT_FALSE(m.remove(3));
  EXPECT_FALSE(m.contains(3));
  EXPECT_TRUE(m.select({{.field = "source", .any_of = {std::string("faq")}}}).empty());
  EXPECT_EQ(m.size(), 3u);
  const auto fields = m.get(2);
  ASSERT_EQ(fields.size(), 3u);
  EXPECT_EQ(std::get<std::string>(fields[0].second), "blog");
  m.set(5, {{"k", std::int64_t{1}}, {"k", std::int64_t{2}}});  // the last value wins
  EXPECT_EQ(m.select({{.field = "k", .any_of = {std::int64_t{2}}}}), (L{5}));
  EXPECT_TRUE(m.get(99).empty());
}

TEST(Metadata, SaveAndLoad) {
  const auto m = sample();
  const auto path = (std::filesystem::temp_directory_path() / "epzero_meta.bin").string();
  m.save(path);
  const auto loaded = MetadataIndex::load(path);
  std::filesystem::remove(path);
  EXPECT_EQ(loaded.size(), 4u);
  EXPECT_EQ(loaded.select({{.field = "year", .min = 2022.0}}), (L{2, 3}));
  EXPECT_EQ(loaded.get(4), m.get(4));
}

TEST(Metadata, LoadRejectsGarbage) {
  const auto path = (std::filesystem::temp_directory_path() / "epzero_meta_bad.bin").string();
  {
    std::ofstream out(path, std::ios::binary);
    out << "EPZRMETA";
    const std::uint32_t version = 1;
    const std::uint64_t rows = 1'000'000'000;  // far more than the file holds
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
  }
  EXPECT_THROW(MetadataIndex::load(path), std::runtime_error);
  {
    std::ofstream out(path, std::ios::binary);
    out << "NOTMETA!";
  }
  EXPECT_THROW(MetadataIndex::load(path), std::runtime_error);
  std::filesystem::remove(path);
}

TEST(Metadata, ConcurrentWritesAndReads) {
  MetadataIndex m;
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&, t] {
      for (std::uint64_t i = 0; i < 2000; ++i) {
        const std::uint64_t label = t * 10000 + i;
        m.set(label, {{"t", std::int64_t{t}}, {"i", static_cast<std::int64_t>(i)}});
        if (i % 3 == 0) m.remove(label);
        (void)m.select({{.field = "t", .any_of = {std::int64_t{t}}}, {.field = "i", .max = 100.0}});
      }
    });
  }
  for (auto& thread : threads) thread.join();
  EXPECT_EQ(m.size(), 4u * (2000 - 667));
  EXPECT_EQ(m.select({{.field = "t", .any_of = {std::int64_t{0}}}}).size(), 2000u - 667);
}

TEST(Metadata, CompoundSelectiveAndBroadRangeMatchesBruteForce) {
  MetadataIndex m;
  for (std::uint64_t i = 0; i < 1000; ++i) {
    m.set(i, {{"group", std::int64_t(i % 50)}, {"score", static_cast<double>(i)}, {"flag", (i % 4) != 0}});
  }
  // Broad range (score >= 100) + selective equality (group == 7) + negation (flag != false)
  const auto got = m.select({
      {.field = "score", .min = 100.0},
      {.field = "group", .any_of = {std::int64_t{7}}},
      {.field = "flag", .any_of = {false}, .negate = true},
  });
  std::vector<std::uint64_t> expected;
  for (std::uint64_t i = 0; i < 1000; ++i) {
    if (i >= 100 && (i % 50) == 7 && (i % 4) != 0) expected.push_back(i);
  }
  EXPECT_EQ(got, expected);
}

TEST(Metadata, PrefixContainsCaseInsensitiveAndMissing) {
  MetadataIndex m;
  m.set(1, {{"path", std::string("/Docs/API/v1")}, {"tag", std::string("Release")}});
  m.set(2, {{"path", std::string("/docs/guide/intro")}, {"tag", std::string("draft")}});
  m.set(3, {{"path", std::string("/blog/2026")}});

  EXPECT_EQ(m.select({{.field = "path", .prefix = std::string("/docs/")}}), (L{2}));
  EXPECT_EQ(m.select({{.field = "path", .prefix = std::string("/docs/"), .case_insensitive = true}}), (L{1, 2}));
  EXPECT_EQ(m.select({{.field = "path", .contains = std::string("api"), .case_insensitive = true}}), (L{1}));
  EXPECT_EQ(m.select({{.field = "tag", .any_of = {std::string("release")}, .case_insensitive = true}}), (L{1}));
  EXPECT_EQ(m.select({{.field = "tag", .missing = true}}), (L{3}));
  EXPECT_EQ(m.select({{.field = "tag", .negate = true, .missing = true}}), (L{1, 2}));
}

TEST(Metadata, BooleanExpressionsPatchFacetsAndStats) {
  auto m = sample();
  // (source == "docs") OR (source == "faq" AND year >= 2024)
  const auto expr = MetaExpr::any({
      MetaExpr::leaf({.field = "source", .any_of = {std::string("docs")}}),
      MetaExpr::all({
          MetaExpr::leaf({.field = "source", .any_of = {std::string("faq")}}),
          MetaExpr::leaf({.field = "year", .min = 2024.0}),
      }),
  });
  EXPECT_EQ(m.select_expr(expr), (L{3, 4}));
  EXPECT_EQ(m.count_expr(expr), 2u);
  // NOT (source == "faq") includes labels without "faq" (2, 4)
  EXPECT_EQ(m.select_expr(MetaExpr::invert(MetaExpr::leaf({.field = "source", .any_of = {std::string("faq")}}))),
            (L{2, 4}));

  // Partial patch preserves untouched fields and drops unset fields
  m.patch(1, {{"score", 0.8}}, {"public"});
  EXPECT_EQ(m.select({{.field = "source", .any_of = {std::string("faq")}}, {.field = "score", .min = 0.7}}), (L{1}));
  EXPECT_EQ(m.select({{.field = "public", .missing = true}}), (L{1, 2, 4}));

  // Facets & numeric stats
  const auto fac = m.facets("source");
  ASSERT_EQ(fac.size(), 3u);
  EXPECT_EQ(std::get<std::string>(fac[0].first), "faq");
  EXPECT_EQ(fac[0].second, 2u);
  EXPECT_EQ(m.facets("source", {}, 1).size(), 1u);

  const auto st = m.stats("score");
  EXPECT_EQ(st.count, 3u);
  EXPECT_DOUBLE_EQ(st.min, 0.5);
  EXPECT_DOUBLE_EQ(st.max, 0.9);
  EXPECT_NEAR(st.avg, (0.5 + 0.8 + 0.9) / 3.0, 1e-9);
}

TEST(Metadata, IndexedPrefixIcaseCacheInvalidationAndConcurrency) {
  MetadataIndex m;
  for (std::uint64_t i = 0; i < 2000; ++i) {
    const std::string bucket = (i % 10 == 0) ? "Alpha/" : ((i % 10 == 1) ? "alpha/" : "Beta/");
    m.set(i, {{"path", bucket + "doc_" + std::to_string(i)}});
  }
  // Mixed-type value in the same field: numeric value must NOT match prefix, MUST match negated prefix.
  m.set(9999, {{"path", std::int64_t{42}}});

  const auto exact_alpha = m.select({{.field = "path", .prefix = std::string("Alpha/")}});
  EXPECT_EQ(exact_alpha.size(), 200u);

  // Concurrent readers trigger lazy icase index build safely without data races.
  std::vector<std::thread> readers;
  std::atomic<int> failures{0};
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&] {
      for (int rep = 0; rep < 20; ++rep) {
        const auto ic = m.select({{.field = "path", .prefix = std::string("ALPHA/"), .case_insensitive = true}});
        if (ic.size() != 400u) failures.fetch_add(1);
        const auto eq = m.select({{.field = "path", .any_of = {std::string("ALPHA/DOC_10")}, .case_insensitive = true}});
        if (eq.size() != 1u || eq[0] != 10u) failures.fetch_add(1);
      }
    });
  }
  for (auto& th : readers) th.join();
  EXPECT_EQ(failures.load(), 0);

  // Negated prefix includes mixed-type non-string values in the field.
  const auto neg = m.select({{.field = "path", .negate = true, .prefix = std::string("alpha/"), .case_insensitive = true}});
  EXPECT_EQ(neg.size(), 1601u);  // 1600 Beta/ + label 9999 (int64)
  EXPECT_TRUE(std::binary_search(neg.begin(), neg.end(), std::uint64_t{9999}));

  // Mutations invalidate the icase index cleanly.
  m.patch(10, {{"path", std::string("Gamma/doc_10")}});
  m.remove(1);
  m.set(5000, {{"path", std::string("aLpHa/doc_5000")}});
  const auto after = m.select({{.field = "path", .prefix = std::string("alpha/"), .case_insensitive = true}});
  EXPECT_EQ(after.size(), 399u);  // 400 - 10 - 1 + 5000
  EXPECT_FALSE(std::binary_search(after.begin(), after.end(), std::uint64_t{10}));
  EXPECT_FALSE(std::binary_search(after.begin(), after.end(), std::uint64_t{1}));
  EXPECT_TRUE(std::binary_search(after.begin(), after.end(), std::uint64_t{5000}));
}

}  // namespace
}  // namespace epzero
