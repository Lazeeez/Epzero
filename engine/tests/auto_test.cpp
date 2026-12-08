#include <gtest/gtest.h>

#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "epzero/auto.h"
#include "epzero/brute_force.h"
#include "epzero/dataset.h"

namespace epzero {
namespace {

// Rows near a `latent`-dimensional subspace: most of the variance in few directions.
std::vector<float> low_rank(std::size_t n, std::size_t dim, std::size_t latent, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> basis(latent * dim), centers(30 * latent), out(n * dim);
  for (float& v : basis) v = normal(rng);
  for (float& v : centers) v = normal(rng);
  std::vector<float> z(latent);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t c = rng() % 30;
    for (std::size_t l = 0; l < latent; ++l) z[l] = centers[c * latent + l] + 0.4f * normal(rng);
    for (std::size_t d = 0; d < dim; ++d) {
      float sum = 0.05f * normal(rng);
      for (std::size_t l = 0; l < latent; ++l) sum += z[l] * basis[l * dim + d];
      out[i * dim + d] = sum;
    }
  }
  return out;
}

std::string why(const IndexProfile& profile, const std::string& setting) {
  for (const auto& [name, reason] : profile.notes) {
    if (name == setting) return reason;
  }
  return "";
}

double recall_on(const HnswIndex& index, const std::vector<float>& base, const std::vector<float>& queries,
                 std::size_t dim, Metric metric) {
  const std::size_t n = base.size() / dim, q = queries.size() / dim;
  const auto& p = index.profile();
  std::vector<std::vector<SearchResult>> results;
  for (std::size_t i = 0; i < q; ++i) {
    results.push_back(index.search(queries.data() + i * dim, p.k, {.ef = p.ef, .rerank = p.rerank, .rerank_z = p.rerank_z}));
  }
  // compute_ground_truth expects cosine data already normalized, as the index stores it.
  std::vector<float> stored = base;
  if (metric == Metric::Cosine) {
    for (std::size_t i = 0; i < n; ++i) normalize(stored.data() + i * dim, dim);
  }
  return recall_at_k(results, compute_ground_truth(stored.data(), n, dim, queries.data(), q, p.k, metric), p.k);
}

TEST(Auto, ShortVectorsWalkOnEveryDimension) {
  const auto data = make_clustered(3000, 0, 64, 20, 1);
  const AutoPlan plan = plan_auto(data.base.data.data(), 3000, 64);
  EXPECT_EQ(plan.params.nav_dim, 0u);
  EXPECT_EQ(plan.params.quantization, Quantization::SQ8);
  EXPECT_TRUE(plan.params.fast_build);
  EXPECT_TRUE(plan.profile.refined);
  EXPECT_FALSE(plan.profile.filled);
  EXPECT_NE(why(plan.profile, "nav_dim").find("below"), std::string::npos);
}

TEST(Auto, ConcentratedSpectrumWalksOnDirections) {
  const auto base = low_rank(3000, 512, 16, 2);
  const AutoPlan plan = plan_auto(base.data(), 3000, 512);
  EXPECT_GT(plan.params.nav_dim, 0u);
  EXPECT_LE(plan.params.nav_dim, 512u / 4);
  EXPECT_EQ(plan.params.nav_dim % 32, 0u);
  EXPECT_GT(plan.profile.rerank, 0u);
  EXPECT_GT(plan.profile.rerank_z, 0.0f);
  EXPECT_TRUE(plan.profile.filled);
}

TEST(Auto, SpreadSpectrumKeepsEveryDimension) {
  std::mt19937_64 rng(3);
  std::normal_distribution<float> normal;
  std::vector<float> base(3000 * 512);
  for (float& v : base) v = normal(rng);
  const AutoPlan plan = plan_auto(base.data(), 3000, 512);
  EXPECT_EQ(plan.params.nav_dim, 0u);
  EXPECT_NE(why(plan.profile, "nav_dim").find("only"), std::string::npos);
}

TEST(Auto, FixedSettingsWin) {
  const auto base = low_rank(2000, 512, 16, 4);
  AutoOptions options;
  options.fixed.nav_dim = 0;
  options.fixed.refine = false;
  options.fixed.rerank = 40;
  const AutoPlan plan = plan_auto(base.data(), 2000, 512, options);
  EXPECT_EQ(plan.params.nav_dim, 0u);
  EXPECT_FALSE(plan.profile.refined);
  EXPECT_EQ(plan.profile.rerank, 40u);
  EXPECT_EQ(why(plan.profile, "nav_dim"), "set by you");
  options.fixed.nav_dim = 600;
  EXPECT_THROW(plan_auto(base.data(), 2000, 512, options), std::invalid_argument);
}

// 4-bit walks keep 95% of the variance in at most half the dimensions, so they walk on more directions than
// 8-bit walks, and on some where the 8-bit rule (80% in a quarter) walks on none.
TEST(Auto, FourBitWalksKeepMoreDirections) {
  // 200 equal directions and a little noise in the rest: 80% needs 160 (over a quarter), 95% about 190.
  std::mt19937_64 rng(5);
  std::normal_distribution<float> normal;
  std::vector<float> base(3000 * 512);
  for (std::size_t i = 0; i < base.size(); ++i) base[i] = normal(rng) * (i % 512 < 200 ? 1.0f : 0.05f);
  AutoOptions four;
  four.fixed.code_bits = 4;
  const AutoPlan eight = plan_auto(base.data(), 3000, 512);
  const AutoPlan more = plan_auto(base.data(), 3000, 512, four);
  EXPECT_EQ(eight.params.nav_dim, 0u) << why(eight.profile, "nav_dim");
  EXPECT_GT(more.params.nav_dim, 512u / 4) << why(more.profile, "nav_dim");
  EXPECT_LE(more.params.nav_dim, 512u / 2);
  EXPECT_EQ(more.params.nav_dim % 32, 0u);
  EXPECT_NE(why(more.profile, "nav_dim").find("95%"), std::string::npos);
  // and build lighter: no fill pass (the refine pass's half beam is build_auto's)
  EXPECT_FALSE(more.profile.filled);
  EXPECT_EQ(why(more.profile, "fill_after").rfind("off: 4-bit", 0), 0u);
}

// nav_rotate: on when the walk is fixed to 4-bit codes on principal directions (round 17), off for 8-bit walks
// and for the width measured after the build, never without directions; the caller's setting always wins.
TEST(Auto, NavRotateOnForFourBitWalks) {
  const auto base = low_rank(3000, 512, 16, 2);
  const AutoPlan eight = plan_auto(base.data(), 3000, 512);
  ASSERT_GT(eight.params.nav_dim, 0u);
  EXPECT_FALSE(eight.params.nav_rotate);
  EXPECT_EQ(why(eight.profile, "nav_rotate").rfind("off: 8-bit", 0), 0u);

  AutoOptions four;
  four.fixed.code_bits = 4;
  const AutoPlan rotated = plan_auto(base.data(), 3000, 512, four);
  EXPECT_TRUE(rotated.params.nav_rotate);
  EXPECT_EQ(why(rotated.profile, "nav_rotate").rfind("on: ", 0), 0u);

  four.fixed.nav_rotate = false;
  const AutoPlan declined = plan_auto(base.data(), 3000, 512, four);
  EXPECT_FALSE(declined.params.nav_rotate);
  EXPECT_EQ(why(declined.profile, "nav_rotate"), "set by you");

  AutoOptions measure;
  measure.measure_code_bits = true;
  measure.fixed.nav_dim = 128;
  const AutoPlan measured = plan_auto(base.data(), 3000, 512, measure);
  ASSERT_TRUE(measured.measure_code_bits);
  EXPECT_FALSE(measured.params.nav_rotate);
  EXPECT_EQ(why(measured.profile, "nav_rotate").rfind("off: the code width", 0), 0u);

  AutoOptions everything;
  everything.fixed.code_bits = 4;
  everything.fixed.nav_dim = 0;
  const AutoPlan full = plan_auto(base.data(), 3000, 512, everything);
  EXPECT_FALSE(full.params.nav_rotate);
  EXPECT_EQ(why(full.profile, "nav_rotate"), "");
  everything.fixed.nav_rotate = true;
  const AutoPlan asked = plan_auto(base.data(), 3000, 512, everything);
  EXPECT_FALSE(asked.params.nav_rotate);
  EXPECT_EQ(why(asked.profile, "nav_rotate"), "off: only with principal directions");

  AutoOptions built;
  built.fixed.code_bits = 4;
  built.fixed.ef = 64;
  built.fixed.prefetch = std::pair<std::size_t, std::size_t>{0, 1};
  const auto index = build_auto(base.data(), nullptr, 3000, 512, built);
  EXPECT_TRUE(index->params().nav_rotate);
  EXPECT_EQ(index->params().code_bits, 4u);
}

// 4-bit codes: fixed, they are what the index walks, with the early-stopping re-rank; by default the build
// keeps 8 bits; with measure_code_bits it times both and says which it kept and why; below 128 codes it
// doesn't try.
TEST(Auto, CodeBitsFixedOrMeasured) {
  constexpr std::size_t n = 4000;
  constexpr std::size_t dim = 160;
  const auto data = make_clustered(n, 50, dim, 20, 31);
  AutoOptions fixed;
  fixed.fixed.code_bits = 4;
  const auto four = build_auto(data.base.data.data(), nullptr, n, dim, fixed);
  EXPECT_EQ(four->params().code_bits, 4u);
  EXPECT_GT(four->profile().rerank_z, 0.0f);
  EXPECT_EQ(why(four->profile(), "code_bits"), "set by you");

  const auto plain = build_auto(data.base.data.data(), nullptr, n, dim, AutoOptions{});
  EXPECT_EQ(plain->params().code_bits, 8u);
  EXPECT_EQ(why(plain->profile(), "code_bits").rfind("8: set code_bits=4", 0), 0u);

  AutoOptions measure;
  measure.measure_code_bits = true;
  const auto measured = build_auto(data.base.data.data(), nullptr, n, dim, measure);
  const std::string reason = why(measured->profile(), "code_bits");
  ASSERT_FALSE(reason.empty());
  EXPECT_EQ(reason[0] == '4', measured->params().code_bits == 4u) << reason;
  EXPECT_TRUE(reason[0] == '4' || reason[0] == '8') << reason;
  EXPECT_GE(measured->profile().recall_measured, 0.95f);

  const auto short_data = make_clustered(2000, 10, 64, 10, 32);
  const auto short_index = build_auto(short_data.base.data.data(), nullptr, 2000, 64, measure);
  EXPECT_EQ(short_index->params().code_bits, 8u);
  EXPECT_EQ(why(short_index->profile(), "code_bits").rfind("8: below 128", 0), 0u);

  AutoOptions bad;
  bad.fixed.code_bits = 3;
  EXPECT_THROW(plan_auto(data.base.data.data(), n, dim, bad), std::invalid_argument);
}

// measure_code_bits where the widths want different direction counts (here 8 bits none, 4 bits 96): 8 bits on
// the 8-bit rule's count and 4 bits on both counts are built on a sample and timed, the winner is built, and
// the reason names every arm.
TEST(Auto, MeasuredCodeBitsTriesEachWidthOnItsOwnDirections) {
  constexpr std::size_t n = 24000;
  constexpr std::size_t dim = 256;
  std::mt19937_64 rng(45);
  std::normal_distribution<float> normal;
  std::vector<float> data(n * dim);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = normal(rng) * (i % dim < 100 ? 1.0f : 0.05f);
  AutoOptions four;
  four.fixed.code_bits = 4;
  const std::size_t nav8 = plan_auto(data.data(), n, dim, AutoOptions{}).params.nav_dim;
  const std::size_t nav4 = plan_auto(data.data(), n, dim, four).params.nav_dim;
  ASSERT_NE(nav8, nav4);

  AutoOptions measure;
  measure.measure_code_bits = true;
  const auto index = build_auto(data.data(), nullptr, n, dim, measure);
  const std::string reason = why(index->profile(), "code_bits");
  EXPECT_NE(reason.find("8 bits on " + std::to_string(nav8) + " directions"), std::string::npos) << reason;
  EXPECT_NE(reason.find("4 bits on " + std::to_string(nav8) + " directions"), std::string::npos) << reason;
  EXPECT_NE(reason.find("4 bits on " + std::to_string(nav4) + " directions"), std::string::npos) << reason;
  ASSERT_TRUE(reason[0] == '4' || reason[0] == '8') << reason;
  const bool four_bits = reason[0] == '4';
  EXPECT_EQ(index->params().code_bits, four_bits ? 4u : 8u);
  const std::size_t nav = index->params().nav_dim;
  EXPECT_TRUE(nav == nav8 || (four_bits && nav == nav4)) << nav;
  EXPECT_NE(why(index->profile(), "nav_dim").find("from the code_bits trial"), std::string::npos)
      << why(index->profile(), "nav_dim");
  EXPECT_GE(index->profile().recall_measured, 0.95f);
}

// code_bits fixed to 4 where the 4-bit and 8-bit rules' counts differ: 4-bit walks on both are built on a
// sample and timed, and the faster count is built (Simple Wikipedia: the 4-bit rule's 1248 directions cost more
// to project each query on than they saved). Not when nav_dim is fixed.
TEST(Auto, FourBitWalksTimeBothDirectionCounts) {
  constexpr std::size_t n = 24000;
  constexpr std::size_t dim = 256;
  std::mt19937_64 rng(45);
  std::normal_distribution<float> normal;
  std::vector<float> data(n * dim);
  for (std::size_t i = 0; i < data.size(); ++i) data[i] = normal(rng) * (i % dim < 100 ? 1.0f : 0.05f);
  AutoOptions four;
  four.fixed.code_bits = 4;
  const std::size_t nav8 = plan_auto(data.data(), n, dim, AutoOptions{}).params.nav_dim;
  const std::size_t nav4 = plan_auto(data.data(), n, dim, four).params.nav_dim;
  ASSERT_NE(nav8, nav4);

  const auto index = build_auto(data.data(), nullptr, n, dim, four);
  EXPECT_EQ(index->params().code_bits, 4u);
  const std::size_t nav = index->params().nav_dim;
  EXPECT_TRUE(nav == nav8 || nav == nav4) << nav;
  const std::string reason = why(index->profile(), "nav_dim");
  EXPECT_EQ(reason.rfind("4-bit walks on the 4-bit and 8-bit rules' counts: the fastest", 0), 0u) << reason;
  EXPECT_NE(reason.find(std::to_string(nav8) + ": "), std::string::npos) << reason;
  EXPECT_NE(reason.find(std::to_string(nav4) + ": "), std::string::npos) << reason;
  EXPECT_GE(index->profile().recall_measured, 0.95f);

  four.fixed.nav_dim = nav4;
  four.fixed.ef = 64;
  const auto fixed = build_auto(data.data(), nullptr, n, dim, four);
  EXPECT_EQ(fixed->params().nav_dim, nav4);
  EXPECT_EQ(why(fixed->profile(), "nav_dim"), "set by you");
}

// The direction-count trial: a count among its candidates (none, 128 = dim / 2, the rule's), chosen with
// every candidate's timing in the reason, and the target reached; skipped when nav_dim is fixed or the
// data is too small for a sample worth building.
TEST(Auto, MeasuredDirectionCount) {
  constexpr std::size_t n = 24000;
  constexpr std::size_t dim = 256;
  const auto data = low_rank(n, dim, 24, 41);
  AutoOptions options;
  options.measure_nav = true;
  const auto index = build_auto(data.data(), nullptr, n, dim, options);
  const std::size_t nav = index->params().nav_dim;
  const std::size_t rule = plan_auto(data.data(), n, dim, AutoOptions{}).params.nav_dim;
  EXPECT_TRUE(nav == 0 || nav == 128 || nav == rule) << nav;
  const std::string reason = why(index->profile(), "nav_dim");
  EXPECT_EQ(reason.rfind("the fastest at the recall target on", 0), 0u) << reason;
  EXPECT_NE(reason.find("0: "), std::string::npos) << reason;
  EXPECT_NE(reason.find("128: "), std::string::npos) << reason;
  EXPECT_GE(index->profile().recall_measured, 0.95f);

  options.fixed.nav_dim = 64;
  const auto fixed = build_auto(data.data(), nullptr, n, dim, options);
  EXPECT_EQ(fixed->params().nav_dim, 64u);
  EXPECT_EQ(why(fixed->profile(), "nav_dim"), "set by you");

  AutoOptions small;
  small.measure_nav = true;
  const auto few = build_auto(data.data(), nullptr, 5000, dim, small);
  EXPECT_EQ(few->params().nav_dim, plan_auto(data.data(), 5000, dim, AutoOptions{}).params.nav_dim);
  EXPECT_EQ(why(few->profile(), "nav_dim").rfind("the fastest", 0), std::string::npos);
}

// check_walk: queries mostly outside the data's subspace (like text against images) don't walk on the data's
// directions when no walk serves them faster; without queries of your own, or with the rule's walk off,
// there is nothing to check.
TEST(Auto, CheckWalkOnYourQueries) {
  constexpr std::size_t n = 24000;
  constexpr std::size_t dim = 256;
  const auto data = low_rank(n, dim, 24, 43);
  ASSERT_NE(plan_auto(data.data(), n, dim, AutoOptions{}).params.nav_dim, 0u);  // the rule walks
  std::mt19937_64 rng(44);
  std::normal_distribution<float> normal;
  std::vector<float> queries(300 * dim);
  for (std::size_t i = 0; i < 300; ++i) {  // a data row plus a large component the directions can't see
    for (std::size_t d = 0; d < dim; ++d) queries[i * dim + d] = data[(i * 37) % n * dim + d] + 3.0f * normal(rng);
  }
  AutoOptions options;
  options.check_walk = true;
  options.queries = queries.data();
  options.query_count = 300;
  const auto index = build_auto(data.data(), nullptr, n, dim, options);
  const std::string reason = why(index->profile(), "nav_dim");
  EXPECT_NE(reason.find("timed on your queries"), std::string::npos) << reason;
  EXPECT_NE(reason.find("0: "), std::string::npos) << reason;
  EXPECT_GE(index->profile().recall_measured, 0.95f);

  // Queries like the data (rows of it, slightly moved) aren't shifted: no trial, the rule's walk.
  std::vector<float> alike(300 * dim);
  for (std::size_t i = 0; i < 300; ++i) {
    for (std::size_t d = 0; d < dim; ++d) alike[i * dim + d] = data[(i * 37 + 5) % n * dim + d] + 0.01f * normal(rng);
  }
  options.queries = alike.data();
  const auto same = build_auto(data.data(), nullptr, n, dim, options);
  EXPECT_EQ(why(same->profile(), "nav_dim").find("timed on"), std::string::npos) << why(same->profile(), "nav_dim");
  EXPECT_NE(same->params().nav_dim, 0u);

  AutoOptions without;
  without.check_walk = true;  // no queries of your own: the rule decides
  const auto plain = build_auto(data.data(), nullptr, n, dim, without);
  EXPECT_EQ(why(plain->profile(), "nav_dim").find("timed on"), std::string::npos);
}

TEST(Auto, RejectsBadInput) {
  const std::vector<float> one(8, 1.0f);
  EXPECT_THROW(plan_auto(nullptr, 0, 8), std::invalid_argument);
  AutoOptions options;
  options.recall = 1.5f;
  EXPECT_THROW(plan_auto(one.data(), 1, 8, options), std::invalid_argument);
}

TEST(Auto, BuildReachesTheRecallTargetOnUnseenQueries) {
  const auto data = make_clustered(6000, 200, 48, 30, 5);
  AutoOptions options;
  options.threads = 4;
  const auto index = build_auto(data.base.data.data(), nullptr, 6000, 48, options);
  const auto& p = index->profile();
  EXPECT_EQ(index->live_count(), 6000u);
  EXPECT_GE(p.recall_measured, 0.95f);
  EXPECT_GE(p.ef, 10u);
  EXPECT_FALSE(p.machine.empty());
  EXPECT_GE(recall_on(*index, data.base.data, data.queries.data, 48, Metric::L2), 0.92);
}

TEST(Auto, CalibratedBeamIsNeverBelowK) {
  // Easy data reaches the target at any beam; one below k was never measured (the search widens it to k).
  const auto data = make_clustered(300, 20, 32, 20, 2);
  const auto index = build_auto(data.base.data.data(), nullptr, 300, 32);
  EXPECT_GE(index->profile().ef, index->profile().k);
}

TEST(Auto, BuildWithDirectionsAndCosine) {
  const auto base = low_rank(3000, 512, 16, 6);
  const auto queries = low_rank(100, 512, 16, 6);  // same seed: the same subspace and clusters
  AutoOptions options;
  options.metric = Metric::Cosine;
  options.threads = 4;
  const auto index = build_auto(base.data(), nullptr, 3000, 512, options);
  EXPECT_GT(index->params().nav_dim, 0u);
  EXPECT_GE(index->profile().recall_measured, 0.95f);
  EXPECT_GE(recall_on(*index, base, queries, 512, Metric::Cosine), 0.9);
}

TEST(Auto, CalibratesOnGivenQueriesAndKeepsLabels) {
  const auto data = make_clustered(3000, 100, 32, 20, 7);
  std::vector<std::uint64_t> labels(3000);
  for (std::size_t i = 0; i < labels.size(); ++i) labels[i] = 1000 + 3 * i;
  AutoOptions options;
  options.queries = data.queries.data.data();
  options.query_count = 100;
  options.recall = 0.9f;
  options.threads = 2;
  const auto index = build_auto(data.base.data.data(), labels.data(), 3000, 32, options);
  EXPECT_GE(index->profile().recall_measured, 0.9f);
  const auto found = index->search(data.base.row(17), 1, {.ef = 64});
  ASSERT_EQ(found.size(), 1u);
  EXPECT_EQ(found[0].label, 1000u + 3 * 17);
}

TEST(Auto, FixedEfAndPrefetchSkipMeasurement) {
  const auto data = make_clustered(2000, 0, 32, 20, 8);
  AutoOptions options;
  options.fixed.ef = 40;
  options.fixed.prefetch = std::make_pair<std::size_t, std::size_t>(4, 1);
  const auto index = build_auto(data.base.data.data(), nullptr, 2000, 32, options);
  EXPECT_EQ(index->profile().ef, 40u);
  EXPECT_EQ(index->profile().recall_target, 0.0f);
  EXPECT_EQ(index->prefetch_settings(), (std::pair<std::size_t, std::size_t>(4, 1)));
}

TEST(Auto, ProfileSurvivesSaveLoadAndCompaction) {
  const auto data = make_clustered(3000, 0, 32, 20, 9);
  AutoOptions options;
  options.threads = 2;
  const auto index = build_auto(data.base.data.data(), nullptr, 3000, 32, options);
  const auto path = (std::filesystem::temp_directory_path() / "epzero_auto_profile.idx").string();
  index->save(path);
  const auto loaded = HnswIndex::load(path);
  std::filesystem::remove(path);
  const auto& a = index->profile();
  const auto& b = loaded->profile();
  EXPECT_EQ(a.ef, b.ef);
  EXPECT_EQ(a.k, b.k);
  EXPECT_EQ(a.rerank, b.rerank);
  EXPECT_EQ(a.recall_measured, b.recall_measured);
  EXPECT_EQ(a.calibrated_size, b.calibrated_size);
  EXPECT_EQ(a.machine, b.machine);
  EXPECT_EQ(a.notes, b.notes);
  EXPECT_TRUE(b.refined);
  // The same machine keeps the timed setting; where the CPU can't be named (WebAssembly: "/wasm") a
  // loaded index can't tell it's the same machine, and keeps the default.
  const bool named = !a.machine.empty() && a.machine.front() != '/';
  const HnswIndex defaults(index->params());
  EXPECT_EQ(loaded->prefetch_settings(), named ? index->prefetch_settings() : defaults.prefetch_settings());
  index->remove(5);
  const auto compact = index->compacted(2);
  EXPECT_EQ(compact->profile().ef, a.ef);
  EXPECT_EQ(compact->prefetch_settings(), index->prefetch_settings());
}

TEST(Auto, RecalibrateAfterGrowthAndHealthAdvice) {
  const auto data = make_clustered(8000, 300, 32, 30, 11);
  AutoOptions options;
  options.threads = 2;
  options.capacity = 8000;
  auto index = build_auto(data.base.data.data(), nullptr, 2000, 32, options);
  // A quarter grown is fine; four times the vectors is not, and health says so.
  for (std::size_t i = 2000; i < 8000; ++i) index->add(i, data.base.row(i));
  auto health = check_health(*index);
  EXPECT_EQ(health.live, 8000u);
  EXPECT_NEAR(health.growth, 3.0, 1e-9);
  ASSERT_EQ(health.advice.size(), 1u);
  EXPECT_NE(health.advice[0].find("recalibrate"), std::string::npos);

  const auto [ef, reached] = recalibrate(*index, data.queries.data.data(), 300, 0.95f, 2);
  EXPECT_EQ(index->profile().ef, ef);
  EXPECT_GE(reached, 0.95f);
  EXPECT_EQ(index->profile().calibrated_size, 8000u);
  EXPECT_TRUE(check_health(*index).advice.empty());

  for (std::uint64_t i = 0; i < 2500; ++i) index->remove(i);
  health = check_health(*index);
  ASSERT_FALSE(health.advice.empty());
  EXPECT_NE(health.advice[0].find("compact"), std::string::npos);
}

TEST(Auto, HealthNoticesDataTheDirectionsDontFit) {
  // Built on data from one subspace, then flooded with data from another.
  auto first = low_rank(3000, 512, 16, 12);
  const auto second = low_rank(9000, 512, 16, 13);
  AutoOptions options;
  options.threads = 4;
  options.capacity = 12000;
  auto index = build_auto(first.data(), nullptr, 3000, 512, options);
  ASSERT_GT(index->params().nav_dim, 0u);
  EXPECT_GT(index->profile().nav_variance, 0.8f);
  EXPECT_NEAR(nav_variance(*index), index->profile().nav_variance, 0.03);
  for (std::size_t i = 0; i < 9000; ++i) index->add(3000 + i, second.data() + i * 512);
  const auto health = check_health(*index);
  EXPECT_LT(health.nav_variance_now, health.nav_variance_built - 0.05);
  EXPECT_TRUE(std::any_of(health.advice.begin(), health.advice.end(),
                          [](const std::string& a) { return a.find("rebuild") != std::string::npos; }));
}

TEST(Auto, CheckQueriesSeesAShift) {
  const auto data = make_clustered(4000, 200, 32, 20, 16);
  AutoOptions options;
  options.threads = 2;
  const auto index = build_auto(data.base.data.data(), nullptr, 4000, 32, options);
  const auto same = check_queries(*index, data.queries.data.data(), 200);
  EXPECT_FALSE(same.shifted);
  EXPECT_TRUE(same.advice.empty());
  std::vector<float> far = data.queries.data;
  std::mt19937_64 rng(4);
  std::normal_distribution<float> noise(0.0f, 4.0f);
  for (float& v : far) v += noise(rng);
  const auto shifted = check_queries(*index, far.data(), 200);
  EXPECT_TRUE(shifted.shifted);
  EXPECT_GT(shifted.ratio, 1.5);
  ASSERT_EQ(shifted.advice.size(), 1u);
  EXPECT_THROW(check_queries(*index, nullptr, 0), std::invalid_argument);
}

TEST(Auto, GetVectorReturnsWhatIsStored) {
  const auto data = make_clustered(500, 0, 16, 5, 14);
  HnswParams params;
  params.dim = 16;
  params.max_elements = 500;
  params.metric = Metric::Cosine;
  HnswIndex index(params);
  index.add(7, data.base.row(3));
  std::vector<float> out(16), expected(data.base.row(3), data.base.row(3) + 16);
  normalize(expected.data(), 16);
  ASSERT_TRUE(index.get_vector(7, out.data()));
  for (std::size_t d = 0; d < 16; ++d) EXPECT_FLOAT_EQ(out[d], expected[d]);
  EXPECT_FALSE(index.get_vector(8, out.data()));
  EXPECT_EQ(index.live_labels(), std::vector<std::uint64_t>{7});
}

// A file the released 0.4.0 wrote (format v4, before the storage flags and the v5 profile fields):
// every release must keep reading it. Written by epzero 0.4.0 from PyPI:
//   x = np.random.default_rng(7).normal(size=(300, 16)).astype(np.float32)
//   epzero.build(x, metric="cosine", ef=24, prefetch=(8, 2), threads=1, seed=5).save(...)
// and its search(x[:3], k=3) returned [[0, 6, 23], [1, 162, 101], [2, 118, 36]].
TEST(Auto, ReadsTheFormatThatVersion040Wrote) {
  const auto index = HnswIndex::load(std::string(EPZERO_TEST_DATA) + "/v4-from-0.4.0.epzero");
  const auto& p = index->profile();
  EXPECT_EQ(index->live_count(), 300u);
  EXPECT_EQ(index->params().metric, Metric::Cosine);
  EXPECT_EQ(p.ef, 24u);
  EXPECT_TRUE(p.refined);
  EXPECT_EQ(p.calibrated_size, 0u);  // not in v4
  EXPECT_FALSE(index->params().half_vectors);
  const std::vector<std::vector<std::uint64_t>> expected = {{0, 6, 23}, {1, 162, 101}, {2, 118, 36}};
  std::vector<float> query(16);
  for (std::uint64_t q = 0; q < 3; ++q) {
    ASSERT_TRUE(index->get_vector(q, query.data()));
    const auto found = index->search(query.data(), 3, {.ef = p.ef, .rerank = p.rerank, .rerank_z = p.rerank_z});
    ASSERT_EQ(found.size(), 3u);
    for (std::size_t i = 0; i < 3; ++i) EXPECT_EQ(found[i].label, expected[q][i]);
  }
}

TEST(Auto, ProfiledIndexesWriteVersion5) {
  const auto data = make_clustered(500, 0, 16, 5, 15);
  AutoOptions options;
  options.threads = 1;
  const auto index = build_auto(data.base.data.data(), nullptr, 500, 16, options);
  const auto path = (std::filesystem::temp_directory_path() / "epzero_v5.idx").string();
  index->save(path);
  std::ifstream in(path, std::ios::binary);
  char header[12];
  in.read(header, sizeof(header));
  in.close();
  std::filesystem::remove(path);
  std::uint32_t version;
  std::memcpy(&version, header + 8, sizeof(version));
  EXPECT_EQ(version, 5u);
}

TEST(Auto, PlainIndexesKeepTheOlderFormat) {
  HnswParams params;
  params.dim = 8;
  params.max_elements = 10;
  HnswIndex index(params);
  const std::vector<float> v(8, 1.0f);
  index.add(1, v.data());
  const auto path = (std::filesystem::temp_directory_path() / "epzero_plain_format.idx").string();
  index.save(path);
  std::ifstream in(path, std::ios::binary);
  char header[12];
  in.read(header, sizeof(header));
  in.close();
  std::filesystem::remove(path);
  std::uint32_t version;
  std::memcpy(&version, header + 8, sizeof(version));
  EXPECT_EQ(version, 2u);  // readable by older builds
}

TEST(Auto, FixedEfSkipsTrialAndBuildsCleanly) {
  const auto base = low_rank(1200, 256, 24, 31);
  AutoOptions opts;
  opts.threads = 2;
  opts.fixed.ef = 64;
  opts.fixed.code_bits = 4;
  opts.fixed.prefetch = std::make_pair<std::size_t, std::size_t>(8, 1);
  opts.measure_nav = true;
  const auto index = build_auto(base.data(), nullptr, 1200, 256, opts);
  EXPECT_EQ(index->profile().ef, 64u);
  EXPECT_EQ(index->params().code_bits, 4u);
  EXPECT_EQ(index->live_count(), 1200u);
}

TEST(Auto, BuildPresetsFastAndStreaming) {
  const auto base = low_rank(2000, 256, 24, 39);
  AutoOptions fast_opts;
  fast_opts.preset = BuildPreset::Fast;
  fast_opts.recall = 0.95f;
  const AutoPlan fast_plan = plan_auto(base.data(), 2000, 256, fast_opts);
  EXPECT_FALSE(fast_plan.profile.refined);
  EXPECT_FALSE(fast_plan.profile.filled);

  // When code_dim >= 128 (e.g. wide/flat spectrum), Fast preset also selects 4-bit codes at moderate recall.
  std::mt19937_64 rng(901);
  std::normal_distribution<float> normal;
  std::vector<float> flat(1500 * 256);
  for (float& v : flat) v = normal(rng);
  const AutoPlan fast_flat = plan_auto(flat.data(), 1500, 256, fast_opts);
  EXPECT_EQ(fast_flat.code_bits, 4u);
  EXPECT_FALSE(fast_flat.profile.refined);

  AutoOptions stream_opts;
  stream_opts.preset = BuildPreset::Streaming;
  const AutoPlan stream_plan = plan_auto(base.data(), 2000, 256, stream_opts);
  EXPECT_EQ(stream_plan.params.extra_backlinks, 2u);
  EXPECT_TRUE(stream_plan.profile.refined);

  // HighRecall / adaptive M (M=0): flat isotropic dim>=64 selects M=32, ef_construction>=300;
  // concentrated spectrum selects M=24, ef_construction>=240.
  AutoOptions hr_opts;
  hr_opts.preset = BuildPreset::HighRecall;
  hr_opts.recall = 0.98f;
  const AutoPlan hr_flat = plan_auto(flat.data(), 1500, 256, hr_opts);
  EXPECT_EQ(hr_flat.params.M, 32u);
  EXPECT_GE(hr_flat.params.ef_construction, 300u);
  const AutoPlan hr_low = plan_auto(base.data(), 2000, 256, hr_opts);
  EXPECT_EQ(hr_low.params.M, 24u);
  EXPECT_GE(hr_low.params.ef_construction, 240u);
}

}  // namespace
}  // namespace epzero
