// epzero-node: a data node of the Epzero cluster. Hosts shard copies (each a durable epzero::Database)
// and serves the gRPC protocol in proto/epzero/v1/epzero.proto.
//
// Replication is primary/backup per shard. The primary logs and applies a write, forwards the
// same log records (same LSNs) to its replica and waits for it before acknowledging, so an
// acknowledged write normally lives on two machines. If the replica is down the primary keeps
// accepting writes ("replicated": false in the reply) and the replica catches up when it returns,
// from the primary's log or, if a checkpoint folded that away, from a snapshot. Epochs fence off
// stale primaries after a failover.

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>

#include "epzero/binary.h"
#include "epzero/database.h"
#include "epzero/multivector.h"
#include "epzero/sparse.h"
#include "epzero/v1/epzero.grpc.pb.h"

namespace fs = std::filesystem;
namespace pb = epzero::v1;
using grpc::ServerContext;
using grpc::StatusCode;
using Clock = std::chrono::steady_clock;

namespace {

struct Config {
  std::string listen = "0.0.0.0:7000";
  std::string advertise;  // address peers use to reach this node (default: listen)
  std::string name = "node";
  std::string data = "/var/lib/epzero/data";
  std::string token;       // required by Crash
  std::string auth_token;  // optional Bearer token required on every RPC (Authorization: Bearer <token>)
  std::string tls_cert;    // optional PEM certificate chain for gRPC TLS
  std::string tls_key;     // optional PEM private key for gRPC TLS
  std::string tls_ca;      // optional PEM CA bundle for dialing peer nodes over gRPC TLS
  std::string tls_server_name;  // optional TLS server name override for peer connections
  epzero::HnswParams params{.dim = 512, .metric = epzero::Metric::Cosine, .max_elements = 200'000, .M = 16,
                          .ef_construction = 128};
  epzero::SyncMode sync = epzero::SyncMode::Always;
  bool auto_grow = true;
  std::size_t multivector_dim = 0;
  bool multivector_sq8 = false;
  std::size_t min_in_sync_replicas = 0;  // >=1: reject writes if no in-sync replica is attached
};

std::string read_file_all(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read file: " + path);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool constant_time_equal(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  unsigned char diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  return diff == 0;
}

pb::Record to_proto(const epzero::LogRecord& r) {
  pb::Record out;
  out.set_type(static_cast<std::uint32_t>(r.type));
  out.set_lsn(r.lsn);
  out.set_label(r.label);
  out.mutable_vector()->Assign(r.vector.begin(), r.vector.end());
  return out;
}

epzero::LogRecord from_proto(const pb::Record& r) {
  return {static_cast<epzero::LogRecord::Type>(r.type()), r.lsn(), r.label(),
          std::vector<float>(r.vector().begin(), r.vector().end())};
}

// Role, epoch and peer survive restarts so a node comes back knowing what it was; it still waits
// for the router to confirm (Assign) before taking writes as a primary.
struct Assignment {
  pb::Role role = pb::ROLE_UNSPECIFIED;
  std::uint64_t epoch = 0;
  std::string peer;
};

class Shard {
 public:
  Shard(std::uint32_t id, const Config& config) : id_(id), dir_(fs::path(config.data) / ("shard-" + std::to_string(id))) {
    epzero::DatabaseOptions options;
    options.sync = config.sync;
    options.auto_grow = config.auto_grow;
    db_ = epzero::Database::open(dir_.string(), config.params, options);
    const fs::path sp_path = dir_ / "sparse.epzero";
    sparse_ = fs::exists(sp_path) ? epzero::SparseIndex::load(sp_path.string()) : epzero::SparseIndex();
    const fs::path bin_path = dir_ / "binary.epzero";
    if (fs::exists(bin_path)) {
      binary_ = std::make_unique<epzero::BinaryIndex>(epzero::BinaryIndex::load(bin_path.string()));
    } else {
      binary_ = std::make_unique<epzero::BinaryIndex>(epzero::BinaryParams{.dim_bits = config.params.dim});
    }
    if (config.multivector_dim > 0) {
      const fs::path mv_path = dir_ / "multivector.epzero";
      if (fs::exists(mv_path)) {
        multivector_ = std::make_unique<epzero::MultiVectorIndex>(epzero::MultiVectorIndex::load(mv_path.string()));
      } else {
        multivector_ = std::make_unique<epzero::MultiVectorIndex>(epzero::MultiVectorOptions{
            .dim = config.multivector_dim, .metric = config.params.metric, .quantize_sq8 = config.multivector_sq8});
      }
    }
    std::ifstream in(dir_ / "ASSIGNMENT");
    int role = 0;
    if (in >> role >> assignment_.epoch) {
      assignment_.role = static_cast<pb::Role>(role);
      in >> assignment_.peer;
    }
  }

  std::uint32_t id() const { return id_; }
  epzero::Database& db() { return *db_; }
  epzero::SparseIndex& sparse() { return sparse_; }
  epzero::MultiVectorIndex* multivector() { return multivector_.get(); }
  epzero::BinaryIndex& binary() { return *binary_; }
  void save_sparse() const {
    const fs::path tmp = dir_ / "sparse.epzero.tmp";
    sparse_.save(tmp.string());
    fs::rename(tmp, dir_ / "sparse.epzero");
  }
  void save_multivector() const {
    if (!multivector_) return;
    const fs::path tmp = dir_ / "multivector.epzero.tmp";
    multivector_->save(tmp.string());
    fs::rename(tmp, dir_ / "multivector.epzero");
  }
  void save_binary() const {
    if (!binary_) return;
    const fs::path tmp = dir_ / "binary.epzero.tmp";
    binary_->save(tmp.string());
    fs::rename(tmp, dir_ / "binary.epzero");
  }
  std::string export_sidecar_file(const char* filename) const {
    const fs::path p = dir_ / filename;
    if (!fs::exists(p)) return {};
    return read_file_all(p.string());
  }
  void import_sparse_snapshot(const std::string& bytes) {
    if (bytes.empty()) return;
    static std::atomic<std::uint64_t> seq{0};
    const fs::path tmp =
        dir_ / ("sparse.import-" + std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".tmp");
    struct Guard {
      fs::path p;
      bool active = true;
      ~Guard() {
        if (active) {
          std::error_code ec;
          fs::remove(p, ec);
        }
      }
    } guard{tmp};
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.flush();
      if (!out) throw std::runtime_error("failed writing temp sparse snapshot");
    }
    auto loaded = epzero::SparseIndex::load(tmp.string());
    fs::rename(tmp, dir_ / "sparse.epzero");
    guard.active = false;
    sparse_ = std::move(loaded);
  }
  void import_multivector_snapshot(const std::string& bytes) {
    if (bytes.empty()) return;
    static std::atomic<std::uint64_t> seq{0};
    const fs::path tmp =
        dir_ / ("multivector.import-" + std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".tmp");
    struct Guard {
      fs::path p;
      bool active = true;
      ~Guard() {
        if (active) {
          std::error_code ec;
          fs::remove(p, ec);
        }
      }
    } guard{tmp};
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.flush();
      if (!out) throw std::runtime_error("failed writing temp multivector snapshot");
    }
    auto loaded = std::make_unique<epzero::MultiVectorIndex>(epzero::MultiVectorIndex::load(tmp.string()));
    fs::rename(tmp, dir_ / "multivector.epzero");
    guard.active = false;
    multivector_ = std::move(loaded);
  }
  void import_binary_snapshot(const std::string& bytes) {
    if (bytes.empty()) return;
    static std::atomic<std::uint64_t> seq{0};
    const fs::path tmp =
        dir_ / ("binary.import-" + std::to_string(seq.fetch_add(1, std::memory_order_relaxed)) + ".tmp");
    struct Guard {
      fs::path p;
      bool active = true;
      ~Guard() {
        if (active) {
          std::error_code ec;
          fs::remove(p, ec);
        }
      }
    } guard{tmp};
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.flush();
      if (!out) throw std::runtime_error("failed writing temp binary snapshot");
    }
    auto loaded = std::make_unique<epzero::BinaryIndex>(epzero::BinaryIndex::load(tmp.string()));
    fs::rename(tmp, dir_ / "binary.epzero");
    guard.active = false;
    binary_ = std::move(loaded);
  }
  void remove_from_sidecars(std::uint64_t label) {
    std::unique_lock slock(sidecar_mu);
    if (sparse_.remove(label)) save_sparse();
    if (multivector_ && multivector_->remove(label)) save_multivector();
    if (binary_ && binary_->remove(label)) save_binary();
  }

  std::mutex mu;                      // writes, role changes and forwarding, in log order
  mutable std::shared_mutex sidecar_mu;  // guards sparse_, multivector_, and binary_ against concurrent reads/writes
  std::condition_variable caught_up;  // signalled when a catch-up finishes
  bool force_snapshot = false;        // guarded by mu
  bool catch_up_active = false;       // guarded by mu; deduplicates per-shard catch-up threads
  std::atomic<bool> catching_up{false};
  std::atomic<bool> confirmed{false}; // the router has (re)assigned us since start
  std::atomic<bool> in_sync{false};   // primary: forwarding to replica; replica: caught up
  std::unique_ptr<pb::Node::Stub> peer_stub;

  Assignment assignment() const {
    std::lock_guard lock(assignment_mu_);
    return assignment_;
  }
  void set_assignment(const Assignment& a) {
    {
      std::lock_guard lock(assignment_mu_);
      assignment_ = a;
    }
    const fs::path temp = dir_ / "ASSIGNMENT.tmp";
    {
      std::ofstream out(temp, std::ios::trunc);
      out << static_cast<int>(a.role) << ' ' << a.epoch << ' ' << (a.peer.empty() ? "-" : a.peer) << '\n';
    }
    fs::rename(temp, dir_ / "ASSIGNMENT");
  }

 private:
  std::uint32_t id_;
  fs::path dir_;
  std::unique_ptr<epzero::Database> db_;
  epzero::SparseIndex sparse_;
  std::unique_ptr<epzero::MultiVectorIndex> multivector_;
  std::unique_ptr<epzero::BinaryIndex> binary_;
  mutable std::mutex assignment_mu_;
  Assignment assignment_;
};

class NodeService final : public pb::Node::Service {
 public:
  explicit NodeService(Config config) : config_(std::move(config)), started_(now_ms()) {
    // Re-open every shard this node held before a restart.
    if (fs::exists(config_.data)) {
      for (const auto& entry : fs::directory_iterator(config_.data)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with("shard-")) shard(static_cast<std::uint32_t>(std::stoul(name.substr(6))), true);
      }
    }
  }

  ~NodeService() override {
    std::vector<CatchUpTask> tasks;
    {
      std::lock_guard lock(catch_up_threads_mu_);
      stopping_.store(true, std::memory_order_release);
      tasks.swap(catch_up_threads_);
    }
    stop_cv_.notify_all();
    for (auto& task : tasks) {
      if (task.thread.joinable()) task.thread.join();
    }
  }

  grpc::Status check_auth(const ServerContext* ctx) const {
    if (config_.auth_token.empty()) return grpc::Status::OK;
    if (ctx == nullptr) return {StatusCode::UNAUTHENTICATED, "missing auth context"};
    const auto& md = ctx->client_metadata();
    const auto it = md.find("authorization");
    if (it == md.end()) return {StatusCode::UNAUTHENTICATED, "missing authorization header"};
    const std::string expected = "Bearer " + config_.auth_token;
    const std::string_view got(it->second.data(), it->second.size());
    if (!constant_time_equal(got, expected)) return {StatusCode::UNAUTHENTICATED, "invalid bearer token"};
    return grpc::Status::OK;
  }

  grpc::Status Upsert(ServerContext* ctx, const pb::UpsertRequest* req, pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    const std::size_t dim = config_.params.dim;
    const std::size_t n = static_cast<std::size_t>(req->labels_size());
    if (n == 0 || static_cast<std::size_t>(req->vectors_size()) != n * dim) {
      return {StatusCode::INVALID_ARGUMENT, "expected labels.size() * dim vector values"};
    }
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && (!s->in_sync || !s->peer_stub)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    try {
      if (!s->db().trained()) {
        s->db().train(req->vectors().data(), n);
      }
      std::vector<epzero::LogRecord> records;
      if (n == 1) {
        records.push_back(s->db().upsert(req->labels(0), req->vectors().data()));
      } else {
        records = s->db().upsert_batch(req->labels().data(), req->vectors().data(), n);
      }
      reply->set_lsn(s->db().last_lsn());
      reply->set_replicated(forward(*s, records));
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::length_error& e) {
      return {StatusCode::RESOURCE_EXHAUSTED, e.what()};
    } catch (const std::logic_error& e) {
      return {StatusCode::FAILED_PRECONDITION, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Remove(ServerContext* ctx, const pb::RemoveRequest* req, pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && (!s->in_sync || !s->peer_stub)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    try {
      const auto record = s->db().remove(req->label());
      s->remove_from_sidecars(req->label());
      reply->set_lsn(s->db().last_lsn());
      reply->set_replicated(record ? forward(*s, {*record}) : true);
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Search(ServerContext* ctx, const pb::SearchRequest* req, pb::SearchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    if (static_cast<std::size_t>(req->query_size()) != config_.params.dim) {
      return {StatusCode::INVALID_ARGUMENT, "query has the wrong dimension"};
    }
    for (float v : req->query()) {
      if (!std::isfinite(v)) return {StatusCode::INVALID_ARGUMENT, "query contains non-finite value"};
    }
    try {
      epzero::SearchStats stats;
      const auto start = Clock::now();
      const auto hits = s->db().search(req->query().data(), std::max(1u, req->k()),
                                       {.ef = std::max<std::size_t>(req->ef(), 16), .stats = &stats});
      reply->set_micros(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
      reply->set_distance_computations(stats.distance_computations);
      for (const auto& h : hits) {
        auto* hit = reply->add_hits();
        hit->set_label(h.label);
        hit->set_distance(h.distance);
      }
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Replicate(ServerContext* ctx, const pb::ReplicateRequest* req, pb::ReplicateReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    // A forward can race with our own catch-up; wait for it rather than report a gap.
    s->caught_up.wait_for(lock, std::chrono::seconds(20), [&] { return !s->catching_up; });
    const Assignment a = s->assignment();
    if (a.role != pb::ROLE_REPLICA || req->epoch() != a.epoch) {
      return {StatusCode::FAILED_PRECONDITION, "not a replica in this epoch"};
    }
    std::vector<epzero::LogRecord> records;
    records.reserve(static_cast<std::size_t>(req->records_size()));
    for (const auto& r : req->records()) records.push_back(from_proto(r));
    try {
      s->db().apply(records);
      for (const auto& r : records) {
        if (r.type == epzero::LogRecord::Type::Remove) s->remove_from_sidecars(r.label);
      }
    } catch (const std::exception& e) {
      s->in_sync = false;
      lock.unlock();
      catch_up_async(s->id());
      return {StatusCode::OUT_OF_RANGE, e.what()};  // gap: the primary stops forwarding until we fetch
    }
    reply->set_lsn(s->db().last_lsn());
    return grpc::Status::OK;
  }

  grpc::Status Fetch(ServerContext* ctx, const pb::FetchRequest* req, pb::FetchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    const Assignment a = s->assignment();
    if (a.role != pb::ROLE_PRIMARY || req->epoch() != a.epoch || req->replica_address() != a.peer) {
      return {StatusCode::FAILED_PRECONDITION, "not this replica's primary in this epoch"};
    }
    try {
      std::optional<std::vector<epzero::LogRecord>> records;
      if (!req->force_snapshot() && req->after_lsn() <= s->db().last_lsn()) records = s->db().records_since(req->after_lsn());
      if (records) {
        for (const auto& r : *records) *reply->add_records() = to_proto(r);
      } else {
        auto [lsn, bytes] = s->db().export_snapshot();
        reply->set_has_snapshot(true);
        reply->set_snapshot_lsn(lsn);
        reply->set_snapshot(std::move(bytes));
      }
      {
        std::shared_lock slock(s->sidecar_mu);
        if (auto sp = s->export_sidecar_file("sparse.epzero"); !sp.empty()) reply->set_sparse_snapshot(std::move(sp));
        if (auto mv = s->export_sidecar_file("multivector.epzero"); !mv.empty()) reply->set_multivector_snapshot(std::move(mv));
        if (auto bn = s->export_sidecar_file("binary.epzero"); !bn.empty()) reply->set_binary_snapshot(std::move(bn));
      }
      // From here on every write is forwarded; it queues behind the replica applying this reply.
      s->in_sync = true;
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Assign(ServerContext* ctx, const pb::AssignRequest* req, pb::AssignReply*) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    try {
      Shard* s = shard(req->shard(), true);
      bool start_catch_up = false;
      {
        std::unique_lock lock(s->mu);
        const Assignment previous = s->assignment();
        if (req->epoch() < previous.epoch) return {StatusCode::FAILED_PRECONDITION, "stale epoch"};
        s->set_assignment({req->role(), req->epoch(), req->peer()});
        s->confirmed = true;
        s->in_sync = false;
        s->peer_stub = req->peer().empty() ? nullptr : stub(req->peer());
        if (req->role() == pb::ROLE_REPLICA) {
          // An ex-primary may hold acknowledged-only-locally writes the new primary never saw.
          s->force_snapshot = previous.role == pb::ROLE_PRIMARY && previous.epoch < req->epoch();
          start_catch_up = true;
        }
      }
      if (start_catch_up) catch_up_async(s->id());
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Status(ServerContext* ctx, const pb::StatusRequest*, pb::StatusReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    try {
      reply->set_node(config_.name);
      reply->set_started_unix_ms(started_);
      reply->set_simd(std::string(epzero::to_string(epzero::active_simd_level())));
      std::shared_lock lock(shards_mu_);
      for (const auto& [id, s] : shards_) {
        auto* out = reply->add_shards();
        out->set_shard(id);
        const Assignment a = s->assignment();
        out->set_role(s->confirmed.load(std::memory_order_acquire) ? a.role : pb::ROLE_UNSPECIFIED);
        out->set_epoch(a.epoch);
        out->set_peer(a.peer);
        out->set_lsn(s->db().last_lsn());
        out->set_vectors(s->db().size());
        out->set_in_sync(s->in_sync.load(std::memory_order_acquire) && !s->catching_up.load(std::memory_order_acquire));
      }
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Crash(ServerContext*, const pb::CrashRequest* req, pb::CrashReply*) override {
    if (config_.token.empty() || req->token() != config_.token) return {StatusCode::PERMISSION_DENIED, "bad token"};
    std::cerr << "chaos: crashing on request\n";
    std::thread([] {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));  // let the reply leave
      std::_Exit(137);                                              // no destructors, no flush: a crash
    }).detach();
    return grpc::Status::OK;
  }

  grpc::Status Health(ServerContext* ctx, const pb::HealthRequest* req, pb::HealthReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    try {
      const auto h = s->db().health(req->threads());
      reply->set_live(h.live);
      reply->set_deleted(h.deleted);
      reply->set_growth(static_cast<float>(h.growth));
      reply->set_nav_variance_built(static_cast<float>(h.nav_variance_built));
      reply->set_nav_variance_now(static_cast<float>(h.nav_variance_now));
      reply->set_code_error(static_cast<float>(h.code_error));
      std::string advice;
      for (std::size_t i = 0; i < h.advice.size(); ++i) {
        if (i > 0) advice += "; ";
        advice += h.advice[i];
      }
      reply->set_advice(std::move(advice));
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status Compact(ServerContext* ctx, const pb::CompactRequest* req, pb::CompactReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    try {
      reply->set_removed(s->db().compact(req->threads(), req->shrink_capacity()));
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status RetrainNav(ServerContext* ctx, const pb::RetrainNavRequest* req, pb::RetrainNavReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    try {
      s->db().retrain_nav(req->nav_dim(), req->threads());
      reply->set_lsn(s->db().last_lsn());
    } catch (const std::exception& e) {
      return {StatusCode::FAILED_PRECONDITION, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status RefineLinks(ServerContext* ctx, const pb::RefineLinksRequest* req, pb::RefineLinksReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    try {
      reply->set_updated(s->db().refine_links(req->threads(), req->ef(), req->first(), req->around()));
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status UpsertSparse(ServerContext* ctx, const pb::UpsertSparseRequest* req, pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && !s->in_sync.load(std::memory_order_acquire)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    {
      std::unique_lock sidecar_lock(s->sidecar_mu);
      try {
        for (const auto& item : req->items()) {
          if (item.indices_size() != item.values_size()) {
            return {StatusCode::INVALID_ARGUMENT, "sparse indices and values must have equal length"};
          }
          s->sparse().add(item.label(), item.indices().data(), item.values().data(),
                          static_cast<std::size_t>(item.indices_size()));
        }
        s->save_sparse();
      } catch (const std::exception& e) {
        return {StatusCode::INVALID_ARGUMENT, e.what()};
      }
    }
    pb::ReplicateSidecarRequest sreq;
    sreq.set_shard(s->id());
    sreq.set_epoch(s->assignment().epoch);
    for (const auto& item : req->items()) *sreq.add_sparse_items() = item;
    reply->set_lsn(s->db().last_lsn());
    reply->set_replicated(forward_sidecar(*s, sreq));
    return grpc::Status::OK;
  }

  grpc::Status SearchSparse(ServerContext* ctx, const pb::SearchSparseRequest* req, pb::SearchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    if (req->indices_size() != req->values_size()) {
      return {StatusCode::INVALID_ARGUMENT, "sparse query indices and values must have equal length"};
    }
    const auto start = Clock::now();
    const auto k = std::max(1u, req->k());
    try {
      std::shared_lock sidecar_lock(s->sidecar_mu);
      const auto hits = req->allowed_labels_size() > 0
                            ? s->sparse().search_filtered(req->indices().data(), req->values().data(),
                                                          static_cast<std::size_t>(req->indices_size()), k,
                                                          req->allowed_labels().data(),
                                                          static_cast<std::size_t>(req->allowed_labels_size()))
                            : s->sparse().search(req->indices().data(), req->values().data(),
                                                 static_cast<std::size_t>(req->indices_size()), k);
      reply->set_micros(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
      for (const auto& h : hits) {
        auto* hit = reply->add_hits();
        hit->set_label(h.label);
        hit->set_distance(h.distance);
      }
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status UpsertMultiVector(ServerContext* ctx, const pb::UpsertMultiVectorRequest* req,
                                 pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    if (!s->multivector()) return {StatusCode::FAILED_PRECONDITION, "node started without --multivector-dim"};
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && !s->in_sync.load(std::memory_order_acquire)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    {
      std::unique_lock sidecar_lock(s->sidecar_mu);
      const std::size_t mv_dim = s->multivector()->dim();
      try {
        for (const auto& item : req->items()) {
          if (item.num_tokens() == 0 || static_cast<std::size_t>(item.tokens_size()) != item.num_tokens() * mv_dim) {
            return {StatusCode::INVALID_ARGUMENT, "multivector tokens length must equal num_tokens * mv_dim"};
          }
          s->multivector()->add(item.label(), item.tokens().data(), item.num_tokens());
        }
        s->save_multivector();
      } catch (const std::exception& e) {
        return {StatusCode::INVALID_ARGUMENT, e.what()};
      }
    }
    pb::ReplicateSidecarRequest sreq;
    sreq.set_shard(s->id());
    sreq.set_epoch(s->assignment().epoch);
    for (const auto& item : req->items()) *sreq.add_multivector_items() = item;
    reply->set_lsn(s->db().last_lsn());
    reply->set_replicated(forward_sidecar(*s, sreq));
    return grpc::Status::OK;
  }

  grpc::Status SearchMultiVector(ServerContext* ctx, const pb::SearchMultiVectorRequest* req,
                                 pb::SearchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    if (!s->multivector()) return {StatusCode::FAILED_PRECONDITION, "node started without --multivector-dim"};
    const std::size_t mv_dim = s->multivector()->dim();
    if (req->num_tokens() == 0 || static_cast<std::size_t>(req->query_tokens_size()) != req->num_tokens() * mv_dim) {
      return {StatusCode::INVALID_ARGUMENT, "multivector query_tokens length must equal num_tokens * mv_dim"};
    }
    const auto start = Clock::now();
    const auto k = std::max(1u, req->k());
    try {
      std::shared_lock sidecar_lock(s->sidecar_mu);
      const auto hits = req->allowed_labels_size() > 0
                            ? s->multivector()->search_filtered(req->query_tokens().data(), req->num_tokens(), k,
                                                                req->allowed_labels().data(),
                                                                static_cast<std::size_t>(req->allowed_labels_size()))
                            : s->multivector()->search(req->query_tokens().data(), req->num_tokens(), k,
                                                       req->candidate_docs());
      reply->set_micros(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
      for (const auto& h : hits) {
        auto* hit = reply->add_hits();
        hit->set_label(h.label);
        hit->set_distance(h.distance);
      }
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status UpsertBinary(ServerContext* ctx, const pb::UpsertBinaryRequest* req, pb::WriteReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    const std::size_t dim = config_.params.dim;
    const std::size_t n = static_cast<std::size_t>(req->labels_size());
    if (static_cast<std::size_t>(req->vectors_size()) != n * dim) {
      return {StatusCode::INVALID_ARGUMENT, "binary vectors length must equal labels.size() * dim"};
    }
    std::unique_lock lock(s->mu);
    if (grpc::Status st = check_primary(*s, req->epoch()); !st.ok()) return st;
    if (config_.min_in_sync_replicas >= 1 && !s->in_sync.load(std::memory_order_acquire)) {
      return {StatusCode::FAILED_PRECONDITION, "quorum unavailable: no in-sync replica"};
    }
    {
      std::unique_lock sidecar_lock(s->sidecar_mu);
      try {
        for (std::size_t i = 0; i < n; ++i) {
          s->binary().add_float(req->labels(static_cast<int>(i)), req->vectors().data() + i * dim, dim);
        }
        s->save_binary();
      } catch (const std::exception& e) {
        return {StatusCode::INVALID_ARGUMENT, e.what()};
      }
    }
    pb::ReplicateSidecarRequest sreq;
    sreq.set_shard(s->id());
    sreq.set_epoch(s->assignment().epoch);
    for (std::size_t i = 0; i < n; ++i) sreq.add_binary_labels(req->labels(static_cast<int>(i)));
    for (int i = 0; i < req->vectors_size(); ++i) sreq.add_binary_vectors(req->vectors(i));
    reply->set_lsn(s->db().last_lsn());
    reply->set_replicated(forward_sidecar(*s, sreq));
    return grpc::Status::OK;
  }

  grpc::Status SearchBinary(ServerContext* ctx, const pb::SearchBinaryRequest* req, pb::SearchReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    const std::size_t dim = config_.params.dim;
    if (static_cast<std::size_t>(req->query_size()) != dim) {
      return {StatusCode::INVALID_ARGUMENT, "binary query has the wrong dimension"};
    }
    const auto start = Clock::now();
    const auto k = std::max(1u, req->k());
    const auto ef = std::max<std::size_t>(req->ef(), 16);
    try {
      std::shared_lock sidecar_lock(s->sidecar_mu);
      const auto hits = req->allowed_labels_size() > 0
                            ? s->binary().search_filtered_float(req->query().data(), dim, k,
                                                                req->allowed_labels().data(),
                                                                static_cast<std::size_t>(req->allowed_labels_size()), ef)
                            : s->binary().search_float(req->query().data(), dim, k, ef);
      reply->set_micros(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count()));
      for (const auto& h : hits) {
        auto* hit = reply->add_hits();
        hit->set_label(h.label);
        hit->set_distance(h.distance);
      }
    } catch (const std::invalid_argument& e) {
      return {StatusCode::INVALID_ARGUMENT, e.what()};
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    return grpc::Status::OK;
  }

  grpc::Status ReplicateSidecar(ServerContext* ctx, const pb::ReplicateSidecarRequest* req,
                                pb::ReplicateSidecarReply* reply) override {
    if (grpc::Status st = check_auth(ctx); !st.ok()) return st;
    Shard* s = shard(req->shard(), false);
    if (!s) return {StatusCode::NOT_FOUND, "shard not hosted here"};
    std::unique_lock lock(s->mu);
    s->caught_up.wait_for(lock, std::chrono::seconds(20), [&] { return !s->catching_up; });
    const Assignment a = s->assignment();
    if (a.role != pb::ROLE_REPLICA || req->epoch() != a.epoch) {
      return {StatusCode::FAILED_PRECONDITION, "not a replica in this epoch"};
    }
    std::uint64_t applied = 0;
    std::unique_lock sidecar_lock(s->sidecar_mu);
    try {
      if (req->sparse_items_size() > 0) {
        for (const auto& item : req->sparse_items()) {
          if (item.indices_size() != item.values_size()) {
            return {StatusCode::INVALID_ARGUMENT, "sparse indices and values length mismatch"};
          }
          s->sparse().add(item.label(), item.indices().data(), item.values().data(),
                          static_cast<std::size_t>(item.indices_size()));
          ++applied;
        }
        s->save_sparse();
      }
      if (req->multivector_items_size() > 0 && s->multivector()) {
        const std::size_t mv_dim = s->multivector()->dim();
        for (const auto& item : req->multivector_items()) {
          if (item.num_tokens() == 0 || static_cast<std::size_t>(item.tokens_size()) != item.num_tokens() * mv_dim) {
            return {StatusCode::INVALID_ARGUMENT, "multivector tokens length mismatch"};
          }
          s->multivector()->add(item.label(), item.tokens().data(), item.num_tokens());
          ++applied;
        }
        s->save_multivector();
      }
      if (req->binary_labels_size() > 0) {
        const std::size_t dim = config_.params.dim;
        const std::size_t n = static_cast<std::size_t>(req->binary_labels_size());
        if (static_cast<std::size_t>(req->binary_vectors_size()) != n * dim) {
          return {StatusCode::INVALID_ARGUMENT, "binary vectors length mismatch"};
        }
        for (std::size_t i = 0; i < n; ++i) {
          s->binary().add_float(req->binary_labels(static_cast<int>(i)), req->binary_vectors().data() + i * dim, dim);
          ++applied;
        }
        s->save_binary();
      }
    } catch (const std::exception& e) {
      return {StatusCode::INTERNAL, e.what()};
    }
    reply->set_applied(applied);
    return grpc::Status::OK;
  }

 private:
  static std::uint64_t now_ms() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
  }

  void attach_auth(grpc::ClientContext& ctx) const {
    if (!config_.auth_token.empty()) {
      ctx.AddMetadata("authorization", "Bearer " + config_.auth_token);
    }
  }

  std::unique_ptr<pb::Node::Stub> stub(const std::string& address) {
    grpc::ChannelArguments args;
    args.SetMaxReceiveMessageSize(256 << 20);  // match server limit so >4 MiB snapshot Fetch succeeds
    args.SetMaxSendMessageSize(256 << 20);
    std::shared_ptr<grpc::ChannelCredentials> creds = grpc::InsecureChannelCredentials();
    if (!config_.tls_ca.empty()) {
      grpc::SslCredentialsOptions opts;
      opts.pem_root_certs = read_file_all(config_.tls_ca);
      creds = grpc::SslCredentials(opts);
      if (!config_.tls_server_name.empty()) {
        args.SetSslTargetNameOverride(config_.tls_server_name);
      }
    }
    return pb::Node::NewStub(grpc::CreateCustomChannel(address, creds, args));
  }

  Shard* shard(std::uint32_t id, bool create) {
    {
      std::shared_lock lock(shards_mu_);
      if (auto it = shards_.find(id); it != shards_.end()) return it->second.get();
    }
    if (!create) return nullptr;
    std::unique_lock lock(shards_mu_);
    auto& slot = shards_[id];
    if (!slot) slot = std::make_unique<Shard>(id, config_);
    return slot.get();
  }

  grpc::Status check_primary(Shard& s, std::uint64_t epoch) {
    const Assignment a = s.assignment();
    if (!s.confirmed || a.role != pb::ROLE_PRIMARY) return {StatusCode::FAILED_PRECONDITION, "not the primary"};
    if (epoch != a.epoch) return {StatusCode::FAILED_PRECONDITION, "stale epoch"};
    return grpc::Status::OK;
  }

  // Caller holds s.mu. Returns whether the replica applied the records.
  bool forward(Shard& s, const std::vector<epzero::LogRecord>& records) {
    if (!s.peer_stub || !s.in_sync) return false;
    pb::ReplicateRequest req;
    req.set_shard(s.id());
    req.set_epoch(s.assignment().epoch);
    for (const auto& r : records) *req.add_records() = to_proto(r);
    grpc::ClientContext ctx;
    attach_auth(ctx);
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(3));
    pb::ReplicateReply reply;
    const auto status = s.peer_stub->Replicate(&ctx, req, &reply);
    if (!status.ok()) s.in_sync = false;  // degraded until the replica fetches again
    return status.ok();
  }

  // Caller holds s.mu. Returns whether the replica applied the sidecar update.
  bool forward_sidecar(Shard& s, const pb::ReplicateSidecarRequest& req) {
    if (!s.peer_stub || !s.in_sync) return false;
    grpc::ClientContext ctx;
    attach_auth(ctx);
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
    pb::ReplicateSidecarReply reply;
    const auto status = s.peer_stub->ReplicateSidecar(&ctx, req, &reply);
    if (!status.ok()) s.in_sync = false;
    return status.ok();
  }

  // Replica: pull what we missed from the primary, retrying until caught up or reassigned.
  void catch_up_async(std::uint32_t id) {
    Shard* s = shard(id, false);
    if (!s) return;
    {
      std::unique_lock lock(s->mu);
      if (s->catch_up_active || stopping_.load(std::memory_order_acquire)) return;
      s->catch_up_active = true;
    }
    std::lock_guard tlock(catch_up_threads_mu_);
    // Reap completed catch-up threads so long-lived nodes do not accumulate finished thread handles.
    for (auto it = catch_up_threads_.begin(); it != catch_up_threads_.end();) {
      if (it->done->load(std::memory_order_acquire)) {
        if (it->thread.joinable()) it->thread.join();
        it = catch_up_threads_.erase(it);
      } else {
        ++it;
      }
    }
    if (stopping_.load(std::memory_order_acquire)) {
      std::unique_lock lock(s->mu);
      s->catch_up_active = false;
      return;
    }
    auto done = std::make_shared<std::atomic<bool>>(false);
    catch_up_threads_.push_back({std::thread([this, id, s, done] {
      struct ActiveGuard {
        Shard* s;
        std::shared_ptr<std::atomic<bool>> done;
        ~ActiveGuard() {
          {
            std::unique_lock lock(s->mu);
            s->catching_up = false;
            s->catch_up_active = false;
          }
          s->caught_up.notify_all();
          done->store(true, std::memory_order_release);
        }
      } active_guard{s, done};

      for (int attempt = 0; attempt < 600 && !stopping_.load(std::memory_order_acquire); ++attempt) {
        pb::FetchRequest req;
        Assignment a;
        std::unique_ptr<pb::Node::Stub> primary;
        {
          std::unique_lock lock(s->mu);
          a = s->assignment();
          if (a.role != pb::ROLE_REPLICA || a.peer.empty() || s->in_sync) return;
          s->catching_up = true;
          req.set_shard(id);
          req.set_epoch(a.epoch);
          req.set_after_lsn(s->db().last_lsn());
          req.set_replica_address(config_.advertise);
          req.set_force_snapshot(s->force_snapshot);
          primary = stub(a.peer);
        }
        // The RPC runs without our lock: the primary may be blocked forwarding to us.
        grpc::ClientContext ctx;
        attach_auth(ctx);
        ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(60));
        pb::FetchReply reply;
        const auto status = primary->Fetch(&ctx, req, &reply);
        bool caught = false;
        {
          std::unique_lock lock(s->mu);
          if (stopping_.load(std::memory_order_acquire)) return;
          const Assignment current = s->assignment();
          const bool still_same =
              current.role == pb::ROLE_REPLICA && current.epoch == a.epoch && current.peer == a.peer;
          try {
            if (status.ok() && still_same) {
              if (reply.has_snapshot()) s->db().import_snapshot(reply.snapshot_lsn(), reply.snapshot());
              std::vector<epzero::LogRecord> records;
              for (const auto& r : reply.records()) records.push_back(from_proto(r));
              s->db().apply(records);
              {
                std::unique_lock slock(s->sidecar_mu);
                if (!reply.sparse_snapshot().empty()) s->import_sparse_snapshot(reply.sparse_snapshot());
                if (!reply.multivector_snapshot().empty()) s->import_multivector_snapshot(reply.multivector_snapshot());
                if (!reply.binary_snapshot().empty()) s->import_binary_snapshot(reply.binary_snapshot());
              }
              s->force_snapshot = false;
              s->in_sync = true;
              caught = true;
            }
          } catch (const std::exception& e) {
            std::cerr << "shard " << id << ": catch-up failed: " << e.what() << '\n';
            s->force_snapshot = true;  // start over from a snapshot next time
          }
          s->catching_up = false;
        }
        s->caught_up.notify_all();
        if (caught) {
          std::cerr << "shard " << id << ": caught up at lsn " << s->db().last_lsn() << '\n';
          return;
        }
        std::unique_lock slock(catch_up_threads_mu_);
        stop_cv_.wait_for(slock, std::chrono::milliseconds(500),
                          [&] { return stopping_.load(std::memory_order_acquire); });
      }
    }), done});
  }

  struct CatchUpTask {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };

  Config config_;
  std::uint64_t started_;
  std::shared_mutex shards_mu_;
  std::map<std::uint32_t, std::unique_ptr<Shard>> shards_;
  std::atomic<bool> stopping_{false};
  std::mutex catch_up_threads_mu_;
  std::condition_variable stop_cv_;
  std::vector<CatchUpTask> catch_up_threads_;
};

Config parse(int argc, char** argv) {
  Config c;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--listen") c.listen = value();
    else if (arg == "--advertise") c.advertise = value();
    else if (arg == "--name") c.name = value();
    else if (arg == "--data") c.data = value();
    else if (arg == "--token-file") {
      std::ifstream in(value());
      std::getline(in, c.token);
    } else if (arg == "--dim") c.params.dim = std::stoul(value());
    else if (arg == "--max") c.params.max_elements = std::stoul(value());
    else if (arg == "--metric") {
      const std::string m = value();
      c.params.metric = m == "l2" ? epzero::Metric::L2 : m == "ip" ? epzero::Metric::InnerProduct : epzero::Metric::Cosine;
    } else if (arg == "--sync") {
      const std::string m = value();
      c.sync = m == "none" ? epzero::SyncMode::None : m == "batch" ? epzero::SyncMode::Batch : epzero::SyncMode::Always;
    } else if (arg == "--quantization") {
      const std::string q = value();
      if (q == "none") c.params.quantization = epzero::Quantization::None;
      else if (q == "sq8") c.params.quantization = epzero::Quantization::SQ8;
      else if (q == "rabitq") c.params.quantization = epzero::Quantization::RaBitQ;
      else throw std::invalid_argument("unknown quantization: " + q);
    } else if (arg == "--nav-dim") {
      c.params.nav_dim = std::stoul(value());
    } else if (arg == "--code-bits") {
      c.params.code_bits = std::stoul(value());
    } else if (arg == "--half-vectors") {
      c.params.half_vectors = true;
    } else if (arg == "--no-keep-vectors") {
      c.params.keep_vectors = false;
    } else if (arg == "--auth-token") {
      c.auth_token = value();
    } else if (arg == "--auth-token-file") {
      std::ifstream in(value());
      std::getline(in, c.auth_token);
    } else if (arg == "--tls-cert") {
      c.tls_cert = value();
    } else if (arg == "--tls-key") {
      c.tls_key = value();
    } else if (arg == "--tls-ca") {
      c.tls_ca = value();
    } else if (arg == "--tls-server-name") {
      c.tls_server_name = value();
    } else if (arg == "--no-auto-grow") {
      c.auto_grow = false;
    } else if (arg == "--multivector-dim") {
      c.multivector_dim = std::stoul(value());
    } else if (arg == "--multivector-sq8") {
      c.multivector_sq8 = true;
    } else if (arg == "--min-in-sync-replicas") {
      c.min_in_sync_replicas = std::stoul(value());
    } else {
      throw std::invalid_argument("unknown argument " + arg);
    }
  }
  if (c.advertise.empty()) c.advertise = c.listen;
  return c;
}

std::atomic<bool> g_stop{false};

void handle_signal(int) { g_stop.store(true, std::memory_order_release); }

}  // namespace

int main(int argc, char** argv) try {
  const Config config = parse(argc, argv);
  fs::create_directories(config.data);
  NodeService service(config);
  grpc::ServerBuilder builder;
  std::shared_ptr<grpc::ServerCredentials> creds = grpc::InsecureServerCredentials();
  if (!config.tls_cert.empty() || !config.tls_key.empty()) {
    if (config.tls_cert.empty() || config.tls_key.empty()) {
      throw std::invalid_argument("--tls-cert and --tls-key must both be provided");
    }
    grpc::SslServerCredentialsOptions ssl_opts;
    ssl_opts.pem_key_cert_pairs.push_back({read_file_all(config.tls_key), read_file_all(config.tls_cert)});
    creds = grpc::SslServerCredentials(ssl_opts);
  }
  builder.AddListeningPort(config.listen, creds);
  builder.SetMaxReceiveMessageSize(256 << 20);  // snapshots and batch upserts
  builder.SetMaxSendMessageSize(256 << 20);
  builder.RegisterService(&service);
  auto server = builder.BuildAndStart();
  if (!server) throw std::runtime_error("cannot listen on " + config.listen);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  std::thread shutdown_watcher([&] {
    while (!g_stop.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(5));
  });
  std::cerr << config.name << " listening on " << config.listen << " (simd " << epzero::to_string(epzero::active_simd_level())
            << ")\n";
  server->Wait();
  g_stop.store(true, std::memory_order_release);
  if (shutdown_watcher.joinable()) shutdown_watcher.join();
  return 0;
} catch (const std::exception& e) {
  std::cerr << "epzero-node: " << e.what() << '\n';
  return 1;
}
