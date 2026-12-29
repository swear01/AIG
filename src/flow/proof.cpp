#include "proof.hpp"

#include <unistd.h>

#include <format>
#include <iostream>
#include <random>

#include "aig/aiger.hpp"
#include "run/abc.hpp"

namespace aig::run {
namespace {
using Word = uint64_t;
Word value(const std::vector<Word>& table, Lit lit) {
  return table[lit_id(lit)] ^ (Word{0} - (lit & 1));
}
void simulate(const Aig& g, std::vector<Word>& table) {
  for (auto i = g.first_and(); i < g.num_nodes(); ++i)
    table[i] = value(table, g.fanin0[i]) & value(table, g.fanin1[i]);
}

// Use fixed names in a private directory. No input/output name, symbol,
// comment or command supplied by a flow is ever interpreted by ABC.
cec::Verdict check(Options& proof, const fs::path& dir) {
  if (proof.seconds <= 0) return cec::Verdict::timeout;
  if (proof.prover.empty() || access(proof.prover.c_str(), X_OK)) return cec::Verdict::abc_missing;
  std::string output;
  try {
    supervise(
        proof, {},
        [&] {
          if (chdir(dir.c_str()) || dup2(channel, STDOUT_FILENO) < 0) return 1;
          // ABC -s skips startup files. A second -s on cec would disable
          // FRAIG. The supervisor, not ABC's approximate limits, owns time.
          execl(proof.prover.c_str(), "abc", "-s", "-q",
                "cec -n -C 0 -T 0 original.aig candidate.aig", nullptr);
          return 1;
        },
        [&](auto bytes) {
          if (output.size() + bytes.size() > MiB) throw std::runtime_error("ABC output too long");
          output.append(bytes.data(), bytes.size());
        });
  } catch (const TimeLimit&) {
    return cec::Verdict::timeout;
  } catch (const std::exception& e) {
    std::cerr << "SAT check incomplete: " << e.what() << '\n';
    return cec::Verdict::abc_failed;
  }
  return cec::classify_output(output);
}
}  // namespace

bool screen(const Aig& ref, const Aig& other, uint64_t seed) {
  if (ref.num_pis != other.num_pis || ref.num_pos() != other.num_pos()) return false;
  if (ref.num_pis <= search::kMaxInputs) return search::equivalent(ref, other);
  std::vector<Word> a(ref.num_nodes()), b(other.num_nodes());
  std::mt19937_64 rng(seed);
  // Simulate 4096 patterns with only one word of scratch per node.
  for (int round = 0; round < 64; ++round) {
    for (NodeId i = 1; i <= ref.num_pis; ++i) a[i] = b[i] = rng();
    simulate(ref, a);
    simulate(other, b);
    for (unsigned i = 0; i < ref.num_pos(); ++i)
      if (value(a, ref.pos[i]) != value(b, other.pos[i])) return false;
  }
  return true;
}

void ProofQueue::add(const Aig& g, uint64_t cap) {
  auto bytes = sizeof(Aig) + sizeof(Lit) * (2ULL * g.num_nodes() + g.num_pos());
  if (used_ + bytes > cap) throw std::runtime_error("SAT queue memory limit");
  graphs_.push_back(g);
  used_ += bytes;
}

void ProofQueue::prove(const Options& o, const Aig& ref, search::Front& front, Summary& summary,
                       const fs::path& dir) const {
  if (!committed_) return;
  Options proof;
  proof.restrict_io = o.restrict_io;
  proof.memory = o.memory;
  proof.library = dir;
  if (auto abc = cec::configured_abc(); !abc.empty()) proof.prover = fs::absolute(abc);
  auto save = [](auto path, const Aig& g) {
    if (auto r = write_aiger_file(g, path); !r) throw std::runtime_error(r.error().message);
  };
  const auto start = Clock::now();
  const auto end = start + std::chrono::seconds(30);
  save(dir / "original.aig", ref);
  uint64_t verified = 0, undecided = 0;
  for (size_t i = 0; i < committed_; ++i) {
    const auto& g = graphs_[i];
    auto d = depth(g);
    if (Clock::now() < end) save(dir / "candidate.aig", g);
    proof.seconds = std::chrono::duration<double>(end - Clock::now()).count();
    auto verdict = check(proof, dir);
    if (verdict == cec::Verdict::equivalent) {
      ++verified;
      search::add_verified(front, d, g);
    } else if (verdict == cec::Verdict::not_equivalent) {
      summary.error = "SAT: circuit differs from original input";
    } else {
      if (!undecided++) fs::create_directory(o.out / "unproven");
      auto file = o.out / "unproven" / std::format("d{}-{}.aig", d, i);
      const char* reason = "undecided";
      if (verdict == cec::Verdict::abc_missing) reason = "abc_missing";
      if (verdict == cec::Verdict::abc_failed) reason = "abc_failed";
      if (verdict == cec::Verdict::timeout) reason = "timeout";
      if (auto r = summary.save(file, g, false, reason); !r)
        throw std::runtime_error(r.error().message);
    }
  }
  summary.settings["proof_verified"] = verified;
  summary.settings["proof_seconds"] = std::chrono::duration<double>(Clock::now() - start).count();
  if (undecided)
    std::cerr << undecided
              << " unproven circuit(s) in unproven/; check ABC availability and proof limits\n";
}
}  // namespace aig::run
