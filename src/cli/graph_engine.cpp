#include <algorithm>
#include <optional>

#include "aig/aiger.hpp"
#include "engine.hpp"

namespace aig::cli {

namespace {
std::unexpected<std::string> no_graph() { return std::unexpected(std::string("no AIG loaded")); }
}  // namespace

Result<> GraphEngine::read(const std::filesystem::path& input) {
  auto g = read_aiger_file(input);
  if (!g) return std::unexpected(g.error().message);
  read_depth_ = depth(*g);
  graph_ = std::move(*g);
  return {};
}

Result<> GraphEngine::rewrite(const RewriteOptions& options) {
  if (!graph_) return no_graph();
  if (!rewrite_fn_) return std::unexpected(std::string("rewrite is not available"));
  const std::uint32_t current = depth(*graph_);
  std::uint32_t bound = std::max(read_depth_, current);
  if (options.max_depth) {
    if (*options.max_depth < current) {
      return std::unexpected("--max-depth " + std::to_string(*options.max_depth) +
                             " is below the current depth " + std::to_string(current));
    }
    bound = *options.max_depth;
  }
  // Each round starts from the previous result; the old snapshot stays on
  // error. Rounds with 0 stop at the first round that removes no AND.
  std::optional<Aig> work;
  for (std::uint32_t round = 0; options.rounds == 0 || round < options.rounds; ++round) {
    const Aig& in = work ? *work : *graph_;
    auto next = rewrite_fn_(in, bound, options.zero_gain);
    if (!next) return std::unexpected(next.error());
    if (auto ok = check_topological(*next); !ok) return std::unexpected(ok.error().message);
    // A later round never replaces a better graph with a larger one.
    if (work && next->num_ands() > in.num_ands()) break;
    const bool progress = next->num_ands() < in.num_ands();
    work = std::move(*next);
    if (!progress) break;
  }
  graph_ = std::move(*work);
  return {};
}

Result<> GraphEngine::rewrite_pair(const RewritePairOptions&) {
  if (!graph_) return no_graph();
  return std::unexpected(std::string("rewrite_pair is not implemented"));
}

Result<> GraphEngine::run() {
  if (!graph_) return no_graph();
  return {};
}

Result<Stats> GraphEngine::stats() {
  if (!graph_) return no_graph();
  return Stats{.ands = graph_->num_ands(),
               .depth = depth(*graph_),
               .pis = graph_->num_pis,
               .pos = graph_->num_pos()};
}

Result<> GraphEngine::write(const std::filesystem::path& output) {
  if (!graph_) return no_graph();
  auto r = write_aiger_file(*graph_, output);
  if (!r) return std::unexpected(r.error().message);
  return {};
}

Result<> GraphEngine::finish() { return {}; }

}  // namespace aig::cli
