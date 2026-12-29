#pragma once

#include <memory>
#include <optional>

#include "cpu/stop.hpp"
#include "search/search.hpp"

namespace aig::search {

// Per-worker state for small-circuit commands. A snapshot and the incremental
// graph may both be current; each is materialized only when requested.
class Workspace {
 public:
  Workspace(Aig reference, std::uint64_t seed, Settings settings = {});

  // Replace the active graph with an equivalent whole-pass result or start.
  // Saving, keeping and loading an unchanged snapshot do not reload the engine.
  void load(Aig next);
  const Aig& save();  // borrowed until the next edit or load
  bool keep(Front& front);
  bool loaded() const { return loaded_; }
  std::uint64_t work() const { return kept_.work + (engine_ ? engine_->clock() : 0); }
  std::uint64_t rejected_passes() const { return kept_.rejected; }

  // Success means at least one replacement. dry counts consecutive steps without a new area minimum (0 disables).
  bool shrink(int depth, unsigned steps, int slack = 0, unsigned dry = 0,
              const cpu::Stop& stop = {});
  // Perturb the active graph without a depth or area bound.
  void shake(int moves);
  // Success means the goal was reached. A stuck step can shake before retrying.
  // Unsuccessful runs still leave their current graph available for further edits.
  bool deepen(int goal, unsigned steps, double exchange, unsigned retries = 0,
              int shake_moves = 0, const cpu::Stop& stop = {});
  Selection pick(const Front& front, const Starts& starts, std::map<int, double>& spent,
                 int max_depth);

 private:
  Engine& prepare();
  KeepStats kept_;
  Aig reference_;
  std::uint64_t seed_;
  Settings settings_;
  std::unique_ptr<Engine> engine_;
  bool loaded_ = false;
  std::optional<Aig> snapshot_;
};

}  // namespace aig::search
