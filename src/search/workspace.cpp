#include "search/workspace.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace aig::search {

Workspace::Workspace(Aig reference, std::uint64_t seed, Settings settings)
    : reference_(std::move(reference)), seed_(seed), settings_(settings), snapshot_(reference_) {
  if (reference_.num_pis > kMaxInputs) throw std::invalid_argument("too many inputs");
}

const Aig& Workspace::save() {
  if (!snapshot_) snapshot_ = engine_->save();
  return *snapshot_;
}

void Workspace::load(Aig next) {
  if (next == save()) return;
  if (!equivalent(reference_, next))
    throw std::invalid_argument("circuit differs from workspace reference");
  snapshot_ = std::move(next);
  loaded_ = false;
}

bool Workspace::keep(Front& front) { return search::keep(front, reference_, save(), &kept_); }

Engine& Workspace::prepare() {
  if (!loaded_) {
    if (engine_)
      engine_->load(*snapshot_);
    else
      engine_ = std::make_unique<Engine>(seed_, *snapshot_, settings_);
    loaded_ = true;
    // Loading can simplify the graph. A subsequent save must reflect that.
    snapshot_.reset();
  }
  return *engine_;
}

bool Workspace::shrink(int depth, unsigned steps, int slack, unsigned dry, const cpu::Stop& stop) {
  if (depth < 0 || slack < 0) throw std::invalid_argument("negative depth or slack");
  if (!steps) return false;
  stop.check();
  auto& engine = prepare();
  int best = engine.area();
  bool changed = false;
  unsigned misses = 0;
  for (unsigned i = 0; i < steps && (!dry || misses < dry); ++i) {
    if (i) stop.check();
    snapshot_.reset();
    changed |= engine.shrink(depth, slack);
    if (engine.area() < best) {
      best = engine.area();
      misses = 0;
    } else {
      ++misses;
    }
  }
  return changed;
}

void Workspace::shake(int moves) {
  if (moves < 0) throw std::invalid_argument("negative shake count");
  if (!moves) return;
  auto& engine = prepare();
  snapshot_.reset();
  engine.shake(moves);
}

bool Workspace::deepen(int goal, unsigned steps, double exchange, unsigned retries,
                       int shake_moves, const cpu::Stop& stop) {
  if (goal < 0 || !(exchange > 0) || !std::isfinite(exchange) || shake_moves < 0)
    throw std::invalid_argument("invalid depth move");
  stop.check();
  auto& engine = prepare();
  for (unsigned i = 0; i < steps && engine.depth() > goal; ++i) {
    stop.check();
    snapshot_.reset();
    if (engine.deepen(goal, exchange)) continue;
    if (!retries || i + 1 == steps) break;
    --retries;
    shake(shake_moves);
  }
  return engine.depth() <= goal;
}

Selection Workspace::pick(const Front& front, const Starts& starts, std::map<int, double>& spent,
                          int max_depth) {
  return search::pick(front, starts, spent, max_depth, settings_, prepare());
}

}  // namespace aig::search
