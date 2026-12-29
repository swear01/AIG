#include "search/memory.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

#include "run/resources.hpp"

namespace aig::search {
namespace {
constexpr std::uint64_t mib = 1ULL << 20;

std::uint64_t bytes(double estimate) {
  if (!(estimate >= 0 && estimate < static_cast<double>(UINT64_MAX)))
    throw std::invalid_argument("search memory estimate out of range");
  return static_cast<std::uint64_t>(estimate);
}
}  // namespace

MemoryEstimate estimate_memory(std::span<const Aig> starts, const Settings& settings) {
  if (starts.empty()) throw std::invalid_argument("no starting circuit");
  const auto& first = starts.front();
  if (first.num_pis > kMaxInputs) throw std::invalid_argument("too many inputs");
  const double words = static_cast<double>(table_words(first.num_pis));
  // The output tables are shared. Allow for normalized starts, their front
  // and each worker's local front even if no starting depth is dominated.
  double shared = first.num_pos() * words * sizeof(Word);
  double local = 0, largest = 0;
  for (const auto& g : starts) {
    if (g.num_pis != first.num_pis || g.num_pos() != first.num_pos())
      throw std::invalid_argument("circuits differ in inputs or outputs");
    const double graph = 2. * sizeof(Lit) * g.num_nodes() + sizeof(Lit) * g.num_pos();
    shared += 2 * graph;
    local += graph;
    largest = std::max(largest, g.num_nodes() + static_cast<double>(g.num_pos()));
  }
  // One full row per live slot (Tables::get), rounded to its 2 MiB
  // allocation chunks. The other fronts hold graphs, not copies of these
  // rows. Charge growth once, then allow for the bounded sample, indices
  // and per-worker fixed scratch. This estimates RSS, not virtual mappings.
  constexpr double chunk = 2 * mib;
  const double row = (words + 24) * sizeof(Word);
  const double nodes = largest * std::max(1., settings.growth);
  const double slots = std::max(1., std::floor(chunk / row));
  const double tables = std::ceil(nodes / slots) * std::ceil(row / chunk) * chunk;
  const double sample = (std::min<double>(words, kMostSample) + 8) * sizeof(Word);
  // On small inputs, long searches can retain more allocator arenas
  // and replacement scratch than the graph itself. Keep a working-set
  // floor, rather than charging another full pool on larger inputs.
  const double worker = 56 * mib + local + tables + nodes * (sample + 1024);
  return {bytes(shared), bytes(std::max(100. * mib, worker))};
}

void check_memory(std::span<const Aig> starts, const Settings& settings, int threads, std::uint64_t available) {
  const auto estimate = estimate_memory(starts, settings);
  const auto limits = available ? run::Resources{1, available} : run::resources();
  const auto fit = limits.memory_workers(estimate.shared, estimate.per_worker);
  if (static_cast<std::uint64_t>(threads) > fit)
    throw std::runtime_error(std::format(
        "insufficient memory for {} threads: {} MiB shared, {} MiB per thread, "
        "{} MiB available (10% reserved); at most {} threads fit",
        threads, estimate.shared / mib, estimate.per_worker / mib, limits.available / mib, fit));
}

}  // namespace aig::search
