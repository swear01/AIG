#pragma once

#include <exception>
#include <functional>

namespace aig::cpu {

struct Interrupted final : std::exception {
  const char* what() const noexcept override { return "CPU pass interrupted"; }
};

// Optional per-invocation callback. No shared timer or global state. Throw
// only between units of work, leaving the input graph intact. As with a
// completed pass, the caller's RNG and estimated clock may have advanced.
struct Stop {
  std::function<bool()> requested{};
  void check() const {
    if (requested && requested()) throw Interrupted{};
  }
};

}  // namespace aig::cpu
