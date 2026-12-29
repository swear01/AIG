// A cancelled operation must unwind before it publishes a partial graph.
// Reusing the same workspace after cancellation must be safe.
#include <cstdint>
#include <iostream>
#include <random>
#include "cpu/balance.hpp"
#include "cpu/blend.hpp"
#include "cpu/mapper.hpp"
#include "cpu/rewriter.hpp"
#include "cpu/sweep.hpp"
#include "search/search.hpp"

int main() {
  using namespace aig;
  Aig net = Aig::with_inputs(12);
  for (unsigned i = 0; i < 1024; ++i)
    net.add_po(net.add_and(net.pi_lit(i % 11), net.pi_lit(11)));
  std::mt19937_64 rng(7);
  std::uint64_t work = 0;
  const auto check = [&](auto run) {
    int polls = 0;
    try {
      run(cpu::Stop{[&] { return ++polls == 2; }});
      return false;
    } catch (const cpu::Interrupted&) {
      return polls == 2 && search::equivalent(net, run(cpu::Stop{}));
    }
  };
  cpu::Mapper mapper;
  cpu::Rewriter rewriter;
  if (!check([&](auto stop) { return cpu::balance(net, rng, work, stop); }) ||
      !check([&](auto stop) { return cpu::blend({net, net}, 0, rng, work, stop); }) ||
      !check([&](auto stop) { return cpu::sweep(net, work, stop); }) ||
      !check([&](auto stop) { return mapper.run(net, 0, {.stop = stop}, rng, work); }) ||
      !check([&](auto stop) { return rewriter.run(net, 0, {.stop = stop}, rng, work); })) {
    std::cerr << "pass did not stop or reuse failed\n";
    return 1;
  }
}
