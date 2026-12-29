#include "run/commands.hpp"

using namespace aig::commands;
constexpr auto noop = [](View, View, View) {};
constexpr bool flows_parse() {
  for (const auto& cmd : table)
    if (cmd.gpu == Gpu::flow && parse(cmd.steps, noop, Target::gpu) != Target::gpu) return false;
  return true;
}
static_assert(flows_parse());
static_assert(parse("restructure -C 32", noop, Target::any) == Target::cpu);
static_assert(parse("refactor -N 3", noop, Target::any) == Target::gpu);
static_assert(find("rewrite")->cpu == Cpu::rewrite);
static_assert(find("restructure")->gpu == Gpu::restructure);
static_assert(parse("balance; rewrite -z; resub -K 8", noop, Target::any) == Target::any);
static_assert(parse("rewrite -C 8; restructure --trees", noop, Target::any) == Target::cpu);
static_assert(parse("fraig -W 8; rewire", noop, Target::any) == Target::gpu);

int main() {
  for (View line : {"", "nope", "read a.aig", "balance -l", "resub -N", "fraig -v",
                    "rewrite -d", "rewrite -z;", "rewrite --rounds 3", "rewrite -K 4"}) {
    try {
      parse(line, noop);
      return 1;
    } catch (const std::invalid_argument&) {}
  }
  for (View line : {"rewrite -d", "rewrite --depth", "cover", "restructure --area -K 6"}) {
    try {
      parse(line, noop, Target::any);
      return 3;
    } catch (const std::invalid_argument&) {}
  }
  try {
    parse("rewrite -C 8; rewire", noop, Target::any);
    return 2;
  } catch (const std::invalid_argument&) {}
  int calls = 0;
  parse("refactor -N 12; resub -K 6 -F 9 -l; restructure --flow 2 --exact 1 --noise 0.1",
        [&](View, View, View) { ++calls; });
  return calls != 10;
}
