#include "run/policy.hpp"

#include <iostream>
#include <sstream>

int main() {
  using namespace aig::run;
  unsigned probes = 0;
  const auto missing = [&]() -> std::string { ++probes; return "no GPU"; };
  const auto ready = [&]() -> std::string { ++probes; return {}; };
  const Capabilities search{true, false};
  const Capabilities gpu_only{false, true};
  const Capabilities both{true, true};
  const Work graph{1000, 16, 32};
  if (choose(Device::automatic, search, graph, {}, missing)->device != Device::cpu ||
      choose(Device::gpu, search, graph, {}, missing) || probes) return 1;
  if (choose(Device::cpu, gpu_only, graph, {}, ready) ||
      choose(Device::cpu, both, graph, {}, missing)->device != Device::cpu || probes) return 2;
  if (choose(Device::automatic, both, graph, {}, ready)->device != Device::gpu || probes != 1)
    return 3;
  if (choose(Device::automatic, gpu_only, graph, {}, missing) ||
      choose(Device::gpu, both, graph, {}, missing)) return 4;
  const auto cpu = choose(Device::automatic, both, graph, {}, missing);
  if (!cpu || cpu->device != Device::cpu || cpu->reason != "no GPU") return 5;
  std::istringstream config("# calibrated intervals\nmap=900:1500,16:17,32:64\nmap=800:900,1:8,1:4\n");
  const auto rules = thresholds(config).at("map");
  if (choose(Device::automatic, both, graph, rules, ready)->device != Device::gpu ||
      choose(Device::automatic, both, {800, 8, 1}, rules, ready)->device != Device::gpu) return 6;
  const unsigned before = probes;
  for (Work w : {Work{899, 16, 32}, Work{1000, 18, 32}, Work{1000, 16, 31},
                 Work{1000, 16, std::nullopt}})
    if (choose(Device::automatic, both, w, rules, ready)->device != Device::cpu) return 7;
  if (probes != before || choose(Device::gpu, both, {0, 0, 0}, rules, ready)->device != Device::gpu)
    return 8;
  for (const char* line : {"a=1:2,1:2", "a=2:1,0:1,2:2", "a=0:1,1:2,0:3x", "=0:1,0:1,0:1"}) {
    std::istringstream bad(line);
    try {
      thresholds(bad);
      return 9;
    } catch (const std::invalid_argument&) {}
  }
}
