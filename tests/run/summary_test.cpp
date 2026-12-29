#include <filesystem>
#include <iostream>
#include <limits>

#include "run/summary.hpp"

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  using namespace aig;
  const std::filesystem::path dir = argv[1];
  run::Summary summary;
  summary.seed = 123;
  summary.inputs = {"bad\xff", "測試\n\"\\.aig"};
  summary.requested = run::Device::cpu;
  summary.decision = run::Decision{run::Device::cpu, "CPU requested"};
  summary.settings = {{"x", 0.125}, {"switch", true}, {"steps", std::uint64_t{99}}};
  summary.steps.push_back({"balance", "cpu::balance", 1, {}});
  Aig net = Aig::with_inputs(2);
  net.add_po(net.add_and(2, 4));
  if (!summary.save(dir / "1.aig", net, true)) return 2;
  if (summary.save(dir / "missing" / "1.aig", net, true)) return 3;
  summary.error = std::string("failure\0at step 2", 17);
  if (auto r = summary.write(dir / "summary.json"); !r) {
    std::cerr << r.error().message << '\n';
    return 4;
  }
  summary.settings["x"] = std::numeric_limits<double>::infinity();
  if (summary.write(dir / "summary.json")) return 5;
}
