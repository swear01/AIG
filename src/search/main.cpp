// aig-search: CPU search for a depth-area front of small circuits.
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "aig/aiger.hpp"
#include "search/search.hpp"

namespace {

constexpr std::string_view kUsage =
    R"(usage: aig-search --out DIR [options] START.aig...

Improves equivalent combinational circuits with at most 20 inputs and writes the smallest
circuit found per depth as DIR/<depth>.aig. Prints "<depth> <ANDs> <file>" per circuit.

  --cpu S         stop once the process has used S CPU seconds; later finds do not count
  --wall S        likewise for elapsed seconds
  --epochs N      stop after N exchanges between threads (reproduces a run exactly)
  --threads N     search threads (default 1)
  --seed N        random seed (default 1)
  --max-depth N   aim at no deeper circuits (default 64); while all are deeper, get there first
  --epoch-ms X    estimated work of a thread between exchanges (default 500)
  --set NAME=X    change a search setting; --settings lists them
At least one of --cpu, --wall and --epochs is required.
)";

template <class T>
T number(std::string_view text, std::string_view what) {
  T value{};
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() ||
      !(value >= T{0}) || !std::isfinite(static_cast<double>(value)))
    throw std::invalid_argument("invalid number for " + std::string(what) + ": " +
                                std::string(text));
  return value;
}

}  // namespace

int main(int argc, char** argv) try {
  using namespace aig;
  search::Options options;
  std::filesystem::path out;
  std::vector<std::string> paths;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    const auto value = [&]() -> std::string_view {
      if (++i >= argc) throw std::invalid_argument("missing value for " + std::string(arg));
      return argv[i];
    };
    if (arg == "-h" || arg == "--help") {
      std::cout << kUsage;
      return 0;
    }
    if (arg == "--settings") {
#define X(name, value) std::cout << #name << '=' << options.settings.name << '\n';
      AIG_SEARCH_SETTINGS(X)
#undef X
      return 0;
    }
    if (arg == "--out")
      out = value();
    else if (arg == "--cpu")
      options.cpu_seconds = number<double>(value(), arg);
    else if (arg == "--wall")
      options.wall_seconds = number<double>(value(), arg);
    else if (arg == "--epochs")
      options.epochs = number<std::uint64_t>(value(), arg);
    else if (arg == "--threads")
      options.threads = number<int>(value(), arg);
    else if (arg == "--seed")
      options.seed = number<std::uint64_t>(value(), arg);
    else if (arg == "--max-depth")
      options.max_depth = number<int>(value(), arg);
    else if (arg == "--epoch-ms")
      options.epoch_ms = number<double>(value(), arg);
    else if (arg == "--set") {
      const std::string_view item = value();
      const std::size_t at = item.find('=');
      if (at == item.npos) throw std::invalid_argument("--set expects NAME=X");
      options.settings.set(item.substr(0, at), number<double>(item.substr(at + 1), item));
    } else if (arg.starts_with("-"))
      throw std::invalid_argument("unknown option " + std::string(arg));
    else
      paths.emplace_back(arg);
  }
  if (out.empty() || paths.empty()) throw std::invalid_argument("--out and a start are required");

  std::vector<Aig> starts;
  for (const std::string& path : paths) {
    auto net = parse_aiger_file(path);
    if (!net) throw std::runtime_error(path + ": " + net.error().message);
    if (net->num_pis > search::kMaxInputs)
      throw std::runtime_error(path + ": more than 20 inputs");
    starts.push_back(std::move(*net));
  }
  search::Report report;
  search::Front front;
  options.partial = &front;
  bool failed = false;
  try {
    front = search::search(starts, options, &report);
  } catch (const std::exception& e) {
    std::cerr << "aig-search: " << e.what() << '\n';
    failed = true;
  } catch (...) {
    std::cerr << "aig-search: unknown search failure\n";
    failed = true;
  }
  if (failed && front.empty()) return 1;
  std::size_t saved = 0;
  try {
    std::filesystem::create_directories(out);
    for (const auto& [depth, net] : front) {
      if (!search::equivalent(net, starts[0])) throw std::logic_error("wrong result");
      const std::string name = std::to_string(depth) + ".aig";
      if (auto done = write_aiger_file(net, out / name); !done)
        throw std::runtime_error(done.error().message);
      ++saved;
      std::cout << depth << ' ' << net.num_ands() << ' ' << name << '\n';
    }
  } catch (...) {
    std::cerr << "aig-search: saved " << saved << " verified circuit(s) in " << out << '\n';
    throw;
  }
  if (failed) {
    std::cerr << "aig-search: saved " << saved << " verified circuit(s) in " << out << '\n';
    return 1;
  }
  std::fprintf(stderr, "epochs %llu cpu %.2f wall %.2f rejected_passes %llu\n",
               static_cast<unsigned long long>(report.epochs), report.cpu_seconds,
               report.wall_seconds, static_cast<unsigned long long>(report.rejected_passes));
  for (const search::Counts& c : report.threads)
    std::fprintf(stderr,
                 "tried %llu taken %llu checked %llu refuted %llu balance %llu expand %llu "
                 "resub %llu collapse %llu\n",
                 static_cast<unsigned long long>(c.tried), static_cast<unsigned long long>(c.taken),
                 static_cast<unsigned long long>(c.checked),
                 static_cast<unsigned long long>(c.refuted),
                 static_cast<unsigned long long>(c.deepened[0]),
                 static_cast<unsigned long long>(c.deepened[1]),
                 static_cast<unsigned long long>(c.deepened[2]),
                 static_cast<unsigned long long>(c.deepened[3]));
  return 0;
} catch (const std::exception& e) {
  std::cerr << "aig-search: " << e.what() << '\n';
  return 1;
} catch (...) {
  std::cerr << "aig-search: unknown failure\n";
  return 1;
}
