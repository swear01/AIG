#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <charconv>
#include <cstring>
#include <format>
#include <iostream>
#include <numeric>
#include <type_traits>
#include <optional>

#include "aig/aiger.hpp"
#include "entry.hpp"
#include "internal.hpp"
#include "proof.hpp"
#include "parallel.hpp"
#include "gpu.hpp"
#include "run/commands.hpp"
#include "run/resources.hpp"
#include "run/summary.hpp"
#include "search/memory.hpp"
#include "search/search.hpp"

namespace aig::run {
namespace {
template <class T>
T number(std::string_view name, std::string_view s, T max, bool zero = false) {
  T n{};
  auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
  if (e != std::errc{} || p != s.data() + s.size() || !((n > 0 || (zero && n == 0)) && n <= max))
    throw std::invalid_argument(std::format("invalid numeric argument for {}: {}; allowed {}{}, {}]",
                                            name, s, std::is_integral_v<T> ? "integer " : "",
                                            zero ? "[0" : std::is_integral_v<T> ? "[1" : "(0", max));
  return n;
}

// Edit distance with one row bounded by the registered name, not user input.
size_t distance_to(std::string_view input, std::string_view name) {
  std::vector<size_t> row(name.size() + 1);
  std::iota(row.begin(), row.end(), size_t{0});
  for (char c : input) {
    auto diagonal = row[0]++;
    for (size_t j = 1; j <= name.size(); ++j) {
      auto above = row[j];
      row[j] = std::min({above + 1, row[j - 1] + 1, diagonal + (c != name[j - 1])});
      diagonal = above;
    }
  }
  return row.back();
}

std::string setting_error(std::string_view name, std::string_view value) {
  std::string option(name);
  if (option.starts_with("--")) option.erase(0, 2);
  std::replace(option.begin(), option.end(), '_', '-');
  for (auto key : {"epoch-ms", "max-depth", "threads", "seed", "epochs", "cpu-seconds",
                   "seconds", "wall", "memory-mib", "cpu", "gpu", "out", "no-sandbox"})
    if (option == key)
      return std::format("unknown setting {}; use --{} instead of --set", name, option);

  struct Entry { std::string_view key, help; };
  static constexpr Entry entries[] = {
#define X(field, unused, help) {#field, help},
    AIG_SEARCH_SETTINGS(X)
#undef X
  };
  for (auto [key, help] : entries)
    if (key == name) {
      // Use the same range as search --settings, including dependent bounds.
      const auto split = help.rfind("; ");
      const auto range = split == help.npos ? help : help.substr(split + 2);
      return std::format("invalid numeric argument for {}: {}; allowed {}", name, value, range);
    }
  auto closest = entries[0].key;
  auto best = distance_to(name, closest);
  for (auto entry : entries) {
    auto d = distance_to(name, entry.key);
    if (d < best) {
      best = d;
      closest = entry.key;
    }
  }
  return std::format("unknown setting {}; did you mean {}?", name, closest);
}

Options parse(int argc, char** argv, Summary& summary) {
  Options o;
  bool search_option = false;
  for (int i = 0; i < argc; ++i) {
    std::string_view arg = argv[i];
    auto next = [&]() -> std::string_view {
      if (++i >= argc) throw std::invalid_argument("missing value for " + std::string(arg));
      return argv[i];
    };
    if (arg == "--seconds" || arg == "--wall")
      o.seconds = number(arg, next(), 86400.);
    else if (arg == "--cpu-seconds")
      o.cpu = number(arg, next(), 86400.);
    else if (arg == "--memory-mib")
      o.memory = number(arg, next(), uint64_t(1 << 24)) * MiB;
    else if (arg == "--epochs")
      o.epochs = number(arg, next(), UINT32_MAX);
    else if (arg == "--seed")
      o.seed = number(arg, next(), UINT64_MAX, true);
    else if (arg == "--out")
      o.out = next();
    else if (arg == "--cpu" || arg == "--gpu") {
      if (summary.requested != Device::automatic)
        throw std::invalid_argument("choose only one of --cpu and --gpu");
      summary.requested = arg == "--cpu" ? Device::cpu : Device::gpu;
    } else if (arg == "--no-sandbox")
      o.restrict_io = false;
    else if (arg == "--threads" || arg == "--max-depth" || arg == "--epoch-ms" || arg == "--set") {
      search_option = true;
      if (arg == "--threads") o.search.threads = number(arg, next(), 1024);
      if (arg == "--max-depth") o.search.max_depth = number(arg, next(), 1000000);
      if (arg == "--epoch-ms") o.search.epoch_ms = number(arg, next(), 1e8);
      if (arg == "--set") {
        auto item = next();
        auto split = item.find('=');
        if (split == item.npos) throw std::invalid_argument("--set expects NAME=VALUE");
        auto name = item.substr(0, split), value = item.substr(split + 1);
        try {
          o.search.settings.set(name, number(name, value, 1e9, true));
        } catch (const std::invalid_argument&) {
          throw std::invalid_argument(setting_error(name, value));
        }
      }
    } else if (arg.starts_with("-"))
      throw std::invalid_argument("unknown option: " + std::string(arg));
    else if (o.commands.empty() && o.source.empty()) {
      if (arg.empty()) throw std::invalid_argument("empty command");
      if (arg.ends_with(".cpp"))
        o.source = arg;
      else
        o.commands = arg;
    } else
      summary.inputs.emplace_back(arg);
  }
  if (search_option && !o.searching())
    throw std::invalid_argument("search options require aig run search");
  o.search.seed = o.seed;
  o.search.epochs = o.epochs;
  o.search.wall_seconds = o.seconds;
  o.search.cpu_seconds = o.cpu;
  if (summary.inputs.empty() || (o.source.empty() && o.commands.empty()))
    throw std::invalid_argument("expected flow and input file; see aig run --help");
  summary.seed = o.seed;
  summary.settings = {{"seconds", o.seconds},
                      {"cpu_seconds", o.cpu},
                      {"memory_mib", o.memory / MiB},
                      {"sandbox", o.restrict_io},
                      {"epochs", uint64_t(o.epochs)}};
  return o;
}

struct Temp {
  fs::path path;
  Temp() {
    std::string pattern = (fs::temp_directory_path() / "aig-flow-XXXXXX").string();
    if (!mkdtemp(pattern.data()))
      throw std::system_error(errno, std::generic_category(), "mkdtemp");
    path = fs::absolute(pattern);
  }
  ~Temp() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void require(Result<void> result) {
  if (!result) throw std::runtime_error(result.error().message);
}

// A partial header never drives allocation. No child-provided counts,
// depths, timestamps or verification flags are used for scoring.
class Receiver {
  Summary& summary;
  unsigned cores;
  const Aig& reference;
  uint64_t cap;
  unsigned target;
  bool searching;
  uint64_t seed;
  bool wide() const { return reference.num_pis > search::kMaxInputs; }
  Header h{};
  std::vector<Lit> payload;
  size_t offset = 0;
  search::Front pending;
  uint64_t staged = 0;
  void receive() {
    if (target && epochs == target) throw std::runtime_error("too many epochs");
    if (h.kind == commit) {
      if ((!target && !searching) || h.ands || h.inputs || h.outputs)
        throw std::runtime_error("invalid epoch");
      if (wide())
        proofs.commit();
      else if (staged)
        front.swap(pending);
      received += staged;
      staged = 0;
      ++epochs;
      return;
    }
    Aig g = Aig::with_inputs(h.inputs);
    auto it = payload.begin();
    g.fanin0.insert(g.fanin0.end(), it, it + h.ands);
    it += h.ands;
    g.fanin1.insert(g.fanin1.end(), it, it + h.ands);
    g.pos.assign(it + h.ands, payload.end());
    if (!check_topological(g)) throw std::runtime_error("invalid circuit");
    if (!screen(reference, g, seed))
      throw std::runtime_error("received circuit differs from original input");
    if (wide()) {
      if (g != reference) proofs.add(g, cap);
      if (target)
        ++staged;
      else {
        proofs.commit();
        ++received;
      }
      return;
    }
    // Only fixed epochs stage candidates until a commit marker.
    if (target && !staged) pending = front;
    auto& dest = target ? pending : front;
    uint64_t used = payload.size() * sizeof(Lit);
    for (auto& [d, n] : dest) used += sizeof(Lit) * (2ULL * n.num_nodes() + n.num_pos());
    if (used > cap) throw std::runtime_error("front memory limit");
    search::add_verified(dest, depth(g), g);
    if (target)
      ++staged;
    else
      ++received;
  }

 public:
  search::Front front;
  ProofQueue proofs;
  uint64_t received = 0, epochs = 0;
  Receiver(const Aig& g, const Options& o, Summary& out)
      : summary(out), cores(o.cores), reference(g),
        cap(std::min(o.memory / 16, 32 * MiB)),
        target(o.epochs),
        searching(o.searching()),
        seed(o.seed) {}
  void feed(std::span<const char> bytes) {
    while (!bytes.empty()) {
      bool header = offset < sizeof h;
      size_t end = sizeof h + (header ? 0 : payload.size() * sizeof(Lit));
      auto n = std::min(bytes.size(), end - offset);
      auto to = header ? reinterpret_cast<char*>(&h) + offset
                       : reinterpret_cast<char*>(payload.data()) + (offset - sizeof h);
      memcpy(to, bytes.data(), n);
      offset += n;
      bytes = bytes.subspan(n);
      if (offset != end) continue;
      if (header && h.kind == parallel_step) {
        if (searching || h.inputs >= summary.steps.size() || h.ands < 2 ||
            h.ands > cores || h.outputs)
          throw std::runtime_error("invalid step statistics");
        auto& count = summary.steps[h.inputs].threads;
        count = std::max(count, h.ands);
        offset = 0;
        continue;
      }
      if (header && h.kind != commit) {
        // Reserve scratch for the host verifier: 16 64-bit words per node per graph.
        uint64_t words = 2ULL * h.ands + h.outputs;
        if (h.kind != candidate || h.inputs != reference.num_pis ||
            h.outputs != reference.num_pos() || words * sizeof(Lit) > cap ||
            (wide() ? h.ands + uint64_t(h.inputs) >= 1000000 : h.ands > cap / 256))
          throw std::runtime_error("invalid circuit size");
        payload.resize(words);
        if (words) continue;
      }
      receive();
      offset = 0;
    }
  }
  void finish() const {
    if (offset) throw std::runtime_error("truncated result");
    if ((target && epochs != target) || staged) throw std::runtime_error("incomplete epoch");
    if (!searching && !received) throw std::runtime_error("flow did not keep any circuits");
  }
};

// Reject unknown commands, bad flag names and duplicate flags before
// creating any output. Value ranges are checked by the chosen implementation.
Capabilities plan(const Options& o, Summary& summary) {
  if (o.searching()) return {true, false};
  // Dynamic C++ may issue arbitrary commands. Only opt into GPU explicitly.
  if (!o.source.empty()) return {true, summary.requested == Device::gpu};
  using commands::Target;
  Target requested = summary.requested == Device::cpu ? Target::cpu
                     : summary.requested == Device::gpu ? Target::gpu : Target::any;
  auto target = commands::parse(o.commands, [&](auto name, auto key, auto value) {
    if (key.empty()) {
      summary.steps.push_back({std::string(name), {}, 1, {}});
    } else {
      auto& flags = summary.steps.back().settings;
      auto arg = value.empty() ? Setting(true) : Setting(std::string(value));
      if (!flags.emplace(std::string(key), std::move(arg)).second)
        throw std::invalid_argument("duplicate flag: " + std::string(key));
    }
  }, requested);
  return {target != Target::gpu, target != Target::cpu};
}

void run_flow(Options o, Summary& summary, Capabilities supported) {
  std::vector<Aig> starts;
  for (auto& path : summary.inputs) {
    const auto status = fs::status(path);
    if (!fs::exists(status)) {
      auto hint = path.find_first_of("*?{") == path.npos
                      ? "" : "; the shell did not expand this pattern";
      throw std::runtime_error("cannot read input: no such file: " + path + hint);
    }
    if (!fs::is_regular_file(status))
      throw std::runtime_error("cannot read input: not a regular file: " + path);
    if (fs::file_size(path) > std::min(o.memory / 16, 32 * MiB))
      throw std::runtime_error("input too large: " + path);
    auto g = parse_aiger_file(path, {.max_nodes = 1000000});
    if (!g) throw std::runtime_error("read " + path + ": " + g.error().message);
    if (g->num_pis > search::kMaxInputs && o.searching())
      throw std::runtime_error("search requires at most 20 inputs");
    starts.push_back(std::move(*g));
  }
  auto& raw = starts.front();
  auto choice = choose(summary.requested, supported, {raw.num_ands(), raw.num_pis, {}}, {}, probe_gpu);
  if (!choice) throw std::runtime_error(choice.error() + ": " + o.commands);
  o.gpu = choice->device == Device::gpu;
  if (!o.source.empty() && summary.requested == Device::automatic)
    choice->reason = "dynamic C++ command set unknown at startup";
  summary.decision = *choice;
  const auto mismatch = [&](size_t i, std::string_view detail) {
    return std::runtime_error(std::format("{} differs from {}: {}", summary.inputs[i],
                                          summary.inputs.front(), detail));
  };
  bool wide = raw.num_pis > search::kMaxInputs;
  search::MemoryEstimate estimate{};
  if (!wide && !o.gpu) {
    try {
      estimate = search::estimate_memory(starts, o.search.settings);
    } catch (const std::invalid_argument&) {
      // The estimator can reject an interface mismatch before verification.
      for (size_t i = 1; i < starts.size(); ++i)
        if (starts[i].num_pis != raw.num_pis || starts[i].num_pos() != raw.num_pos())
          throw mismatch(i, explain_difference(raw, starts[i], o.seed));
      throw;
    }
  } else if (wide) {
    // Wide graphs only use whole passes. Reserve linear scratch for cuts
    // and mapping, not the incremental engine's exponential truth tables.
    for (auto& g : starts)
      estimate.per_worker = std::max<uint64_t>(
          estimate.per_worker, 64 * MiB + (o.gpu ? 64ULL : 1024ULL) * g.num_nodes() + 16ULL * g.num_pos());
  }
  auto threads = unsigned(o.search.threads);
  auto available = resources();
  o.set_memory_budget(available.cgroup_limit, available.memory_budget());
  summary.settings["cgroup_memory"] = o.cgroup_memory;
  summary.settings["effective_bytes"] = o.memory;
  o.search.available_bytes = available.available;
  if (!available.workers(threads, estimate.shared, estimate.per_worker) ||
      estimate.shared > o.memory || estimate.per_worker > (o.memory - estimate.shared) / threads)
    throw std::runtime_error(std::format(
        "insufficient memory: {} threads need {} MiB shared and {} MiB each, limit {} MiB", threads,
        (estimate.shared + MiB - 1) / MiB, (estimate.per_worker + MiB - 1) / MiB, o.memory / MiB));
  if (!o.gpu && !o.searching()) o.cores = std::min(available.cores, parallel::cores);
  Receiver receiver(raw, o, summary);
  if (wide) {
    // The raw reference itself is identical by construction. No other
    // start is eligible for the front on the strength of simulation.
    search::add_verified(receiver.front, depth(raw), raw);
    for (size_t i = 0; i < starts.size(); ++i) {
      const auto& g = starts[i];
      if (g != raw) {
        if (!screen(raw, g, o.seed)) throw mismatch(i, explain_difference(raw, g, o.seed));
        receiver.proofs.add(g, std::min(o.memory / 16, 32 * MiB));
      }
    }
    receiver.proofs.commit();
  } else {
    for (size_t i = 0; i < starts.size(); ++i) {
      try {
        search::keep(receiver.front, raw, starts[i]);
      } catch (const std::invalid_argument&) {
        auto detail = explain_difference(raw, starts[i], o.seed);
        if (detail.empty()) throw;
        throw mismatch(i, detail);
      }
    }
  }
  Settings settings;
  if (o.searching()) {
#define X(name, unused, help) settings[#name] = o.search.settings.name;
    AIG_SEARCH_SETTINGS(X)
#undef X
    settings["max_depth"] = int64_t(o.search.max_depth);
    settings["epoch_ms"] = o.search.epoch_ms;
  }
  if (o.searching() || !o.source.empty()) {
    summary.steps.push_back({o.searching() ? "search" : o.source,
                             o.searching() ? "cpu::search" : o.gpu ? "gpu::flow" : "cpu::flow",
                             threads, std::move(settings)});
  } else {
    for (auto& step : summary.steps)
      step.implementation = (o.gpu ? "gpu::" : "cpu::") + step.command;
  }
  try {
    std::optional<Temp> tmp;
    if (!o.source.empty()) {
      if (!fs::is_regular_file(o.source) || fs::file_size(o.source) > 16 * MiB)
        throw std::runtime_error("cannot read flow or source too large");
      tmp.emplace();
      compile(o, tmp->path);
      o.library = tmp->path / "flow.so";
    }
    auto usage = supervise(
        o, {}, [&] { return execute(o, starts); }, [&](auto bytes) { receiver.feed(bytes); });
    summary.settings["worker_cpu_seconds"] = usage.cpu;
    if (o.gpu) summary.settings["gpu_service_cpu_seconds"] = usage.service_cpu;
    if (!usage.expired) receiver.finish();
  } catch (const std::exception& e) {
    summary.error = e.what();
  }
  summary.settings["epochs_done"] = receiver.epochs;
  summary.settings["received"] = receiver.received;
  if (o.searching()) {
    summary.settings["improved"] = receiver.received != 0;
    if (!receiver.received)
      std::cerr << "aig run search: no verified improvement over the starting circuits\n";
  }
  if (wide) {
    Temp scratch;
    receiver.proofs.prove(o, raw, receiver.front, summary, scratch.path);
  }
  for (auto& [d, g] : receiver.front)
    require(summary.save(o.out / std::format("d{}.aig", d), g, true));
}
}  // namespace

int command(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[0]) == "search" &&
      std::string_view(argv[1]) == "--settings") {
    search::Settings settings;
#define X(name, unused, help) std::cout << #name << '=' << settings.name << "  " << help << '\n';
    AIG_SEARCH_SETTINGS(X)
#undef X
    return 0;
  }
  if (argc == 0 || std::string_view(argv[0]) == "--help") {
    if (argc > 2) throw std::invalid_argument("expected one help topic");
    if (argc == 2) {
      std::string_view topic(argv[1]);
      if (topic == "manual" || topic == "search" || topic == "cpp") {
        std::cout <<
#include "manual.inc"
            ;
        return 0;
      }
      auto* cmd = commands::find(topic);
      if (!cmd || cmd->cpu == commands::Cpu::none)
        throw std::invalid_argument("unknown CPU help topic: " + std::string(topic));
      std::cout << cmd->name << ": " << cmd->description << '\n' << cmd->cpu_help << '\n';
      return 0;
    }
    std::cout << "aig run (flow.cpp | 'resyn2rs' | search) INPUT... [--out front] [--cpu|--gpu]\n"
                 "[--seconds 60] [--cpu-seconds N] [--memory-mib 4096] [--seed 1] [--epochs N] "
                 "[--no-sandbox]\nsearch: [--threads N] [--epoch-ms N] [--max-depth N] [--set "
                 "NAME=VALUE] [--settings]\n"
                 "Example: aig run \"rewrite -z; resub -K 8\" in.aig --out front\n"
                 "Verified circuits and summary.json go in the output directory.\n"
                 "aig run --help manual: inputs, limits, C++ API, search and results\n"
                 "aig run --help NAME: CPU pass options, ranges and defaults\n"
                 "aig run search --settings: search parameters and ranges\n"
                 "CPU passes (use semicolons between steps):\n";
    for (const auto& cmd : commands::table)
      if (cmd.cpu != commands::Cpu::none)
        std::cout << "  " << cmd.name << ": " << cmd.description << '\n';
    return argc ? 0 : 1;
  }
  Summary summary;
  auto o = parse(argc, argv, summary);
  auto supported = plan(o, summary);
  fs::create_directories(o.out);
  // Hold the directory lock until the summary rename. Two simultaneous
  // invocations must not both pass the empty-directory check.
  struct Lock {
    int fd;
    ~Lock() {
      if (fd >= 0) close(fd);
    }
  } lock{open(o.out.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY)};
  if (lock.fd < 0 || flock(lock.fd, LOCK_EX | LOCK_NB))
    throw std::runtime_error("cannot lock output directory");
  for (auto& e : fs::directory_iterator(o.out)) {
    auto ext = e.path().extension();
    if (ext == ".aig" || ext == ".aag" || ext == ".json" || e.path().filename() == "unproven")
      throw std::runtime_error("output already contains a circuit or summary");
  }
  try {
    run_flow(o, summary, supported);
  } catch (const std::exception& e) {
    summary.error = e.what();
  }
  require(summary.write(o.out / "summary.json"));
  if (!summary.error.empty())
    throw std::runtime_error(summary.error + "; saved results: " + (o.out / "summary.json").string());
  std::cout << (o.out / "summary.json").string() << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << "aig run: " << e.what() << '\n';
  return 1;
}
}  // namespace aig::run
