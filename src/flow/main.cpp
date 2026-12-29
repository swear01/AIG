#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <charconv>
#include <cstring>
#include <format>
#include <iostream>
#include <optional>

#include "aig/aiger.hpp"
#include "entry.hpp"
#include "internal.hpp"
#include "run/resources.hpp"
#include "run/summary.hpp"
#include "search/memory.hpp"
#include "search/search.hpp"

namespace aig::run {
namespace {
template <class T>
T number(std::string_view s, T max, bool zero = false) {
  T n{};
  auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
  if (e != std::errc{} || p != s.data() + s.size() || !((n > 0 || (zero && n == 0)) && n <= max))
    throw std::invalid_argument("invalid numeric argument: " + std::string(s));
  return n;
}

Options parse(int argc, char** argv, Summary& summary) {
  Options o;
  for (int i = 0; i < argc; ++i) {
    std::string_view arg = argv[i];
    auto next = [&]() -> std::string_view {
      if (++i >= argc) throw std::invalid_argument("missing value for " + std::string(arg));
      return argv[i];
    };
    if (arg == "--seconds" || arg == "--wall")
      o.seconds = number(next(), 86400.);
    else if (arg == "--cpu-seconds")
      o.cpu = number(next(), 86400.);
    else if (arg == "--memory-mib")
      o.memory = number(next(), uint64_t(1 << 24)) * MiB;
    else if (arg == "--epochs")
      o.epochs = number(next(), UINT32_MAX);
    else if (arg == "--seed")
      o.seed = number(next(), UINT64_MAX, true);
    else if (arg == "--out")
      o.out = next();
    else if (arg == "--cpu")
      summary.requested = Device::cpu;
    else if (arg == "--gpu")
      summary.requested = Device::gpu;
    else if (arg == "--no-sandbox")
      o.restrict_io = false;
    else if (arg == "-c" && o.commands.empty() && o.source.empty()) {
      o.commands = next();
      if (o.commands.empty()) throw std::invalid_argument("empty command");
    } else if (arg.starts_with("-"))
      throw std::invalid_argument("unknown option: " + std::string(arg));
    else if (o.commands.empty() && o.source.empty())
      o.source = arg;
    else
      summary.inputs.emplace_back(arg);
  }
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
  const Aig& reference;
  uint64_t cap;
  unsigned target;
  Header h{};
  std::vector<Lit> payload;
  size_t offset = 0;
  search::Front pending;
  uint64_t staged = 0;
  void receive() {
    if (target && epochs == target) throw std::runtime_error("too many epochs");
    if (h.kind == commit) {
      if (!target || h.ands || h.inputs || h.outputs) throw std::runtime_error("invalid epoch");
      if (staged) front.swap(pending);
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
    if (!search::equivalent(reference, g))
      throw std::runtime_error("received circuit differs from original input");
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
  uint64_t received = 0, epochs = 0;
  Receiver(const Aig& g, const Options& o)
      : reference(g), cap(std::min(o.memory / 16, 32 * MiB)), target(o.epochs) {}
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
      if (header && h.kind != commit) {
        // Reserve scratch for the host verifier: 16 64-bit words per node per graph.
        uint64_t words = 2ULL * h.ands + h.outputs;
        if (h.kind != candidate || h.inputs != reference.num_pis ||
            h.outputs != reference.num_pos() || words * sizeof(Lit) > cap || h.ands > cap / 256)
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
    if (epochs != target || staged) throw std::runtime_error("incomplete epoch");
    if (!received) throw std::runtime_error("flow did not keep any circuits");
  }
};

void run_flow(Options o, Summary& summary) {
  std::vector<Aig> starts;
  for (auto& path : summary.inputs) {
    if (!fs::is_regular_file(path) || fs::file_size(path) > std::min(o.memory / 16, 32 * MiB))
      throw std::runtime_error("cannot read input or input too large: " + path);
    auto g = parse_aiger_file(path, {.max_nodes = 1000000});
    if (!g) throw std::runtime_error("read " + path + ": " + g.error().message);
    if (g->num_pis > 20) throw std::runtime_error("aig run supports at most 20 inputs");
    starts.push_back(std::move(*g));
  }
  auto& raw = starts.front();
  auto choice = choose(summary.requested, {true, false}, {raw.num_ands(), raw.num_pis, {}}, {}, {});
  if (!choice) throw std::runtime_error(choice.error());
  summary.decision = *choice;
  auto estimate = search::estimate_memory(starts);
  auto available = resources();
  o.memory = std::min(o.memory, available.available / 2);
  summary.settings["effective_bytes"] = o.memory;
  if (!available.workers(1, estimate.shared, estimate.per_worker) ||
      estimate.shared + estimate.per_worker > o.memory)
    throw std::runtime_error(
        std::format("insufficient memory: estimated {} MiB for one worker, limit {} MiB; truth "
                    "tables grow exponentially with inputs",
                    (estimate.shared + estimate.per_worker + MiB - 1) / MiB, o.memory / MiB));
  Receiver receiver(raw, o);
  for (auto& g : starts) search::keep(receiver.front, raw, g);
  summary.steps.push_back({o.source.empty() ? o.commands : o.source, "cpu", 1, {}});
  try {
    std::optional<Temp> tmp;
    if (!o.source.empty()) {
      if (!fs::is_regular_file(o.source) || fs::file_size(o.source) > 16 * MiB)
        throw std::runtime_error("cannot read flow or source too large");
      tmp.emplace();
      compile(o, tmp->path);
      o.library = tmp->path / "flow.so";
    }
    double cpu = supervise(
        o, {}, [&] { return execute(o, starts); }, [&](auto bytes) { receiver.feed(bytes); });
    summary.settings["worker_cpu_seconds"] = cpu;
    receiver.finish();
  } catch (const std::exception& e) {
    summary.error = e.what();
  }
  summary.settings["epochs_done"] = receiver.epochs;
  summary.settings["received"] = receiver.received;
  for (auto& [d, g] : receiver.front)
    require(summary.save(o.out / std::format("d{}.aig", d), g, true));
}
}  // namespace

int command(int argc, char** argv) try {
  if (argc == 0 || std::string_view(argv[0]) == "--help") {
    std::cout << "aig run (flow.cpp | -c 'resyn2rs') INPUT... [--out front] [--cpu]\n"
                 "[--seconds 60] [--cpu-seconds N] [--memory-mib 2048] [--seed 1] [--epochs N] "
                 "[--no-sandbox]\n";
    return argc ? 0 : 1;
  }
  Summary summary;
  auto o = parse(argc, argv, summary);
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
    if (ext == ".aig" || ext == ".aag" || ext == ".json")
      throw std::runtime_error("output already contains a circuit or summary");
  }
  try {
    run_flow(o, summary);
  } catch (const std::exception& e) {
    summary.error = e.what();
  }
  require(summary.write(o.out / "summary.json"));
  if (!summary.error.empty()) throw std::runtime_error(summary.error);
  std::cout << (o.out / "summary.json").string() << '\n';
  return 0;
} catch (const std::exception& e) {
  std::cerr << "aig run: " << e.what() << '\n';
  return 1;
}
}  // namespace aig::run
