// Public, self-contained C++20 SDK. Only the function table and scalar handles
// cross the shared library boundary. CMake prefixes this file with AIG_FLOW_ABI.
#pragma once
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

extern "C" {
struct aig_circuit;
struct aig_worker;
struct aig_flow_api {
  const char* (*error)();
  void (*drop)(aig_circuit*);
  int (*ands)(const aig_circuit*);
  int (*depth)(const aig_circuit*);
  aig_circuit* (*make)(unsigned, unsigned, const unsigned*, const unsigned*, unsigned,
                       const unsigned*);
  unsigned (*count)();
  aig_circuit* (*start)(unsigned);
  int (*keep)(const aig_circuit*);
  int (*epoch)();
  bool (*running)();
  aig_worker* (*worker)(uint64_t);
  void (*destroy)(aig_worker*);
  aig_circuit* (*run)(aig_worker*, const aig_circuit*, const char*);
  int (*load)(aig_worker*, const aig_circuit*);
  aig_circuit* (*save)(aig_worker*);
  int (*shrink)(aig_worker*, int, int);
  int (*deepen)(aig_worker*, int, double);
  int (*shake)(aig_worker*, int);
};
}

namespace aig {
inline const aig_flow_api* api;

template <class T>
T checked_flow(T value) {
  if (!value) throw std::runtime_error(api->error());
  return value;
}

inline constexpr size_t command_limit = 4096;
__attribute__((format(printf, 1, 2))) inline std::string text(const char* fmt, ...) {
  char buf[command_limit + 1];
  va_list args;
  va_start(args, fmt);
  int n = vsnprintf(buf, sizeof buf, fmt, args);
  va_end(args);
  if (n < 0 || n > static_cast<int>(command_limit))
    throw std::runtime_error("command too long or invalid");
  return {buf, static_cast<size_t>(n)};
}

namespace commands {
using View = std::string_view;
constexpr View word(View& s) {
  auto pos = s.find_first_not_of(" \t\r\n");
  if (pos == s.npos) {
    s = {};
    return {};
  }
  s.remove_prefix(pos);
  auto w = s.substr(0, s.find_first_of(" \t\r\n"));
  s.remove_prefix(w.size());
  return w;
}
constexpr bool contains(View list, View w) {
  while (!list.empty())
    if (word(list) == w) return true;
  return false;
}
// The same grammar is used for literal and dynamically composed commands.
template <class F>
constexpr void parse(View s, F visit) {
  if (s.size() > command_limit) throw "command too long";
  if (s.find('\0') != s.npos) throw "invalid NUL in command";
  for (;;) {
    auto sep = s.find(';');
    auto part = s.substr(0, sep);
    auto name = word(part);
    View keys, switches;
    if (name == "rewrite" || name == "refactor" || name == "resub") {
      switches = "-z --zero-gain";
      keys = name == "rewrite" ? "-C --max-depth" : "-N --max-depth";
      if (name == "resub") {
        keys = "-K -N -F --max-depth";
        switches = "-l -z --zero-gain";
      }
    } else if (name == "restructure") {
      keys = "-K -C --goal --noise --flow --exact";
      switches = "--trees";
    } else if (name != "balance" && name != "fraig" && name != "resyn2rs") {
      if (std::is_constant_evaluated()) throw "unknown or unavailable CPU command";
      throw std::invalid_argument("unknown or unavailable CPU command: " + std::string(name));
    }
    visit(name, View{}, View{});
    while (!part.empty()) {
      auto k = word(part);
      if (k.empty()) break;
      View v;
      if (contains(keys, k)) {
        v = word(part);
        if (v.empty() || v.front() == '-') throw "flag needs a value";
      } else if (!contains(switches, k)) {
        if (std::is_constant_evaluated()) throw "unknown or unsupported CPU flag";
        throw std::invalid_argument(std::string(name) + ": unknown or unsupported CPU flag " +
                                    std::string(k));
      }
      visit(name, k, v);
    }
    if (sep == s.npos) break;
    s.remove_prefix(sep + 1);
  }
}
struct Command {
  View value;
  template <size_t N>
  consteval Command(const char (&s)[N]) : value(s, N - 1) {
    parse(value, [](View, View, View) {});
  }
  Command(const std::string& s) : value(s) {}
};
}  // namespace commands

class Circuit {
  std::shared_ptr<const aig_circuit> p;

 public:
  explicit Circuit(aig_circuit* c) : p(checked_flow(c), api->drop) {}
  const aig_circuit* get() const {
    if (!p) throw std::logic_error("moved circuit");
    return p.get();
  }
  int ands() const { return api->ands(get()); }
  int depth() const { return api->depth(get()); }
};

struct Builder {
  unsigned inputs;
  std::vector<unsigned> a, b, outputs;
  explicit Builder(unsigned n) : inputs(n) {}
  unsigned input(unsigned i) const { return 2 * (i + 1); }
  unsigned gate(unsigned x, unsigned y) {
    a.push_back(x);
    b.push_back(y);
    return 2 * (inputs + a.size());
  }
  Circuit build() const {
    if (a.size() != b.size()) throw std::invalid_argument("gate count mismatch");
    return Circuit(api->make(inputs, a.size(), a.data(), b.data(), outputs.size(), outputs.data()));
  }
};

class Worker {
  std::unique_ptr<aig_worker, void (*)(aig_worker*)> p;

 public:
  static Worker borrow(aig_worker* w) { return Worker(*w); }

 private:
  explicit Worker(aig_worker& w) : p(&w, [](aig_worker*) {}) {}

 public:
  explicit Worker(uint64_t seed) : p(checked_flow(api->worker(seed)), api->destroy) {}
  [[nodiscard]] Circuit run(const Circuit& c, commands::Command cmd) {
    if (cmd.value.size() > command_limit) throw std::length_error("command too long");
    if (cmd.value.find('\0') != cmd.value.npos)
      throw std::invalid_argument("invalid NUL in command");
    return Circuit(api->run(p.get(), c.get(), std::string(cmd.value).c_str()));
  }
  void load(const Circuit& c) { checked_flow(api->load(p.get(), c.get())); }
  [[nodiscard]] Circuit save() { return Circuit(api->save(p.get())); }
  bool shrink(int depth, int slack = 0) {
    return checked_flow(api->shrink(p.get(), depth, slack)) == 2;
  }
  bool deepen(int goal, double exchange = 1) {
    return checked_flow(api->deepen(p.get(), goal, exchange)) == 2;
  }
  void shake(int moves) { checked_flow(api->shake(p.get(), moves)); }
};

struct Flow {
  uint64_t seed;
  unsigned epochs;
  std::vector<Circuit> starts() const {
    std::vector<Circuit> s;
    for (unsigned i = 0; i < api->count(); i++) s.emplace_back(api->start(i));
    return s;
  }
  Worker worker(uint64_t s) const { return Worker(s); }
  bool running() const { return api->running(); }
  void keep(const Circuit& c) const { checked_flow(api->keep(c.get())); }
  void epoch() const { checked_flow(api->epoch()); }
};
}  // namespace aig

#define AIG_FLOW(name)                                                                      \
  static void name(aig::Flow&);                                                             \
  extern "C" const char* aig_flow_version() { return AIG_FLOW_ABI; }                        \
  extern "C" int aig_flow_main(const aig_flow_api* table, uint64_t seed, unsigned epochs) { \
    aig::api = table;                                                                       \
    aig::Flow f{seed, epochs};                                                              \
    try {                                                                                   \
      name(f);                                                                              \
      return 0;                                                                             \
    } catch (const std::exception& e) {                                                     \
      fprintf(stderr, "flow: %s\n", e.what());                                              \
    } catch (...) {                                                                         \
      fprintf(stderr, "unknown flow exception\n");                                          \
    }                                                                                       \
    return 1;                                                                               \
  }                                                                                         \
  static void name([[maybe_unused]] aig::Flow& flow)
