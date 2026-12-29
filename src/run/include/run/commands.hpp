// Self-contained C++20: also included verbatim in the user flow SDK.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>

namespace aig::commands {
using View = std::string_view;
inline constexpr std::size_t command_limit = 4096;

enum class Cpu { none, balance, rewrite, refactor, resub, restructure, fraig, resyn2rs };
enum class Gpu { none, balance, rewrite, refactor, dcrefactor, resub, restructure, fraig,
                 rewire, resyn2rs, flow };
enum class Target { cpu, gpu, any };

struct Command {
  View name;
  Cpu cpu;
  Gpu gpu;
  View keys, switches;          // CPU options with and without values
  View gpu_keys, gpu_switches;  // GPU options with and without values
  View description{}, steps{};
  bool keep_start_depth = false;
};

// Named flows are non-recursive. The depth bound applies to each step, or
// (keep_start_depth) to the sequence as a whole.
constexpr Command flow(View name, View description, View steps, bool keep_start_depth = false) {
  return {name, Cpu::none, Gpu::flow, "", "", "--max-depth", "", description, steps,
          keep_start_depth};
}

// Name, interactive handler, CPU and GPU implementation, then flags.
// "none" means not a graph pass on that target, e.g. interactive I/O.
// Keep the macro free of CLI11 and CUDA types for compile-time parsing.
#define AIG_INTERACTIVE_COMMANDS(X) \
  X(read, read, none, none, "", "", "", "") \
  X(rewrite, rewrite, rewrite, rewrite, "-C --max-depth", "-z --zero-gain", \
    "--max-depth --rounds --relax -K -C", "-z --zero-gain -d --depth -v") \
  X(rewrite_pair, rewrite_pair, none, none, "", "", "--max-depth --max-candidates", "") \
  X(cover, cover, none, none, "", "", "--max-depth", "-v") \
  X(balance, balance, balance, balance, "", "", "--max-depth", "-l") \
  X(b, balance, none, none, "", "", "--max-depth", "-l") \
  X(refactor, refactor, refactor, refactor, "-N --max-depth", "-z --zero-gain", \
    "-N --max-depth", "-z -l") \
  X(dcrefactor, dcrefactor, none, dcrefactor, "", "", "-N -S --max-depth", "-z -l") \
  X(run, run, none, none, "", "", "", "") \
  X(stats, stats, none, none, "", "", "", "") \
  X(write, write, none, none, "", "", "", "") \
  X(resub, resub, resub, resub, "-K -N -F --max-depth", "-z --zero-gain -l", \
    "-K -N -F --max-depth", "-z --zero-gain -l") \
  X(resyn2rs, resyn2rs, resyn2rs, resyn2rs, "", "", "-F --max-depth", "") \
  X(fraig, fraig, fraig, fraig, "", "", "-K -N -W -C --rounds --max-depth", "-v") \
  X(rewire, rewire, none, rewire, "", "", "-K -N -F -G -L -I -M -P -C -S -T --max-depth", "-v") \
  X(checkpoint, checkpoint, none, none, "", "", "", "") \
  X(restore, restore, none, none, "", "", "", "") \
  X(discard, discard, none, none, "", "", "", "") \
  X(checkpoints, checkpoints, none, none, "", "", "", "")

inline constexpr Command table[] = {
#define AIG_ENTRY(name, handler, cpu, gpu, ...) {#name, Cpu::cpu, Gpu::gpu, __VA_ARGS__},
    AIG_INTERACTIVE_COMMANDS(AIG_ENTRY)
#undef AIG_ENTRY
    {"restructure", Cpu::restructure, Gpu::restructure, "-K -C --goal --noise --flow --exact",
     "--trees", "-K -C --max-depth --rounds --relax", "--area -v"},
    flow("kick3", "resyn2rs -F 3, then three rounds of depth restructuring, area recovery and fraig",
     "resyn2rs -F 3; "
     "rewrite -d --relax 4; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3; rewrite -z; refactor -z; rewrite -z; resyn2rs -F 3; "
     "rewrite -d --relax 4; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3; rewrite -z; refactor -z; rewrite -z; resyn2rs -F 3; "
     "rewrite -d --relax 2; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3"),
    flow("qualrs", "resyn2rs, fraig, depth restructuring and two more resyn2rs passes",
     "resyn2rs; fraig; rewrite -d --relax 1; resyn2rs; resyn2rs"),
    flow("depthrs", "resyn2rs, depth restructuring until the depth stops dropping, then resyn2rs",
     "resyn2rs; rewrite -d --rounds 0; resyn2rs"),
    flow("cleanrs", "resyn2rs followed by refactor, rewrite -z and balance",
     "resyn2rs; refactor; rewrite -z; balance"),
    flow("polish", "Area polish within the depth the flow starts from; rerun it until ANDs stop falling",
     "resyn2rs -F 2; resub -K 12 -N 2 -F 4; rewrite -z; refactor -z -N 12; resub -K 10 -N 2 -F 2 -z",
     true),
};

constexpr const Command* find(View name) {
  for (const auto& cmd : table)
    if (cmd.name == name) return &cmd;
  return nullptr;
}

constexpr View word(View& s) {
  const auto pos = s.find_first_not_of(" \t\r\n");
  if (pos == s.npos) {
    s = {};
    return {};
  }
  s.remove_prefix(pos);
  const auto w = s.substr(0, s.find_first_of(" \t\r\n"));
  s.remove_prefix(w.size());
  return w;
}

constexpr bool contains(View list, View w) {
  while (!list.empty())
    if (word(list) == w) return true;
  return false;
}

// Visit (name, {}, {}) and then (name, flag, value) for each step. The
// returned intersection is for the entire sequence, not just the last step.
// Literal parsing checks vocabulary and arity. Implementations check ranges.
template <class F>
constexpr Target parse(View s, F visit, Target target = Target::cpu) {
  if (s.size() > command_limit) throw std::invalid_argument("command too long");
  if (s.find('\0') != s.npos) throw std::invalid_argument("invalid NUL in command");
  bool cpu = target != Target::gpu, gpu = target != Target::cpu;
  for (;;) {
    const auto sep = s.find(';');
    auto part = s.substr(0, sep);
    const auto name = word(part);
    const auto* cmd = find(name);
    if (!cmd) throw std::invalid_argument("unknown command: " + std::string(name));
    cpu = cpu && cmd->cpu != Cpu::none;
    gpu = gpu && cmd->gpu != Gpu::none;
    if (!cpu && !gpu)
      throw std::invalid_argument("unavailable command for this plan: " + std::string(name));
    bool depth = false, depth_only = false, zero = false;
    visit(name, View{}, View{});
    while (!part.empty()) {
      const auto key = word(part);
      if (key.empty()) break;
      const bool cpu_value = cpu && contains(cmd->keys, key);
      const bool gpu_value = gpu && contains(cmd->gpu_keys, key);
      cpu = cpu_value || (cpu && contains(cmd->switches, key));
      gpu = gpu_value || (gpu && contains(cmd->gpu_switches, key));
      if (!cpu && !gpu)
        throw std::invalid_argument(std::string(name) + ": unknown or unsupported flag " +
                                    std::string(key));
      View value;
      if (cpu_value || gpu_value) {
        value = word(part);
        if (value.empty() || value.front() == '-')
          throw std::invalid_argument(std::string(key) + ": flag needs a value");
      }
      if (cmd->gpu == Gpu::rewrite) {
        depth |= key == "-d" || key == "--depth";
        depth_only |= key == "-K" || key == "-C" || key == "--relax" || key == "-v";
        zero |= key == "-z" || key == "--zero-gain";
      }
      visit(name, key, value);
    }
    if ((depth_only && !depth) || (depth && zero)) {
      gpu = false;
      if (!cpu) throw std::invalid_argument("invalid GPU rewrite flags");
    }
    if (sep == s.npos) break;
    s.remove_prefix(sep + 1);
  }
  return cpu && gpu ? Target::any : cpu ? Target::cpu : Target::gpu;
}

}  // namespace aig::commands
