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
  View cpu_help{};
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
    "--max-depth --rounds", "-z --zero-gain", \
    "Replace four-input cuts with library graphs; bounded depth.", "", false, "-C 1..64 (8): cuts per node.\n" \
    "-z or --zero-gain (off): allow equal area.\n" \
    "--max-depth current..1000000 (current): depth bound for this pass.") \
  X(rewrite_pair, rewrite_pair, none, none, "", "", "--max-depth --max-candidates", "") \
  X(restructure, restructure, restructure, restructure, \
    "-K -C --goal --noise --flow --exact --max-depth", "--trees --area", \
    "-K -C --max-depth --rounds --relax", "--area -v", \
    "Remap cuts; depth may increase if the target allows it.", "", false, "-K 3..6 (6): leaves per cut. -C 1..64 (8): cuts per node.\n" \
    "--noise 0..10 (0): multiply area estimates by 1 + noise * U[0,1).\n" \
    "--flow 0..8 (1): area-flow passes. --exact 0..8 (2): exact-area passes.\n" \
    "--trees (off): also decompose functions into blocks.\n" \
    "--goal D (0): depth target, absolute or signed offset from current (magnitude 0..1000000; floor 0), none removes the target.\n" \
    "--area (off): target current depth instead of --goal; incompatible with -K and -C.\n" \
    "--max-depth current..1000000: hard bound (default max(current,goal); none uses 1000000).") \
  X(balance, balance, balance, balance, "", "", "--max-depth", "-l", \
    "Regroup AND trees by arrival level; depth can change.", "", false, "No flags.") \
  X(b, balance, none, none, "", "", "--max-depth", "-l") \
  X(refactor, refactor, refactor, refactor, "-N --max-depth", "-z --zero-gain", \
    "-N --max-depth", "-z -l", \
    "Factor local Boolean functions; bounded depth.", "", false, "-N 5..12 (10): leaf limit.\n" \
    "-z or --zero-gain (off): allow equal area.\n" \
    "--max-depth current..1000000 (current): depth bound for this pass.") \
  X(dcrefactor, dcrefactor, none, dcrefactor, "", "", "-N -S --max-depth", "-z -l") \
  X(run, run, none, none, "", "", "", "") \
  X(stats, stats, none, none, "", "", "", "") \
  X(write, write, none, none, "", "", "", "") \
  X(resub, resub, resub, resub, "-K -N -F --max-depth", "-z --zero-gain -l", \
    "-K -N -F --max-depth", "-z --zero-gain -l", \
    "Replace gates with expressions over existing signals; bounded depth.", "", false, "-K 4..12 (8): cut leaf limit. -N 0..2 (1): maximum new ANDs.\n" \
    "-F 0..9 (0): fanout levels for observability don't-cares; 0 matches exactly.\n" \
    "-l (off): preserve root levels, not just output depth.\n" \
    "-z or --zero-gain (off): allow equal area.\n" \
    "--max-depth current..1000000 (current): depth bound for this pass.") \
  X(resyn2rs, resyn2rs, resyn2rs, resyn2rs, "", "", "-F --max-depth", "", \
    "Run a fixed sequence of balance, resub, rewrite and refactor; depth can change.", "", false, "No flags.") \
  X(fraig, fraig, fraig, fraig, "", "", "-K -N -W -C --rounds --max-depth", "-v", \
    "Merge functionally equivalent signals by truth table (up to 20 inputs); depth can change.", "", false, "No flags.") \
  X(rewire, rewire, none, rewire, "", "", "-K -N -F -G -L -I -M -P -C -S -T --max-depth", "-v") \
  X(checkpoint, checkpoint, none, none, "", "", "", "") \
  X(restore, restore, none, none, "", "", "", "") \
  X(discard, discard, none, none, "", "", "", "") \
  X(checkpoints, checkpoints, none, none, "", "", "", "")

inline constexpr Command table[] = {
#define AIG_ENTRY(name, handler, cpu, gpu, ...) {#name, Cpu::cpu, Gpu::gpu, __VA_ARGS__},
    AIG_INTERACTIVE_COMMANDS(AIG_ENTRY)
#undef AIG_ENTRY
    flow("kick3", "resyn2rs -F 3, then three rounds of depth restructuring, area recovery and fraig",
     "resyn2rs -F 3; "
     "restructure --relax 4; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3; rewrite -z; refactor -z; rewrite -z; resyn2rs -F 3; "
     "restructure --relax 4; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3; rewrite -z; refactor -z; rewrite -z; resyn2rs -F 3; "
     "restructure --relax 2; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3"),
    flow("qualrs", "resyn2rs, fraig, depth restructuring and two more resyn2rs passes",
     "resyn2rs; fraig; restructure --relax 1; resyn2rs; resyn2rs"),
    flow("depthrs", "resyn2rs, depth restructuring until the depth stops dropping, then resyn2rs",
     "resyn2rs; restructure --rounds 0; resyn2rs"),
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
    bool area = false, depth_only = false;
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
        if (value.empty() || (value.front() == '-' && key != "--goal"))
          throw std::invalid_argument(std::string(key) + ": flag needs a value");
      }
      if (cmd->gpu == Gpu::restructure) {
        area |= key == "--area";
        depth_only |= key == "-K" || key == "-C" || key == "--rounds" || key == "--relax";
        // GPU cuts have narrower limits. Keep valid CPU-only settings
        // eligible without sending them to a GPU that would reject them.
        if (key == "-K" || key == "-C") {
          unsigned n = 0;
          for (char c : value) {
            if (c < '0' || c > '9' || n > 100) throw std::invalid_argument("invalid cut value");
            n = n * 10 + unsigned(c - '0');
          }
          if (key == "-K" ? n < 4 || n > 6 : n < 2 || n > 16) gpu = false;
        }
      } else if (cmd->gpu == Gpu::refactor && key == "-N") {
        const auto pos = value.find_first_not_of('0');
        if (pos != View::npos && contains("2 3 4", value.substr(pos))) cpu = false;
      }
      visit(name, key, value);
    }
    if (area && depth_only) throw std::invalid_argument("incompatible --area flags");
    if (!cpu && !gpu) throw std::invalid_argument("unsupported device options");
    if (sep == s.npos) break;
    s.remove_prefix(sep + 1);
  }
  return cpu && gpu ? Target::any : cpu ? Target::cpu : Target::gpu;
}

}  // namespace aig::commands
