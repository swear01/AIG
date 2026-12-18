#include "command_loop.hpp"

#include "aig/dont_care.hpp"

#include <CLI/CLI.hpp>

#include <algorithm>
#include <chrono>
#include <format>
#include <functional>
#include <istream>
#include <optional>
#include <ostream>
#include <ranges>
#include <span>
#include <sstream>

namespace aig::cli {

namespace {

using Handler = std::function<Result<>(Engine&, const std::vector<std::string>&, std::ostream&,
                                       const CommandContext&)>;

struct Command {
  std::string_view name;
  Handler handler;
};

// Parses `args` (without the command name) with `app`. Help output goes to
// `out`; the caller should then report success without running the command.
enum class ParseOutcome { run, help };

Result<ParseOutcome> parse(CLI::App& app, const std::vector<std::string>& args, std::ostream& out) {
  std::vector<std::string> reversed(args.rbegin(), args.rend());  // CLI11 expects reverse order
  try {
    app.parse(reversed);
  } catch (const CLI::CallForHelp&) {
    out << app.help();
    return ParseOutcome::help;
  } catch (const CLI::ParseError& e) {
    return std::unexpected(std::string(app.get_name()) + ": " + e.what());
  }
  return ParseOutcome::run;
}

Result<> cmd_read(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Read a combinational AIGER file", "read");
  std::string input;
  app.add_option("input", input, "Input .aig/.aag file")->required();
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  return engine.read(input);
}

Result<> cmd_rewrite(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("One round of single-output rewriting", "rewrite");
  RewriteOptions options;
  SopBalanceOptions depth_options;
  bool depth = false;
  bool verbose = false;
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  app.add_option("--rounds", options.rounds,
                 "Rounds in this command (default 1; 0 = until no AND is removed, or with -d until\n"
                 "the depth no longer drops)");
  auto* zero = app.add_flag("-z,--zero-gain", options.zero_gain,
                            "Also accept replacements that remove no AND (ABC rewrite -z)");
  auto* depth_flag = app.add_flag(
      "-d,--depth", depth,
      "Lower the depth instead: balanced sums of products over 4- to 6-input cuts (ABC if -g)");
  depth_flag->excludes(zero);
  app.add_option("--relax", depth_options.relax,
                 "With -d: levels allowed above the best depth the restructuring reaches (default 0)")
      ->needs(depth_flag);
  app.add_option("-K", depth_options.leaves, "With -d: leaves of a cut, 4 to 6 (default 4; ABC if -g -K)")
      ->needs(depth_flag)
      ->check(CLI::Range(4u, 6u));
  app.add_option("-C", depth_options.cuts,
                 "With -d -K 5|6: cuts a node keeps, its own AND included, 2 to 16 (default 8; ABC if -C)")
      ->needs(depth_flag)
      ->check(CLI::Range(2u, 16u));
  app.add_flag("-v", verbose, "With -d: print the counts and times of every round when the command ends")
      ->needs(depth_flag);
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  if (!depth) return engine.rewrite(options);
  depth_options.max_depth = options.max_depth;
  depth_options.rounds = options.rounds;
  std::string report;
  auto result = engine.sop_balance(depth_options, verbose ? &report : nullptr);
  out << report;
  return result;
}

Result<> cmd_cover(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app(
      "Rebuild the graph from a 4-input cut cover with the fewest cuts under the depth limit",
      "cover");
  SopBalanceOptions options;
  options.area = true;
  bool verbose = false;
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  app.add_flag("-v", verbose, "Print the counts and times when the command ends");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  std::string report;
  auto result = engine.sop_balance(options, verbose ? &report : nullptr);
  out << report;
  return result;
}

Result<> cmd_balance(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Rebalance AND trees", "balance");
  BalanceOptions options;
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  app.add_flag("-l", options.prefer_sharing, "Allow sharing across levels within the global depth limit");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  return engine.balance(options);
}

Result<> cmd_refactor(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Factor single-output cuts", "refactor");
  RefactorOptions options;
  app.add_option("-N", options.max_leaves, "Maximum cut leaves (2 to 12, default 10)")
      ->check(CLI::Range(kRefactorMinLeaves, kRefactorMaxLeaves));
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  app.add_flag("-z", options.zero_gain, "Also accept replacements that remove no AND");
  app.add_flag("-l", options.allow_deeper, "Allow depth growth within the global limit");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  return engine.refactor(options);
}

Result<> cmd_dcrefactor(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Factor single-output cuts over their satisfiability don't-cares", "dcrefactor");
  RefactorOptions options;
  options.dc_support = dc_detail::kDefaultSupport;
  app.add_option("-N", options.max_leaves, "Maximum cut leaves (2 to 12, default 10)")
      ->check(CLI::Range(kRefactorMinLeaves, kRefactorMaxLeaves));
  app.add_option("-S", options.dc_support,
                 "Leaves of the window that proves which leaf values occur, cut leaves included\n(6 to 16, default 12; a cut with S or more leaves is factored exactly)")
      ->check(CLI::Range(dc_detail::kMinSupport, dc_detail::kMaxSupport));
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  app.add_flag("-z", options.zero_gain, "Also accept replacements that remove no AND");
  app.add_flag("-l", options.allow_deeper, "Allow depth growth within the global limit");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  return engine.refactor(options);
}

Result<> cmd_resub(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("One round of Boolean resubstitution", "resub");
  ResubOptions options;
  app.add_option("-K", options.max_leaves, "Maximum cut leaves (4 to 12, default 8)")
      ->check(CLI::Range(4, 12));
  app.add_option("-N", options.max_new_nodes, "Maximum added ANDs (0 to 2, default 1)")
      ->check(CLI::Range(0, 2));
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  app.add_flag("-z,--zero-gain", options.zero_gain, "Also accept replacements with zero AND gain");
  app.add_flag("-l", options.preserve_levels, "Also forbid increasing the level of any replaced root");
  app.add_option("-F", options.odc_levels,
                 "Fanout levels of observability don't-cares (0 to 9, default 0 = none)")
      ->check(CLI::Range(0, 9));
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  return engine.resub(options);
}

Result<> cmd_rewire(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Windowed redundancy addition and removal: add fanins that the window's care\n"
               "set allows, then drop every fanin it no longer needs", "rewire");
  RewireOptions options;
  app.add_option("-K", options.leaves, "Leaf limit of a window (6 to 16, default 11)")
      ->check(CLI::Range(6, 16));
  app.add_option("-N", options.window, "ANDs a window may hold (3 to 2048, default 96)")
      ->check(CLI::Range(3, 2048));
  app.add_option("-F", options.fanins, "Fanin limit of a multi-input AND (2 to 12, default 8)")
      ->check(CLI::Range(2, 12));
  app.add_option("-G", options.adds, "Fanins added to one node per move (0 to 8, default 4)")
      ->check(CLI::Range(0, 8));
  app.add_option("-L", options.locality,
                 "Only add fanins within this many edges of the node (default 0 = whole window; "
                 "larger than the window is capped at the window)");
  app.add_option("-I", options.rounds, "Window rounds (default 10)");
  app.add_option("-M", options.moves, "Move limit per window and round (default 2000)");
  app.add_option("-P", options.patience,
                 "Stop a chain after P times its supernodes of rejected moves in a row "
                 "(default 20; 0 = always run all M moves)");
  app.add_option("-C", options.chains, "Independent chains per window, best kept (1 to 64, default 1)")
      ->check(CLI::Range(1, 64));
  app.add_option("-S", options.seed, "Random seed (default 1)");
  app.add_option("-T", options.seconds, "Start no round after this many seconds (default 0 = no limit)");
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  bool verbose = false;
  app.add_flag("-v", verbose, "Print the counts and times of every round when the command ends");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  std::string report;
  auto result = engine.rewire(options, verbose ? &report : nullptr);
  out << report;
  return result;
}

Result<> cmd_fraig(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Merge functionally equivalent nodes, each merge proven", "fraig");
  FraigOptions options;
  app.add_option("-K", options.max_leaves, "Leaf limit of a proof window (2 to 16, default 16)")
      ->check(CLI::Range(2, 16));
  app.add_option("-N", options.max_window, "ANDs a window may expand (1 to 1024, default 256)")
      ->check(CLI::Range(1, 1024));
  app.add_option("-W", options.words, "Random simulation words per round (1 to 4096, default 64)")
      ->check(CLI::Range(1, 4096));
  app.add_option("--rounds", options.rounds,
                 "Rounds in this command (default 0 = until a round proves no merge)");
  app.add_option("-C", options.conflicts,
                 "Conflict limit of the CPU SAT stage for the pairs the device leaves open;\n"
                 "calls start at a tenth of it (default 100000; 0 = no SAT stage)")
      ->check(CLI::Range(0u, 1u << 30));
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  bool verbose = false;
  app.add_flag("-v", verbose, "Print the counts and times of every round when the command ends");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  std::string report;
  auto result = engine.fraig(options, verbose ? &report : nullptr);
  out << report;
  return result;
}

Result<> cmd_resyn2rs(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Run the balance, rewrite, refactor and resubstitution sequence", "resyn2rs");
  std::optional<std::uint32_t> max_depth;
  bool compact = false;
  std::optional<std::uint32_t> fixed_odc;
  app.add_flag("--compact", compact,
               "Run 13 passes with resub -N 2. Unless -F is given, start at -F 2 and switch to -F 3 "
               "if the first resub removes more ANDs than the following rewrite");
  app.add_option("--max-depth", max_depth,
                 "Global logic depth limit for every pass (default: the depth each pass starts from)");
  app.add_option("-F", fixed_odc,
                 "Fix observability don't-care levels for every resub (0 to 9, default 0 without --compact)")
      ->check(CLI::Range(0, 9));
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};

  enum class Pass { balance, rewrite, rewrite_zero, refactor, refactor_zero, resub };
  using enum Pass;
  enum class Measure { none, before_resub, before_rewrite, after_rewrite };
  struct Step {
    Pass pass;
    std::uint32_t leaves = 0;
    std::uint32_t new_nodes = 1;
    Measure measure = Measure::none;
  };
  constexpr Step steps[] = {
      {balance}, {resub, 6}, {rewrite}, {resub, 6, 2}, {refactor}, {resub, 8},
      {balance}, {resub, 8, 2}, {rewrite}, {resub, 10}, {rewrite_zero}, {resub, 10, 2},
      {balance}, {resub, 12}, {refactor_zero}, {resub, 12, 2}, {rewrite_zero}, {balance},
  };
  constexpr Step compact_steps[] = {
      {balance}, {resub, 6, 2, Measure::before_resub},
      {.pass = rewrite, .measure = Measure::before_rewrite},
      {.pass = refactor, .measure = Measure::after_rewrite},
      {balance}, {resub, 8, 2},
      {rewrite_zero}, {resub, 10, 2}, {balance}, {refactor_zero}, {resub, 12, 2},
      {rewrite_zero}, {balance},
  };
  const std::span<const Step> sequence = compact ? std::span<const Step>(compact_steps)
                                                 : std::span<const Step>(steps);
  auto odc_levels = fixed_odc.value_or(compact ? 2u : 0u);
  const bool adaptive = compact && !fixed_odc;
  std::int64_t before_resub = 0, before_rewrite = 0;
  // A failed step leaves the graph as the steps before it made it. Those steps stay committed,
  // and are listed before the error, each as the command that repeats it.
  std::vector<std::string> committed;
  const auto fail = [&](const std::string& error) -> Result<> {
    for (const auto& line : committed) out << "committed " << line << '\n';
    return std::unexpected(error);
  };
  for (const auto step : sequence) {
    Result<> status;
    std::string command;
    // Like ABC, each step keeps the depth it starts from unless D is given, so the levels a
    // balance removes stay removed.
    auto bound = max_depth;
    // Read just the three boundaries of the first resub/rewrite pair. With
    // per-step depth limits these stats are already needed for the next pass.
    const bool measure = adaptive && step.measure != Measure::none;
    if (!bound || measure) {
      auto now = engine.stats();
      if (!now) return fail(now.error());
      if (!bound) bound = static_cast<std::uint32_t>(now->depth);
      if (measure) {
        const auto ands = static_cast<std::int64_t>(now->ands);
        switch (step.measure) {
          case Measure::before_resub: before_resub = ands; break;
          case Measure::before_rewrite: before_rewrite = ands; break;
          case Measure::after_rewrite:
            if (before_resub - before_rewrite > before_rewrite - ands) odc_levels = 3;
            break;
          case Measure::none: break;
        }
      }
    }
    switch (step.pass) {
      case balance:
        status = engine.balance({.max_depth = bound});
        command = std::format("balance --max-depth {}", *bound);
        break;
      case rewrite:
      case rewrite_zero:
        status = engine.rewrite({.max_depth = bound, .zero_gain = step.pass == rewrite_zero});
        command = std::format("rewrite{} --max-depth {}", step.pass == rewrite_zero ? " -z" : "",
                              *bound);
        break;
      case refactor:
      case refactor_zero:
        status = engine.refactor({.max_depth = bound, .zero_gain = step.pass == refactor_zero});
        command = std::format("refactor{} --max-depth {}",
                              step.pass == refactor_zero ? " -z" : "", *bound);
        break;
      case resub:
        status = engine.resub({.max_depth = bound, .max_leaves = step.leaves,
                               .max_new_nodes = step.new_nodes, .odc_levels = odc_levels});
        command = std::format("resub -K {} -N {} -F {} --max-depth {}", step.leaves,
                              step.new_nodes, odc_levels, *bound);
        break;
    }
    if (!status) return fail(status.error());
    committed.push_back(std::move(command));
  }
  return {};
}

Result<> cmd_rewrite_pair(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("One round of two-output joint rewriting", "rewrite_pair");
  RewritePairOptions options;
  app.add_option("--max-depth", options.max_depth, "Global logic depth limit");
  app.add_option("--max-candidates", options.max_candidates, "Total candidate budget");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  return engine.rewrite_pair(options);
}

Result<> cmd_run(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Execute queued rewrites", "run");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  return engine.run();
}

Result<> cmd_stats(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Report AND count and depth", "stats");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  auto stats = engine.stats();
  if (!stats) return std::unexpected(stats.error());
  out << "ands=" << stats->ands << " depth=" << stats->depth << " pis=" << stats->pis
      << " pos=" << stats->pos << " last_ms=" << std::format("{:.3f}", context.last_ms) << '\n';
  return {};
}

// One grammar for every client: a name prints as one token of the `checkpoints` listing.
bool valid_checkpoint_name(std::string_view name) {
  // A leading '-' would parse as an option.
  return !name.empty() && name.front() != '-' && std::ranges::all_of(name, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-' || c == '.';
  });
}

Result<std::string> parse_name(const char* command, const char* description,
                               const std::vector<std::string>& args, std::ostream& out,
                               bool& help) {
  CLI::App app(description, command);
  std::string name;
  app.add_option("name", name,
                 "Checkpoint name: letters, digits, '_', '-' and '.', not starting with '-'")
      ->required();
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  help = *parsed == ParseOutcome::help;
  if (!help && !valid_checkpoint_name(name)) {
    return std::unexpected(std::string(command) + ": invalid checkpoint name '" + name +
                           "' (use letters, digits, '_', '-' and '.', not starting with '-')");
  }
  return name;
}

Result<> cmd_checkpoint(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
                        const CommandContext&) {
  bool help = false;
  auto name = parse_name("checkpoint", "Remember the current graph under a name", args, out, help);
  if (!name) return std::unexpected(name.error());
  return help ? Result<>{} : engine.checkpoint(*name);
}

Result<> cmd_restore(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
                     const CommandContext&) {
  bool help = false;
  auto name = parse_name("restore", "Make a checkpoint the current graph", args, out, help);
  if (!name) return std::unexpected(name.error());
  return help ? Result<>{} : engine.restore(*name);
}

Result<> cmd_discard(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
                     const CommandContext&) {
  bool help = false;
  auto name = parse_name("discard", "Forget a checkpoint", args, out, help);
  if (!name) return std::unexpected(name.error());
  return help ? Result<>{} : engine.discard(*name);
}

Result<> cmd_checkpoints(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
                         const CommandContext&) {
  CLI::App app("List checkpoints and their memory", "checkpoints");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  auto list = engine.checkpoints();
  if (!list) return std::unexpected(list.error());
  for (const auto& line : list->lines) {
    out << "checkpoint name=" << line.name << " ands=" << line.ands << " depth=" << line.depth
        << " bytes=" << line.bytes << " storage=" << line.storage << '\n';
  }
  out << "checkpoints count=" << list->lines.size() << " bytes=" << list->total_bytes
      << " graph_bytes=" << list->graph_bytes << '\n';
  return {};
}

Result<> cmd_write(Engine& engine, const std::vector<std::string>& args, std::ostream& out,
             [[maybe_unused]] const CommandContext& context) {
  CLI::App app("Write the current AIG as binary AIGER", "write");
  std::string output;
  app.add_option("output", output, "Output .aig file")->required();
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  return engine.write(output);
}

const Command kCommands[] = {
    {"read", cmd_read},       {"rewrite", cmd_rewrite}, {"rewrite_pair", cmd_rewrite_pair},
    {"cover", cmd_cover},
    {"balance", cmd_balance}, {"b", cmd_balance}, {"refactor", cmd_refactor},
    {"dcrefactor", cmd_dcrefactor},
    {"run", cmd_run},         {"stats", cmd_stats},     {"write", cmd_write},
    {"resub", cmd_resub},       {"resyn2rs", cmd_resyn2rs}, {"fraig", cmd_fraig}, {"rewire", cmd_rewire},
    {"checkpoint", cmd_checkpoint}, {"restore", cmd_restore}, {"discard", cmd_discard},
    {"checkpoints", cmd_checkpoints},
};

// Named flows: fixed sequences of other commands, run as one command. Steps are separated by
// "; ". `--max-depth D` is added to every step. Without it every step keeps the depth it starts
// from, as in resyn2rs, or with `keep_start_depth` every step may use the depth the flow starts
// from (for graphs already at their target depth). Every step must be a command that takes
// `--max-depth` and must not set it itself, since the flow appends the bound to each step.
struct Flow {
  std::string_view name;
  std::string_view description;
  std::string_view steps;
  bool keep_start_depth = false;
};

// The one step command that bounds each of its own passes by the depth that pass starts from.
constexpr std::string_view kResyn2rs = "resyn2rs";

const Flow kFlows[] = {
    {"kick3", "resyn2rs, then three rounds of depth kick, area recovery and fraig: fewest ANDs",
     "resyn2rs -F 3; "
     "rewrite -d --relax 4; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3; rewrite -z; refactor -z; rewrite -z; resyn2rs -F 3; "
     "rewrite -d --relax 4; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3; rewrite -z; refactor -z; rewrite -z; resyn2rs -F 3; "
     "rewrite -d --relax 2; resyn2rs -F 3; refactor -z -N 6; resub -z -K 6; resyn2rs -F 3; fraig; "
     "resyn2rs -F 3"},
    {"qualrs", "resyn2rs, fraig, a depth kick and two more resyn2rs: fewer ANDs and levels",
     "resyn2rs; fraig; rewrite -d --relax 1; resyn2rs; resyn2rs"},
    {"depthrs", "resyn2rs, depth restructuring until the depth stops dropping, then resyn2rs",
     "resyn2rs; rewrite -d --rounds 0; resyn2rs"},
    {"cleanrs", "resyn2rs followed by a cheap sharing cleanup",
     "resyn2rs; refactor; rewrite -z; balance"},
    {"polish", "Area polish within the depth the flow starts from; rerun it until ANDs stop falling",
     "resyn2rs -F 2; resub -K 12 -N 2 -F 4; rewrite -z; refactor -z -N 12; resub -K 10 -N 2 -F 2 -z",
     true},
};

Result<> run_flow(const Flow& flow, Engine& engine, const std::vector<std::string>& args,
                  std::ostream& out, const CommandContext& context) {
  CLI::App app(std::string(flow.description), std::string(flow.name));
  app.footer("Steps: " + std::string(flow.steps));
  std::optional<std::uint32_t> max_depth;
  app.add_option("--max-depth", max_depth,
                 flow.keep_start_depth
                     ? "Global logic depth limit for every step (default: the depth the flow starts from)"
                     : "Global logic depth limit for every step (default: the depth each step starts from)");
  auto parsed = parse(app, args, out);
  if (!parsed) return std::unexpected(parsed.error());
  if (*parsed == ParseOutcome::help) return {};
  if (!max_depth && flow.keep_start_depth) {
    auto now = engine.stats();
    if (!now) return std::unexpected(now.error());
    max_depth = static_cast<std::uint32_t>(now->depth);
  }
  std::vector<std::string> committed;
  for (auto part : std::views::split(flow.steps, std::string_view("; "))) {
    const std::string_view step(part.begin(), part.end());
    auto tokens = tokenize(step);
    if (!tokens) return std::unexpected(tokens.error());
    if (tokens->empty()) return std::unexpected(std::string(flow.name) + ": empty step");
    // Steps are plain commands (no nested flow) that take the bound from the flow.
    if (std::ranges::find(kCommands, tokens->front(), &Command::name) == std::ranges::end(kCommands) ||
        std::ranges::find(*tokens, "--max-depth") != tokens->end()) {
      return std::unexpected(std::string(flow.name) + ": bad step '" + std::string(step) + "'");
    }
    // Like resyn2rs, a step without D keeps the depth it starts from; a resyn2rs step bounds
    // each of its own passes that way already.
    auto bound = max_depth;
    if (!bound && tokens->front() != kResyn2rs) {
      auto now = engine.stats();
      if (!now) return std::unexpected(now.error());
      bound = static_cast<std::uint32_t>(now->depth);
    }
    if (bound) {
      tokens->push_back("--max-depth");
      tokens->push_back(std::to_string(*bound));
    }
    // A failed step leaves the steps before it committed: they are listed before the step's own
    // output (where a resyn2rs step lists its own committed passes), as in resyn2rs.
    std::ostringstream step_out;
    auto status = execute(engine, *tokens, step_out, context);
    if (!status) {
      for (const auto& line : committed) out << "committed " << line << '\n';
      out << step_out.str();
      return std::unexpected(std::string(flow.name) + ": " + std::string(step) + ": " +
                             status.error());
    }
    out << step_out.str();
    std::string line;
    for (const auto& token : *tokens) line += (line.empty() ? "" : " ") + token;
    committed.push_back(std::move(line));
  }
  return {};
}

// The marker must stay on one line.
std::string one_line(std::string message) {
  std::ranges::replace(message, '\n', ' ');
  std::ranges::replace(message, '\r', ' ');
  while (!message.empty() && message.back() == ' ') message.pop_back();
  return message.empty() ? std::string("unknown error") : message;
}

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

bool is_blank_or_comment(std::string_view line) {
  auto first = std::ranges::find_if_not(line, is_space);
  return first == line.end() || *first == '#';
}

}  // namespace

Result<std::vector<std::string>> tokenize(std::string_view line) {
  std::vector<std::string> tokens;
  std::size_t i = 0;
  while (i < line.size()) {
    while (i < line.size() && is_space(line[i])) ++i;
    if (i == line.size()) break;
    std::string token;
    while (i < line.size() && !is_space(line[i])) {
      if (line[i] == '"') {
        auto close = line.find('"', i + 1);
        if (close == std::string_view::npos) return std::unexpected("unterminated quote");
        token.append(line.substr(i + 1, close - i - 1));
        i = close + 1;
      } else {
        token.push_back(line[i++]);
      }
    }
    tokens.push_back(std::move(token));
  }
  return tokens;
}

Result<> execute(Engine& engine, const std::vector<std::string>& tokens, std::ostream& out,
                 const CommandContext& context) {
  if (tokens.empty()) return std::unexpected("empty command");
  auto it = std::ranges::find(kCommands, tokens.front(), &Command::name);
  if (it == std::ranges::end(kCommands)) {
    auto flow = std::ranges::find(kFlows, tokens.front(), &Flow::name);
    if (flow != std::ranges::end(kFlows)) {
      std::vector<std::string> args(tokens.begin() + 1, tokens.end());
      try {
        return run_flow(*flow, engine, args, out, context);
      } catch (const std::exception& e) {
        return std::unexpected(std::string(tokens.front()) + ": " + e.what());
      }
    }
    return std::unexpected("unknown command '" + tokens.front() + "'");
  }
  std::vector<std::string> args(tokens.begin() + 1, tokens.end());
  try {
    return it->handler(engine, args, out, context);
  } catch (const std::exception& e) {
    return std::unexpected(std::string(tokens.front()) + ": " + e.what());
  }
}

int run_command_loop(Engine& engine, std::istream& in, std::ostream& out, std::ostream& err,
                     const LoopOptions& options) {
  bool failed = false;
  std::string line;
  CommandContext context;
  while (true) {
    if (options.prompt) err << "aig> " << std::flush;
    if (!std::getline(in, line)) {
      if (in.bad()) {
        err << "aig: error: read error\n" << std::flush;
        return 1;
      }
      break;
    }
    if (is_blank_or_comment(line)) continue;

    const auto start = std::chrono::steady_clock::now();
    auto result = tokenize(line).and_then([&](const std::vector<std::string>& tokens) {
      return execute(engine, tokens, out, context);
    });
    context.last_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (result) {
      out << "ok\n" << std::flush;
    } else {
      out << "error: " << one_line(result.error()) << '\n' << std::flush;
      failed = true;
      if (options.mode == Mode::batch) return 1;
    }
  }
  if (options.prompt) err << '\n';

  // End of script / EOF: run pending work without printing a marker.
  if (auto done = engine.finish(); !done) {
    err << "aig: error: " << one_line(done.error()) << '\n' << std::flush;
    return 1;
  }
  return failed ? 1 : 0;
}

}  // namespace aig::cli
