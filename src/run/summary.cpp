#include "run/summary.hpp"

#include <sys/resource.h>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <format>
#include <sstream>
#include <system_error>
#include <type_traits>

#include "aig/aiger.hpp"

namespace aig::run {
namespace {

std::string quote(std::string_view s) {
  std::string text = "\"";
  // Linux paths and diagnostics can contain arbitrary bytes. Retain UTF-8,
  // replacing malformed sequences rather than emitting an unreadable document.
  while (!s.empty()) {
    const auto c = static_cast<unsigned char>(s.front());
    s.remove_prefix(1);
    if (c >= 128) {
      const unsigned count = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
      const auto valid = [](unsigned char b) { return (b & 0xc0) == 0x80; };
      const auto first = s.empty() ? 0 : static_cast<unsigned char>(s.front());
      if (c < 0xc2 || c > 0xf4 || s.size() < count ||
          !std::ranges::all_of(s.substr(0, count), valid) ||
          (c == 0xe0 && first < 0xa0) || (c == 0xed && first >= 0xa0) ||
          (c == 0xf0 && first < 0x90) || (c == 0xf4 && first >= 0x90)) {
        text += "\\ufffd";
        continue;
      }
      text += static_cast<char>(c);
      text += s.substr(0, count);
      s.remove_prefix(count);
    } else if (c < ' ') {
      text += std::format("\\u{:04x}", c);
    } else {
      if (c == '"' || c == '\\') text += '\\';
      text += static_cast<char>(c);
    }
  }
  return text + '"';
}

std::string device(Device d) {
  return d == Device::automatic ? "auto" : d == Device::cpu ? "cpu" : "gpu";
}

std::string encode(const Settings& settings) {
  std::string json = "{";
  for (const auto& [key, value] : settings) {
    if (json.size() > 1) json += ',';
    json += quote(key) + ':';
    std::visit([&](const auto& v) {
      using T = std::decay_t<decltype(v)>;
      if constexpr (std::is_same_v<T, std::string>) {
        json += quote(v);
      } else {
        if constexpr (std::is_same_v<T, double>)
          if (!std::isfinite(v)) throw std::invalid_argument("nonfinite setting: " + key);
        json += std::format("{}", v);
      }
    }, value);
  }
  return json + '}';
}

}  // namespace

double Summary::cpu_seconds() {
  timespec t{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  // The supervisor reaps the worker, compiler, GPU service and provers
  // before writing the summary, including on timeout or failure.
  rusage children{};
  if (getrusage(RUSAGE_CHILDREN, &children) != 0)
    throw std::system_error(errno, std::generic_category(), "child CPU usage");
  auto seconds = [](timeval v) { return v.tv_sec + 1e-6 * v.tv_usec; };
  return t.tv_sec + 1e-9 * t.tv_nsec + seconds(children.ru_utime) + seconds(children.ru_stime);
}

Result<void> Summary::save(const std::filesystem::path& path, const Aig& net, bool verified,
                           std::string reason) {
  auto bytes = write_aiger(net);
  if (!bytes) return std::unexpected(bytes.error());
  Output output{std::filesystem::absolute(path), depth(net), net.num_ands(), verified,
                std::move(reason)};
  results_.reserve(results_.size() + 1);
  if (auto result = write_file_bytes(path, *bytes); !result) return result;
  const auto old = std::ranges::find(results_, output.file, &Output::file);
  if (old == results_.end())
    results_.push_back(std::move(output));
  else
    *old = std::move(output);
  return {};
}

Result<void> Summary::write(const std::filesystem::path& path) const try {
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::boolalpha << R"({"version":)" << quote(AIG_RUN_VERSION)
      << R"(,"status":)" << quote(error.empty() ? "ok" : "error")
      << R"(,"error":)" << quote(error) << R"(,"seed":)" << seed
      << R"(,"cpu_seconds":)" << std::format("{}", cpu_seconds() - cpu_start_)
      << R"(,"wall_seconds":)" << std::format("{}", elapsed)
      << R"(,"requested":)" << quote(device(requested))
      << R"(,"device":)" << (decision ? quote(device(decision->device)) : "null")
      << R"(,"reason":)" << quote(decision ? decision->reason : error)
      << R"(,"settings":)" << encode(settings) << R"(,"inputs":[)";
  for (const auto& name : inputs) {
    if (&name != &inputs.front()) out << ',';
    out << quote(name);
  }
  out << R"(],"steps":[)";
  for (const auto& step : steps) {
    if (&step != &steps.front()) out << ',';
    out << R"({"command":)" << quote(step.command)
        << R"(,"implementation":)" << quote(step.implementation)
        << R"(,"threads":)" << step.threads << R"(,"settings":)" << encode(step.settings) << '}';
  }
  const auto base = std::filesystem::absolute(path).parent_path();
  // Unproved circuits never appear in the list consumed as a verified front.
  auto entries = [&](bool verified) {
    bool first = true;
    for (const auto& item : results_) {
      if (item.verified != verified) continue;
      if (!first) out << ',';
      first = false;
      out << R"({"depth":)" << item.depth << R"(,"ands":)" << item.ands
          << R"(,"file":)" << quote(item.file.lexically_relative(base).string())
          << R"(,"verified":)" << item.verified;
      if (!item.reason.empty()) out << R"(,"reason":)" << quote(item.reason);
      out << '}';
    }
  };
  out << R"(],"results":[)";
  entries(true);
  out << R"(],"unproven":[)";
  entries(false);
  out << "]}\n";
  if (!out) return std::unexpected(Error{ErrorCode::kIo, "cannot encode summary"});
  return write_file_bytes(path, out.view());
} catch (const std::invalid_argument& e) {
  return std::unexpected(Error{ErrorCode::kFormat, e.what()});
}

}  // namespace aig::run
