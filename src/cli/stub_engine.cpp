#include "engine.hpp"

namespace aig::cli {

namespace {
std::unexpected<std::string> not_implemented() { return std::unexpected(std::string("not implemented")); }
}  // namespace

Result<> StubEngine::read(const std::filesystem::path&) { return not_implemented(); }
Result<> StubEngine::rewrite(const RewriteOptions&) { return not_implemented(); }
Result<> StubEngine::rewrite_pair(const RewritePairOptions&) { return not_implemented(); }
// No graph can be loaded yet, and only read may run without one.
Result<> StubEngine::run() { return std::unexpected("no AIG loaded"); }
Result<Stats> StubEngine::stats() { return not_implemented(); }
Result<> StubEngine::write(const std::filesystem::path&) { return not_implemented(); }
Result<> StubEngine::finish() { return {}; }

}  // namespace aig::cli
