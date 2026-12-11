#include "aig/aiger.hpp"
#include "gpu/rewrite.hpp"
#include "test_util.hpp"

int main() {
  using namespace aig;
  constexpr auto name = "test_gpu_followup_capacity";
  const auto input = parse_aiger_file(AIG_GPU_FIXTURES "/iwls_ex277_before_resub.aig");
  CHECK_OK(input);
  if (!input) return test::finish(name);
  CHECK(input->num_pis == 12);
  CHECK_OK(check_topological(*input));

  gpu::RewriteEngine engine;
  const auto loaded = engine.load(*input);
  CHECK_OK(loaded);
  if (!loaded) return test::finish(name);
  constexpr std::uint32_t bound = 49;
  gpu::RoundStats stats;
  // Keep restart coverage even if a device's first batch leaves more spare slots.
  engine.limit_followup_slots(0);
  const auto snapshot = engine.resub(nullptr, bound, {
      .max_leaves = 12, .max_new_nodes = 2, .odc_levels = 2}, &stats);
  CHECK_OK(snapshot);
  if (!snapshot) return test::finish(name);
  CHECK(stats.followup_restarts > 0);
  CHECK(stats.followup_committed > 0);

  const auto output = engine.download();
  CHECK_OK(output);
  if (!output) return test::finish(name);
  const auto canonical = check_canonical(*output);
  CHECK_OK(canonical);
  if (!canonical) return test::finish(name);
  CHECK(depth(*output) <= bound);
  CHECK(output->num_ands() <= loaded->ands);
  CHECK(output->num_pis == input->num_pis);
  CHECK(test::truth_tables(*output) == test::truth_tables(*input));
  return test::finish(name);
}
