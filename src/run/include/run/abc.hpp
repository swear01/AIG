#pragma once
#include <string>

namespace aig::cec {
enum class Verdict {
  equivalent,
  not_equivalent,  // ABC printed a non-equivalence line
  undecided,       // ABC finished without a verdict (read error, resource limit, ...)
  timeout,
  abc_missing,     // ABC executable not configured or not runnable
  abc_failed,      // non-zero exit or killed by a signal
  bad_argument,    // path cannot be passed safely to ABC
};

// $AIG_ABC if set, else the first `abc` on PATH; empty when there is none.
std::string configured_abc();

// Classifies ABC output: equivalent only if some whole line begins with
// "Networks are equivalent".
Verdict classify_output(const std::string& output);

}  // namespace aig::cec
