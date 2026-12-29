#pragma once

#include "internal.hpp"

namespace aig::run {
#ifdef AIG_FLOW_GPU
// Do not create a CUDA context in a process which will fork a flow.
std::string probe_gpu();
void start_gpu(const Options& options);
Aig on_gpu(const Aig& input, std::string_view commands);
#else
inline std::string probe_gpu() { return "GPU unavailable: built without CUDA"; }
inline void start_gpu(const Options&) { throw std::logic_error("GPU unavailable: built without CUDA"); }
inline Aig on_gpu(const Aig&, std::string_view) { throw std::logic_error("GPU unavailable: built without CUDA"); }
#endif
}  // namespace aig::run
