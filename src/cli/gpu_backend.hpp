#pragma once

#include "engine.hpp"
#include "gpu/rewrite.hpp"

namespace aig::cli {

// The returned callbacks borrow the engine for the session's lifetime.
GraphEngine::DeviceBackend gpu_backend(gpu::RewriteEngine& gpu, std::uint32_t threads);

}  // namespace aig::cli
