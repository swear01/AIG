// Exits 0 when a CUDA device is present and 77 otherwise.
#include "cuda_device.hpp"

int main() { return aig::test::has_cuda_device() ? 0 : aig::test::kSkipNoDevice; }
