// Stand-in for ABC used to test the CEC wrapper without ABC installed.
// Behaviour is chosen by the FAKE_ABC_MODE environment variable.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>

int main(int argc, char** argv) {
  const char* env = std::getenv("FAKE_ABC_MODE");
  std::string_view mode = env ? env : "";
  const char* cmd = argc > 2 ? argv[2] : "";
  std::printf("======== ABC command line \"%s\"\n", cmd);
  if (mode == "equivalent") {
    std::puts("Networks are equivalent after structural hashing.  Time =     0.00 sec");
  } else if (mode == "echo_only") {
    // The phrase appears, but never at the start of a line.
    std::printf("Cannot open input file \"Networks are equivalent.aig\". \n");
    std::puts("abc> Networks are equivalent");
  } else if (mode == "stderr_only") {
    std::fputs("Networks are equivalent\n", stderr);
  } else if (mode == "different") {
    std::puts("Networks are NOT EQUIVALENT.  Time =     0.01 sec");
  } else if (mode == "nonzero") {
    std::puts("Networks are equivalent");
    return 3;
  } else if (mode == "hang") {
    std::puts("Networks are equivalent");
    std::fflush(stdout);
    std::this_thread::sleep_for(std::chrono::seconds(30));
  } else if (mode == "crash") {
    std::fflush(stdout);
    std::abort();
  }
  return 0;
}
