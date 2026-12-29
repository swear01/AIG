// The flow (including an arbitrary user .so) never opens the GPU. Its trusted
// child service accepts only graph passes and serialized AIGs, never paths.
// Both belong to the supervised process group and die together on timeout.
#include "gpu.hpp"

#include <cuda_runtime_api.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <sstream>
#include <system_error>

#include "aig/aiger.hpp"
#include "command_loop.hpp"
#include "gpu_backend.hpp"
#include "run/commands.hpp"
#include "run/resources.hpp"

namespace aig::run {
namespace {

int worker_socket = -1;

void put(int fd, const void* data, size_t size) {
  auto p = static_cast<const char*>(data);
  while (size) {
    const auto n = send(fd, p, size, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("GPU service write failed");
    p += n;
    size -= n;
  }
}

void get(int fd, void* data, size_t size) {
  auto p = static_cast<char*>(data);
  while (size) {
    const auto n = read(fd, p, size);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw std::runtime_error("GPU service closed");
    p += n;
    size -= n;
  }
}

void send_frame(int fd, std::string_view bytes) {
  const uint64_t size = bytes.size();
  put(fd, &size, sizeof size);
  put(fd, bytes.data(), size);
}

std::string frame(int fd, uint64_t limit) {
  uint64_t size;
  get(fd, &size, sizeof size);
  if (!size || size > limit) throw std::runtime_error("invalid GPU frame size");
  std::string bytes(size, '\0');
  get(fd, bytes.data(), size);
  return bytes;
}

template <class T>
T require(Result<T> r) {
  if (!r) throw std::runtime_error(r.error().message);
  return std::move(*r);
}

void execute_gpu(cli::GraphEngine& engine, std::string_view text) {
  std::vector<std::vector<std::string>> plan;
  commands::parse(text, [&](auto name, auto key, auto value) {
    if (key.empty()) {
      plan.push_back({std::string(name)});
    } else {
      plan.back().emplace_back(key);
      if (!value.empty()) plan.back().emplace_back(value);
    }
  }, commands::Target::gpu);
  for (auto& args : plan) {
    if (args.front() == "restructure") {
      if (std::erase(args, "--area")) {
        args.front() = "cover";
      } else {
        args.front() = "rewrite";
        args.insert(args.begin() + 1, "-d");
      }
    }
    std::ostringstream report;
    auto r = cli::execute(engine, args, report);
    if (!r) throw std::runtime_error(r.error());
    if (!report.view().empty()) dprintf(2, "%s", report.str().c_str());
  }
}

void serve(int fd, uint64_t memory) {
  gpu::RewriteEngine device;
  cli::GraphEngine engine(cli::gpu_backend(device, resources().cores));
  for (;;) {
    // EOF between frames is a normal shutdown when the flow exits.
    char byte;
    const auto n = recv(fd, &byte, 1, MSG_PEEK);
    if (n == 0) return;
    if (n < 0 && errno == EINTR) continue;
    if (n < 0) throw std::system_error(errno, std::generic_category(), "GPU request");
    auto cmd = frame(fd, commands::command_limit);
    auto bytes = frame(fd, std::min(memory / 16, 32 * MiB));
    auto input = require(parse_aiger(bytes, {.max_nodes = 1000000}));
    if (auto r = engine.load_device(input); !r) throw std::runtime_error(r.error());
    execute_gpu(engine, cmd);
    auto out = require(device.download());
    send_frame(fd, require(write_aiger(out)));
  }
}

}  // namespace

std::string probe_gpu() {
  const pid_t pid = fork();
  if (pid < 0) throw std::system_error(errno, std::generic_category(), "probe GPU");
  if (pid == 0) {
    // The driver can stall during initialization. Never hold startup forever.
    alarm(10);
    int count = 0;
    _exit(cudaGetDeviceCount(&count) == cudaSuccess && count > 0 ? 0 : 1);
  }
  int status;
  while (waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "wait GPU probe");
  }
  return WIFEXITED(status) && !WEXITSTATUS(status) ? "" : "no usable CUDA device";
}

void start_gpu(const Options& options) {
  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds))
    throw std::system_error(errno, std::generic_category(), "GPU channel");
  const auto owner = getpid();
  const auto pid = fork();
  if (pid < 0) throw std::system_error(errno, std::generic_category(), "start GPU service");
  if (pid == 0) {
    close(channel);
    close(fds[0]);
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != owner) _exit(1);
    try {
      serve(fds[1], options.memory);
      _exit(0);
    } catch (const std::exception& e) {
      dprintf(2, "aig run GPU: %s\n", e.what());
    }
    _exit(1);
  }
  close(fds[1]);
  worker_socket = fds[0];
}

Aig on_gpu(const Aig& input, std::string_view text) {
  auto bytes = require(write_aiger(input));
  send_frame(worker_socket, text);
  send_frame(worker_socket, bytes);
  return require(parse_aiger(frame(worker_socket, 32 * MiB), {.max_nodes = 1000000}));
}

}  // namespace aig::run
