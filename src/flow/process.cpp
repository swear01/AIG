#include <dirent.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/landlock.h>
#include <linux/seccomp.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>

#include "internal.hpp"
#include "gpu.hpp"

namespace aig::run {
namespace {
volatile sig_atomic_t interrupted;
void stop(int) { interrupted = 1; }
long check(long result, const char* what) {
  if (result < 0) throw std::system_error(errno, std::generic_category(), what);
  return result;
}
void confine(bool restrict_io, const fs::path& build, const fs::path& library, const fs::path& prover) {
  check(prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "no new privileges");
  if (restrict_io) {
    // ABI 3 covers truncate as well as write, creation and removal.
    constexpr uint64_t read =
        LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR;
    landlock_ruleset_attr attr{};
    attr.handled_access_fs = (LANDLOCK_ACCESS_FS_TRUNCATE << 1) - 1;
    int rules = check(syscall(SYS_landlock_create_ruleset, &attr, sizeof attr, 0),
                      "Landlock required (ABI 3)");
    auto allow = [&](const fs::path& path, uint64_t rights) {
      landlock_path_beneath_attr rule{};
      rule.allowed_access = rights;
      rule.parent_fd = check(open(path.c_str(), O_PATH | O_CLOEXEC), "open Landlock path");
      check(syscall(SYS_landlock_add_rule, rules, LANDLOCK_RULE_PATH_BENEATH, &rule, 0),
            "Landlock path rule");
      close(rule.parent_fd);
    };
    for (auto dir : {"/usr", "/lib", "/lib64", "/bin"})
      if (fs::exists(dir)) allow(dir, read);
    allow("/dev/null", LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE |
                           LANDLOCK_ACCESS_FS_TRUNCATE);
    if (!prover.empty()) allow(prover, LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_EXECUTE);
    if (!library.empty()) allow(library, LANDLOCK_ACCESS_FS_READ_FILE);
    if (!build.empty()) allow(build, attr.handled_access_fs);
    check(syscall(SYS_landlock_restrict_self, rules, 0), "enable Landlock");
    close(rules);
  }
  // Descendants must stay in the process group even with I/O restrictions off.
#if defined(__x86_64__)
  constexpr unsigned arch = AUDIT_ARCH_X86_64;
#elif defined(__aarch64__)
  constexpr unsigned arch = AUDIT_ARCH_AARCH64;
#else
#error "Specify the native seccomp architecture"
#endif
  std::vector<sock_filter> code = {BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, arch)),
                                   BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, arch, 1, 0),
                                   BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
                                   BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
                                   BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000, 0, 1),
                                   BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS)};
  auto deny = [&](unsigned nr) {
    code.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 1));
    code.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM));
  };
  deny(SYS_setsid);
  deny(SYS_setpgid);
  if (restrict_io) {
    for (unsigned n : {SYS_socket, SYS_connect, SYS_io_uring_setup, SYS_ptrace,
                       SYS_process_vm_writev, SYS_pidfd_getfd, SYS_kill, SYS_pidfd_send_signal})
      deny(n);
  }
  code.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
  sock_fprog filter{static_cast<unsigned short>(code.size()), code.data()};
  check(prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &filter), "enable seccomp");
}

struct Group {
  pid_t pid;
  int pipe;
  bool reaped = false;
  ~Group() {
    close(pipe);
    if (!reaped) {
      kill(-pid, SIGKILL);
      kill(pid, SIGKILL);
      while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
      }
    }
    // Orphaned background jobs now belong to this subreaper.
    while (waitpid(-pid, nullptr, 0) > 0 || errno == EINTR) {
    }
  }
};
// A lowered RLIMIT_NOFILE does not rule out inherited high descriptors.
void close_inherited() {
  auto* dir = opendir("/proc/self/fd");
  if (!dir) check(-1, "open descriptor list");
  for (;;) {
    errno = 0;
    auto* entry = readdir(dir);
    if (!entry) {
      if (errno) check(-1, "read descriptor list");
      break;
    }
    int fd = std::atoi(entry->d_name);
    if (fd > channel && fd != dirfd(dir)) check(close(fd), "close inherited descriptor");
  }
  check(closedir(dir), "close descriptor list");
}
void limit(int kind, rlim_t n) {
  rlimit l{n, n};
  check(setrlimit(kind, &l), "setrlimit");
}
}  // namespace

// waitid detects leader exit even when a grandchild holds the pipe open.
// Leave the leader waitable until the last read so its CPU clock and PGID
// still belong to this child. Never perform a blocking read of a frame.
Usage supervise(const Options& o, const fs::path& build, const std::function<int()>& child,
                const std::function<void(std::span<const char>)>& consume) {
  check(prctl(PR_SET_CHILD_SUBREAPER, 1), "subreaper");
  signal(SIGTERM, stop);
  signal(SIGINT, stop);
  auto begin = Clock::now();
  int fds[2];
  check(pipe2(fds, O_CLOEXEC), "pipe");
  pid_t pid = check(fork(), "fork");
  if (!pid) {
    try {
      signal(SIGTERM, SIG_DFL);
      signal(SIGINT, SIG_DFL);
      check(setpgid(0, 0), "setpgid");
      check(prctl(PR_SET_PDEATHSIG, SIGKILL), "pdeathsig");
      close(fds[0]);
      check(dup2(fds[1], channel), "dup channel");
      close_inherited();
      check(dup2(STDERR_FILENO, STDOUT_FILENO), "redirect stdout");
      check(dup2(check(open("/dev/null", O_RDONLY | O_CLOEXEC), "null input"), 0),
            "redirect stdin");
      limit(RLIMIT_CORE, 0);
      limit(RLIMIT_FSIZE, 64 * MiB);
      // The trusted scheduler and this supervisor both enforce process CPU
      // time. RLIMIT_CPU uses separate kernel accounting and can kill a
      // throttled multi-threaded search before its measured budget expires.
      // Keep that extra hard stop for the compiler and native plugins.
      if (o.cpu && !o.searching()) limit(RLIMIT_CPU, rlim_t(std::ceil(o.cpu)) + 1);
      // The trusted service needs the driver's environment and CUDA's
      // virtual address reservations. Only the restricted worker loads plugins.
      if (o.gpu && build.empty()) start_gpu(o);
      check(clearenv(), "clear environment");
      check(setenv("PATH", "/usr/bin:/bin", 1), "set PATH");
      if (!o.cgroup_memory) limit(RLIMIT_AS, o.memory);
      if (!build.empty()) {
        close(channel);
        check(chdir(build.c_str()), "compiler working directory");
        check(setenv("TMPDIR", build.c_str(), 1), "set TMPDIR");
      }
      confine(o.restrict_io, build, o.library, o.prover);
      _exit(child());
    } catch (const std::exception& e) {
      dprintf(2, "aig run: %s\n", e.what());
    } catch (...) {
      dprintf(2, "aig run: child failed\n");
    }
    _exit(1);
  }
  close(fds[1]);
  Group group{pid, fds[0]};
  check(fcntl(group.pipe, F_SETFL, O_NONBLOCK), "nonblocking pipe");
  clockid_t id;
  if (int e = clock_getcpuclockid(pid, &id))
    throw std::system_error(e, std::generic_category(), "child CPU clock");
  // The GPU service is a child of the worker. As the subreaper, leave
  // both clocks readable until all submitted circuits have been handled.
  const bool gpu = o.gpu && build.empty();
  pid_t service = 0;
  clockid_t service_id{};
  auto budget = [&] {
    if (interrupted) throw std::runtime_error("interrupted");
    timespec now{};
    check(clock_gettime(id, &now), "child CPU time");
    double cpu = now.tv_sec + 1e-9 * now.tv_nsec;
    // Charge the supervising process as well for the built-in search.
    double service_cpu = 0;
    if (service) {
      check(clock_gettime(service_id, &now), "GPU service CPU time");
      service_cpu = now.tv_sec + 1e-9 * now.tv_nsec;
    }
    double total = cpu + service_cpu;
    if (o.searching()) total += double(std::clock()) / CLOCKS_PER_SEC;
    bool expired = (o.cpu && total >= o.cpu) ||
                   std::chrono::duration<double>(Clock::now() - begin).count() >= o.seconds;
    if (expired && (!o.searching() || o.epochs)) throw TimeLimit{};
    return Usage{cpu, expired, service_cpu};
  };
  pollfd output{group.pipe, POLLIN, 0};
  Usage usage{};
  for (;;) {
    if (auto t = budget(); t.expired) return t;
    if (poll(&output, 1, 10) < 0) {
      if (errno == EINTR) continue;
      check(-1, "poll");
    }
    siginfo_t info{};
    if (waitid(P_PID, pid, &info, WEXITED | WNOHANG | WNOWAIT) < 0) {
      if (errno == EINTR) continue;
      check(-1, "waitid");
    }
    bool exited = info.si_pid == pid;
    if (exited) kill(-pid, SIGKILL);
    char buffer[16384];
    if (gpu && !service) {
      pid_t reported;
      auto bytes = read(group.pipe, &reported, sizeof reported);
      if (bytes < 0 && (errno == EINTR || (errno == EAGAIN && !exited))) continue;
      if (bytes != sizeof reported || reported <= 0)
        throw std::runtime_error("GPU service failed to start");
      service = reported;
      if (int e = clock_getcpuclockid(service, &service_id))
        throw std::system_error(e, std::generic_category(), "GPU service CPU clock");
      continue;
    }
    auto n = read(group.pipe, buffer, sizeof buffer);
    usage = budget();
    if (usage.expired) return usage;
    if (n > 0) {
      consume({buffer, size_t(n)});
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && errno != EAGAIN) check(n, "read child");
    if (exited) break;
    if (!n) output.fd = -1;
  }
  int status;
  check(waitpid(pid, &status, 0), "waitpid");
  group.reaped = true;
  if (WIFSIGNALED(status))
    throw std::runtime_error(std::format("child signal {} after {:.3f} CPU seconds",
                                         WTERMSIG(status),usage.cpu));
  if (!WIFEXITED(status) || WEXITSTATUS(status))
    throw std::runtime_error(build.empty() ? "flow failed" : "compile failed");
  return usage;
}

void compile(const Options& o, const fs::path& dir) {
  constexpr char sdk[] =
#include "sdk.inc"
      ;
  fs::create_directory(dir / "aig");
  std::ofstream file(dir / "aig/flow.hpp");
  file.exceptions(std::ios::failbit | std::ios::badbit);
  if (o.gpu) file << "#define AIG_FLOW_GPU_LITERALS 1\n";
  file << sdk;
  file.close();
  fs::copy_file(o.source, dir / "flow.cpp");
  Options limits = o;
  limits.seconds = 30;
  limits.cpu = 20;
  limits.memory = std::min<uint64_t>(limits.memory, 1024 * MiB);
  supervise(
      limits, dir,
      [] {
        execlp("g++", "g++", "-std=c++20", "-O2", "-g1", "-fmax-errors=4", "-D_GLIBCXX_ASSERTIONS",
               "-shared", "-fPIC", "-I.", "flow.cpp", "-o", "flow.so", nullptr);
        perror("compile: g++");
        return 1;
      },
      [](auto) { throw std::runtime_error("unexpected compiler data"); });
}
}  // namespace aig::run
