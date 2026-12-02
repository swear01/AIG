#include "process.hpp"

#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

namespace aig::test {

namespace {

struct Fd {
  int fd = -1;
  Fd() = default;
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
  ~Fd() { reset(); }
  void reset() {
    if (fd >= 0) ::close(fd);
    fd = -1;
  }
};

bool make_pipe(Fd& r, Fd& w) {
  int p[2];
  if (::pipe2(p, O_CLOEXEC) != 0) return false;
  r.fd = p[0];
  w.fd = p[1];
  return true;
}

// Ignores SIGPIPE while a child is being fed and restores the old
// disposition afterwards. Installed after fork, so children keep the default.
struct SigpipeGuard {
  using Handler = void (*)(int);
  Handler previous = ::signal(SIGPIPE, SIG_IGN);
  SigpipeGuard() = default;
  SigpipeGuard(const SigpipeGuard&) = delete;
  SigpipeGuard& operator=(const SigpipeGuard&) = delete;
  ~SigpipeGuard() {
    if (previous != SIG_ERR) ::signal(SIGPIPE, previous);
  }
};

void drain_nonblocking(Fd& fd, std::string& sink) {
  if (fd.fd < 0) return;
  ::fcntl(fd.fd, F_SETFL, ::fcntl(fd.fd, F_GETFL) | O_NONBLOCK);
  char buf[4096];
  ssize_t got;
  while ((got = ::read(fd.fd, buf, sizeof buf)) > 0) sink.append(buf, static_cast<std::size_t>(got));
}

}  // namespace

ProcessResult run_process(const std::vector<std::string>& argv, const std::string& input,
                          std::chrono::milliseconds timeout) {
  ProcessResult result;
  if (argv.empty()) {
    result.error = "empty argv";
    return result;
  }
  Fd in_r, in_w, out_r, out_w, err_r, err_w, exec_r, exec_w;
  if (!make_pipe(in_r, in_w) || !make_pipe(out_r, out_w) || !make_pipe(err_r, err_w) ||
      !make_pipe(exec_r, exec_w)) {
    result.error = std::string("pipe: ") + std::strerror(errno);
    return result;
  }

  std::vector<char*> args;
  for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
  args.push_back(nullptr);

  pid_t pid = ::fork();
  if (pid < 0) {
    result.error = std::string("fork: ") + std::strerror(errno);
    return result;
  }
  if (pid == 0) {
    // Report any failure before exec through the close-on-exec pipe.
    if (::dup2(in_r.fd, STDIN_FILENO) >= 0 && ::dup2(out_w.fd, STDOUT_FILENO) >= 0 &&
        ::dup2(err_w.fd, STDERR_FILENO) >= 0) {
      ::execvp(args[0], args.data());
    }
    int e = errno;
    if (::write(exec_w.fd, &e, sizeof e) < 0) {
    }
    ::_exit(127);
  }
  in_r.reset();
  out_w.reset();
  err_w.reset();
  exec_w.reset();

  // The child either execs (pipe closes, read returns 0) or reports errno.
  int exec_errno = 0;
  ssize_t n;
  do {
    n = ::read(exec_r.fd, &exec_errno, sizeof exec_errno);
  } while (n < 0 && errno == EINTR);
  if (n != 0) {
    if (n != static_cast<ssize_t>(sizeof exec_errno)) exec_errno = n < 0 ? errno : EIO;
    ::kill(pid, SIGKILL);
    while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
    }
    result.error = "exec " + argv[0] + ": " + std::strerror(exec_errno);
    return result;
  }
  result.started = true;

  SigpipeGuard sigpipe;
  std::size_t written = 0;
  if (input.empty()) {
    in_w.reset();
  } else if (int fl = ::fcntl(in_w.fd, F_GETFL);
             fl < 0 || ::fcntl(in_w.fd, F_SETFL, fl | O_NONBLOCK) != 0) {
    result.error = std::string("fcntl: ") + std::strerror(errno);
    in_w.reset();
  }

  auto deadline = std::chrono::steady_clock::now() + timeout;
  char buf[4096];
  while (out_r.fd >= 0 || err_r.fd >= 0) {
    auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now());
    if (left.count() <= 0) {
      result.timed_out = true;
      break;
    }
    pollfd fds[3];
    int count = 0;
    int idx_out = -1, idx_err = -1, idx_in = -1;
    if (out_r.fd >= 0) { idx_out = count; fds[count++] = {out_r.fd, POLLIN, 0}; }
    if (err_r.fd >= 0) { idx_err = count; fds[count++] = {err_r.fd, POLLIN, 0}; }
    if (in_w.fd >= 0) { idx_in = count; fds[count++] = {in_w.fd, POLLOUT, 0}; }
    int ready = ::poll(fds, count, static_cast<int>(left.count()));
    if (ready < 0) {
      if (errno == EINTR) continue;
      result.error = std::string("poll: ") + std::strerror(errno);
      break;
    }
    auto drain = [&](int idx, Fd& fd, std::string& sink) {
      if (idx < 0 || fds[idx].revents == 0) return;
      ssize_t got = ::read(fd.fd, buf, sizeof buf);
      if (got > 0) {
        sink.append(buf, static_cast<std::size_t>(got));
      } else if (got == 0) {
        fd.reset();
      } else if (errno != EINTR) {
        result.error = std::string("read: ") + std::strerror(errno);
        fd.reset();
      }
    };
    drain(idx_out, out_r, result.out);
    drain(idx_err, err_r, result.err);
    if (idx_in >= 0 && fds[idx_in].revents != 0) {
      ssize_t put = ::write(in_w.fd, input.data() + written, input.size() - written);
      if (put > 0) written += static_cast<std::size_t>(put);
      if ((put < 0 && errno != EAGAIN && errno != EINTR) || written == input.size()) in_w.reset();
    }
  }
  in_w.reset();

  // Timeout or harness failure: stop the child, keep what it already wrote.
  if (result.timed_out || !result.error.empty()) {
    if (::kill(pid, SIGKILL) != 0 && errno != ESRCH) {
      result.error += (result.error.empty() ? "" : "; ") + std::string("kill: ") + std::strerror(errno);
    }
    drain_nonblocking(out_r, result.out);
    drain_nonblocking(err_r, result.err);
  }

  // Output streams closed does not mean the child exited: reap against the
  // same deadline, then kill.
  int status = 0;
  pid_t waited = 0;
  bool overdue = result.timed_out;  // the child was already killed on this path
  while (!overdue) {
    waited = ::waitpid(pid, &status, WNOHANG);
    if (waited != 0) break;  // reaped, or a real waitpid error
    if (std::chrono::steady_clock::now() >= deadline) {
      overdue = true;
      if (result.error.empty()) result.timed_out = true;
      ::kill(pid, SIGKILL);
      break;
    }
    ::usleep(2000);
  }
  if (waited == 0) {
    do {
      waited = ::waitpid(pid, &status, 0);
    } while (waited < 0 && errno == EINTR);
  }
  if (waited != pid) {
    result.error += (result.error.empty() ? "" : "; ") + std::string("waitpid: ") + std::strerror(errno);
    return result;
  }
  if (WIFEXITED(status)) result.exit_code = WEXITSTATUS(status);
  if (WIFSIGNALED(status)) result.signal = WTERMSIG(status);
  return result;
}

}  // namespace aig::test
