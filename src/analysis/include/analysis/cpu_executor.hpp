#pragma once

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
#include <vector>

namespace aig {

// Runs one set of independent indices at a time. The caller takes one chunk;
// the other workers stay available for subsequent layers and rewrite rounds.
class CpuExecutor {
 public:
  // Zero uses all CPUs available to the calling process.
  explicit CpuExecutor(std::uint32_t threads = 0);
  ~CpuExecutor();

  std::uint32_t threads() const { return threads_; }

  // The operation is shared by the workers and must not throw or call back
  // into this executor. Returns after all writes by the workers are visible.
  template <class Function>
  void for_each(std::uint32_t begin, std::uint32_t end, std::uint32_t grain, Function&& fn) {
    assert(begin <= end && grain > 0);
    const auto count = end - begin;
    const auto team = std::min(threads_, count == 0 ? 1 : 1 + (count - 1) / grain);
    if (team == 1) {
      for (auto i = begin; i < end; ++i) fn(i);
      return;
    }
    const auto chunk = [&](std::uint32_t worker) {
      const auto width = count / team;
      const auto extra = count % team;
      const auto first = begin + worker * width + std::min(worker, extra);
      const auto last = first + width + (worker < extra);
      for (auto i = first; i < last; ++i) fn(i);
    };
    run(team, &chunk, [](const void* job, std::uint32_t worker) {
      (*static_cast<const decltype(chunk)*>(job))(worker);
    });
  }

 private:
  struct Worker;
  void run(std::uint32_t team, const void* job, void (*apply)(const void*, std::uint32_t));

  std::uint32_t threads_;
  const void* job_ = nullptr;
  void (*apply_)(const void*, std::uint32_t) = nullptr;
  std::atomic<std::uint32_t> remaining_{0};
  std::vector<std::unique_ptr<Worker>> workers_;
};

}  // namespace aig
