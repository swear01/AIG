#include "analysis/cpu_executor.hpp"

#include <sched.h>

#include <semaphore>
#include <thread>

namespace aig {

struct CpuExecutor::Worker {
  std::binary_semaphore wake{0};
  std::jthread thread;
};

namespace {
std::uint32_t available_cpus() {
  cpu_set_t set;
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    return static_cast<std::uint32_t>(CPU_COUNT(&set));
  }
  return std::thread::hardware_concurrency();
}
}  // namespace

CpuExecutor::CpuExecutor(std::uint32_t threads)
    : threads_(std::max(1u, threads == 0 ? available_cpus() : threads)) {}

CpuExecutor::~CpuExecutor() {
  for (auto& worker : workers_) {
    worker->thread.request_stop();
    worker->wake.release();
  }
}

void CpuExecutor::run(std::uint32_t team, const void* job,
                      void (*apply)(const void*, std::uint32_t)) {
  if (workers_.size() < team - 1) {
    workers_.reserve(team - 1);
    while (workers_.size() < team - 1) {
      const auto index = static_cast<std::uint32_t>(workers_.size() + 1);
      auto worker = std::make_unique<Worker>();
      worker->thread = std::jthread([this, index, gate = &worker->wake](std::stop_token stop) {
        for (;;) {
          gate->acquire();
          if (stop.stop_requested()) return;
          apply_(job_, index);
          if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) remaining_.notify_one();
        }
      });
      workers_.push_back(std::move(worker));
    }
  }
  job_ = job;
  apply_ = apply;
  remaining_.store(team - 1, std::memory_order_relaxed);
  for (std::uint32_t i = 0; i < team - 1; ++i) workers_[i]->wake.release();
  apply(job, 0);
  for (auto left = remaining_.load(std::memory_order_acquire); left != 0;
       left = remaining_.load(std::memory_order_acquire)) {
    remaining_.wait(left, std::memory_order_acquire);
  }
}

}  // namespace aig
