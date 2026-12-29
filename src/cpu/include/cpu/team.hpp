#pragma once

#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace aig::cpu {

// Owned by a single flow worker. The caller participates; helpers are created
// only for the first parallel pass and park between dispatches.
class Team {
 public:
  explicit Team(unsigned size) : size_(std::max(1u, size)) {}
  Team(const Team&) = delete;
  ~Team() { stop(); }
  unsigned size() const { return size_; }

  // Each task owns its scratch and gets more work by claiming small ranges.
  // No task may outlive this barrier, including when a callback throws.
  template <class F>
  void run(F&& fn) {
    indexed([&](unsigned) { fn(); });
  }

  template <class F>
  void indexed(F&& fn) {
    if (helpers_.empty()) start();
    task_ = [&fn](unsigned i) { fn(i); };
    pending_ = size_ - 1;
    ++generation_;
    generation_.notify_all();
    invoke(0);
    for (auto n = pending_.load(); n; n = pending_.load()) pending_.wait(n);
    task_ = {};
    for (auto& error : errors_)
      if (error) std::rethrow_exception(error);
  }

 private:
  void invoke(unsigned i) noexcept {
    errors_[i] = {};
    try {
      task_(i);
    } catch (...) {
      errors_[i] = std::current_exception();
    }
  }
  void start() {
    errors_.resize(size_);
    try {
      for (unsigned i = 1; i < size_; ++i)
        helpers_.emplace_back([this, i] {
          unsigned seen = 0;
          for (;;) {
            generation_.wait(seen);
            seen = generation_.load();
            if (stopping_) return;
            invoke(i);
            if (--pending_ == 0) pending_.notify_one();
          }
        });
    } catch (...) {
      stop();
      stopping_ = false;
      generation_ = 0;
      throw;
    }
  }
  void stop() {
    if (helpers_.empty()) return;
    stopping_ = true;
    ++generation_;
    generation_.notify_all();
    helpers_.clear();
  }

  unsigned size_;
  std::atomic<unsigned> generation_{0}, pending_{0};
  std::atomic<bool> stopping_{false};
  std::function<void(unsigned)> task_;
  std::vector<std::exception_ptr> errors_;
  std::vector<std::jthread> helpers_;
};

}  // namespace aig::cpu
