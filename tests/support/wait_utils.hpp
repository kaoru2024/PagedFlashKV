// SPDX-License-Identifier: Apache-2.0
// PagedFlashKV — header-only polling helpers for the concurrency suites.
//
// These suites synchronise on *observable state* (backend submit counters, pool
// statistics, slot snapshots) rather than on sleeps, so they stay deterministic
// on a loaded CI runner instead of turning into random failures.
#pragma once

#include <chrono>
#include <functional>
#include <thread>
#include <vector>

namespace pfkv::test {

inline bool wait_until(const std::function<bool()>& predicate,
                       std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return predicate();
}

inline void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// Joins a thread vector on scope exit. A failing ASSERT_* returns from the test
// body immediately, and a still-joinable std::thread there would terminate the
// whole binary instead of reporting the assertion that actually failed.
class ThreadJoiner {
 public:
  explicit ThreadJoiner(std::vector<std::thread>& threads) noexcept : threads_(threads) {}
  ~ThreadJoiner() { join_all(); }
  ThreadJoiner(const ThreadJoiner&) = delete;
  ThreadJoiner& operator=(const ThreadJoiner&) = delete;

  void join_all() noexcept {
    for (auto& thread : threads_) {
      if (thread.joinable()) thread.join();
    }
  }

 private:
  std::vector<std::thread>& threads_;
};

} // namespace pfkv::test
