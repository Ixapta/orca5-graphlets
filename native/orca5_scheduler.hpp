// Worker pool with two ways to share out vertices.
//
// range() gives each worker one contiguous range of equal load. run() hands out precomputed chunks
// through one shared atomic cursor: first the heavy vertices by descending estimated cost, one per
// chunk, then the rest by descending label, in chunks bounded by `grain` vertices and by cost. A
// single worker takes all vertices in label order.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <numeric>
#include <span>
#include <thread>
#include <vector>

#include "orca5_bitset_tile.hpp"

namespace orca5 {

class WorkerPool {
 public:
  using Each = std::function<void(int worker)>;
  using Task = std::function<void(int worker, const i32* first, const i32* last)>;

  explicit WorkerPool(int workers) {
    try {
      for (int w = 1; w < workers; ++w) threads_.emplace_back([this, w] { serve(w); });
    } catch (...) {
      shut_down();
      throw;
    }
  }
  ~WorkerPool() { shut_down(); }

  int size() const { return static_cast<int>(threads_.size()) + 1; }

  // Calls body once on every worker, with the caller as worker 0. The body must not throw.
  void each(const Each& body) {
    if (threads_.empty()) return body(0);
    body_ = &body;
    busy_ = static_cast<int>(threads_.size());
    ++round_;
    round_.notify_all();
    body(0);
    for (int left; (left = busy_) != 0;) busy_.wait(left);
  }

  // Calls body(worker, lo, hi) once on every worker, for ranges of about equal load that cover
  // 0 .. n. load(v), the load of all vertices below v, is 0 at 0 and strictly increasing. The body
  // must not throw.
  template <class Load, class Body>
  void range(i64 n, const Load& load, const Body& body) {
    const int parts = size();
    const auto cut = [&](int w) {
      const i64 goal = load(n) * w / parts;
      i64 lo = 0;
      for (i64 hi = n; lo < hi;) {
        const i64 middle = lo + (hi - lo) / 2;
        const bool below = load(middle) < goal;
        (below ? lo : hi) = middle + below;
      }
      return lo;
    };
    each([&](int w) { body(w, cut(w), cut(w + 1)); });
  }

  // Prepares the chunks of run(). Vertices of cost 1 count towards the cost of a chunk only.
  void plan(std::span<const i64> cost, int grain) {
    const i64 n = cost.size();
    const int workers = size();
    grain = std::max(grain, 1);
    order_.clear();
    starts_.assign(1, 0);
    if (workers == 1) {
      order_.resize(n);
      std::iota(order_.begin(), order_.end(), 0);
      starts_.push_back(order_.size());
      return;
    }
    order_.reserve(n);
    const i64 total = std::accumulate(cost.begin(), cost.end(), i64{0});
    const i64 heavy = total / (i64{workers} * 64) + 1;
    for (i64 v = 0; v < n; ++v)
      if (cost[v] >= heavy) order_.push_back(v);
    std::stable_sort(order_.begin(), order_.end(), [&cost](i32 a, i32 b) { return cost[a] > cost[b]; });
    for (std::size_t end = 1; end <= order_.size(); ++end) starts_.push_back(end);
    i64 load = 0;
    int size = 0;
    for (i64 v = n - 1; v >= 0; --v) {
      if (cost[v] >= heavy) continue;
      order_.push_back(v);
      load += cost[v];
      size += cost[v] > 1;
      if (size < grain && load < heavy) continue;
      starts_.push_back(order_.size());
      load = 0, size = 0;
    }
    if (starts_.back() != order_.size()) starts_.push_back(order_.size());
  }

  // Covers every planned vertex once with calls of task. Then every worker calls done once. Neither
  // may throw.
  void run(const Task& task, const Each& done) {
    cursor_ = 0;
    each([this, &task, &done](int worker) {
      const std::size_t chunks = starts_.size() - 1;
      for (std::size_t at; (at = cursor_.fetch_add(1, std::memory_order_relaxed)) < chunks;)
        task(worker, order_.data() + starts_[at], order_.data() + starts_[at + 1]);
      done(worker);
    });
  }

 private:
  void serve(int worker) {
    for (int seen = 0;;) {
      round_.wait(seen);
      seen = round_;
      if (stopping_) return;
      (*body_)(worker);
      if (--busy_ == 0) busy_.notify_all();
    }
  }

  void shut_down() {
    stopping_ = true;
    ++round_;
    round_.notify_all();
    for (std::thread& thread : threads_) thread.join();
  }

  std::vector<i32> order_;
  std::vector<std::size_t> starts_{0};  // chunk i is order_[starts_[i] .. starts_[i + 1])
  const Each* body_ = nullptr;
  alignas(64) std::atomic<std::size_t> cursor_{0};
  alignas(64) std::atomic<int> round_{0};
  std::atomic<int> busy_{0};
  std::atomic<bool> stopping_{false};
  std::vector<std::thread> threads_;
};

}  // namespace orca5
