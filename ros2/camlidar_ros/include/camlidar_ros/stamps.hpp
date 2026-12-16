// Small helpers shared by the components.
#pragma once

#include <builtin_interfaces/msg/time.hpp>

#include <cstdint>
#include <deque>
#include <optional>

namespace camlidar_ros {

inline int64_t to_ns(const builtin_interfaces::msg::Time& t) {
  return static_cast<int64_t>(t.sec) * 1000000000LL + static_cast<int64_t>(t.nanosec);
}

// The last `capacity` messages of one topic, looked up by their header stamp.
template <typename Msg>
class StampBuffer {
 public:
  explicit StampBuffer(size_t capacity) : capacity_(capacity) {}

  void push(typename Msg::ConstSharedPtr msg) {
    items_.push_back(std::move(msg));
    if (items_.size() > capacity_) items_.pop_front();
  }

  // Newest message with stamp <= t and no older than max_age_ns. Causal: never looks ahead.
  typename Msg::ConstSharedPtr latest_at(int64_t t, int64_t max_age_ns) const {
    typename Msg::ConstSharedPtr best;
    int64_t best_t = 0;
    for (const auto& m : items_) {
      const int64_t s = to_ns(m->header.stamp);
      if (s <= t && t - s <= max_age_ns && (!best || s > best_t)) {
        best = m;
        best_t = s;
      }
    }
    return best;
  }

  typename Msg::ConstSharedPtr exact(int64_t t) const { return latest_at(t, 0); }

 private:
  size_t capacity_;
  std::deque<typename Msg::ConstSharedPtr> items_;
};

}  // namespace camlidar_ros
