// Bird's-eye-view tracking with the same C++ core the Python package uses.

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <vision_msgs/msg/detection3_d_array.hpp>

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "camlidar_ros/stamps.hpp"
#include "tracker_core.hpp"

namespace camlidar_ros {

class TrackerComponent : public rclcpp::Node {
 public:
  explicit TrackerComponent(const rclcpp::NodeOptions& options) : Node("tracker", options) {
    const double gate = declare_parameter<double>("gate", 9.21);
    const int max_age = static_cast<int>(declare_parameter<int>("max_age", 5));
    const int min_hits = static_cast<int>(declare_parameter<int>("min_hits", 3));
    const double accel_std = declare_parameter<double>("accel_std", 1.0);
    const double meas_std = declare_parameter<double>("meas_std", 0.25);
    const double init_vel_std = declare_parameter<double>("init_vel_std", 1.5);
    tracker_ = std::make_unique<camlidar::BevTracker>(0.1, gate, max_age, min_hits, accel_std,
                                                      meas_std, init_vel_std);
    const auto qos = rclcpp::QoS(2000).reliable();
    pub_ = create_publisher<vision_msgs::msg::Detection3DArray>("tracks", qos);
    sub_ = create_subscription<vision_msgs::msg::Detection3DArray>(
        "detections_3d", qos,
        [this](vision_msgs::msg::Detection3DArray::ConstSharedPtr m) { update(*m); });
  }

 private:
  void update(const vision_msgs::msg::Detection3DArray& msg) {
    const int64_t t = to_ns(msg.header.stamp);
    double dt = last_t_ ? static_cast<double>(t - last_t_) * 1e-9 : 0.0;
    if (dt < 0.0 || dt > 1.0) {  // a different recording: start over
      tracker_->reset();
      dt = 0.0;
    }
    last_t_ = t;

    std::vector<std::array<double, 2>> z;
    for (const auto& d : msg.detections)
      z.push_back({d.bbox.center.position.x, d.bbox.center.position.y});

    auto out = std::make_unique<vision_msgs::msg::Detection3DArray>();
    out->header = msg.header;
    for (const auto& row : tracker_->update(z, dt)) {
      vision_msgs::msg::Detection3D track;
      track.header = msg.header;
      track.id = std::to_string(static_cast<int>(row[0]));
      track.bbox.center.position.x = row[1];
      track.bbox.center.position.y = row[2];
      track.bbox.center.orientation.w = 1.0;
      out->detections.push_back(track);
    }
    pub_->publish(std::move(out));
  }

  std::unique_ptr<camlidar::BevTracker> tracker_;
  int64_t last_t_ = 0;
  rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr pub_;
  rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr sub_;
};

}  // namespace camlidar_ros

RCLCPP_COMPONENTS_REGISTER_NODE(camlidar_ros::TrackerComponent)
