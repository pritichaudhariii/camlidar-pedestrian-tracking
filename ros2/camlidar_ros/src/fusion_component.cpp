// Camera-lidar fusion, same method as src/camlidar/fusion.py ("nearest depth cluster").
//
// Sensor poses arrive as PoseStamped (sensor -> map) with the capture time of each image and sweep,
// so a sweep taken a few milliseconds before an image is carried through the map frame into that
// image: ego motion between the two is compensated. Only past sweeps are used.

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>
#include <vision_msgs/msg/detection3_d_array.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <vector>

#include "camlidar_ros/stamps.hpp"

namespace camlidar_ros {

using geometry_msgs::msg::PoseStamped;
using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::PointCloud2;

struct Rigid {
  std::array<double, 9> r;  // row major, sensor -> map
  std::array<double, 3> t;
};

inline Rigid to_rigid(const geometry_msgs::msg::Pose& p) {
  const auto& q = p.orientation;
  const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  const double w = q.w / n, x = q.x / n, y = q.y / n, z = q.z / n;
  return {{1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
           2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
           2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)},
          {p.position.x, p.position.y, p.position.z}};
}

class FusionComponent : public rclcpp::Node {
 public:
  explicit FusionComponent(const rclcpp::NodeOptions& options) : Node("fusion", options) {
    box_shrink_ = declare_parameter<double>("box_shrink", 0.8);
    ground_clearance_ = declare_parameter<double>("ground_clearance", 0.25);
    cluster_gap_ = declare_parameter<double>("cluster_gap", 0.6);
    min_points_ = static_cast<size_t>(declare_parameter<int>("min_points", 3));
    max_range_ = declare_parameter<double>("max_range", 45.0);

    const auto qos = rclcpp::QoS(2000).reliable();
    pub_ = create_publisher<vision_msgs::msg::Detection3DArray>("detections_3d", qos);
    cloud_sub_ = create_subscription<PointCloud2>(
        "lidar/points", qos, [this](PointCloud2::ConstSharedPtr m) {
          newest_cloud_ = to_ns(m->header.stamp);
          clouds_.push(m);
          drain();
        });
    lidar_pose_sub_ = create_subscription<PoseStamped>(
        "lidar/pose", qos, [this](PoseStamped::ConstSharedPtr m) { lidar_poses_.push(m); });
    camera_pose_sub_ = create_subscription<PoseStamped>(
        "camera/pose", qos, [this](PoseStamped::ConstSharedPtr m) { camera_poses_.push(m); });
    info_sub_ = create_subscription<CameraInfo>(
        "camera/info", qos, [this](CameraInfo::ConstSharedPtr m) { info_ = m; });
    det_sub_ = create_subscription<vision_msgs::msg::Detection2DArray>(
        "detections", qos,
        [this](vision_msgs::msg::Detection2DArray::ConstSharedPtr m) {
          pending_.push_back({m, Clock::now()});
          drain();
        });
    timer_ = create_wall_timer(std::chrono::milliseconds(200), [this] { drain(); });
  }

 private:
  struct Projected {
    double u, v, depth;
    std::array<double, 3> map;
  };

  using Clock = std::chrono::steady_clock;
  static constexpr int64_t kMaxSweepAge = 200000000LL;  // ns
  struct Pending {
    vision_msgs::msg::Detection2DArray::ConstSharedPtr dets;
    Clock::time_point since;
  };

  // Callbacks of different topics can run in any order, so an image's boxes wait until a sweep at
  // or after the image has arrived: only then is "the latest sweep before the image" final. At the
  // end of a recording no such sweep comes, so after a second the boxes are fused with what exists.
  void drain() {
    while (!pending_.empty()) {
      const auto& next = pending_.front();
      const int64_t t = to_ns(next.dets->header.stamp);
      const auto cloud = clouds_.latest_at(t, kMaxSweepAge);
      const bool complete = info_ && camera_poses_.exact(t) && newest_cloud_ >= t &&
                            (!cloud || lidar_poses_.exact(to_ns(cloud->header.stamp)));
      if (!complete && Clock::now() - next.since < std::chrono::seconds(1)) return;
      fuse(*next.dets);
      pending_.pop_front();
    }
  }

  void fuse(const vision_msgs::msg::Detection2DArray& dets) {
    const int64_t t = to_ns(dets.header.stamp);
    const auto camera_pose = camera_poses_.exact(t);
    const auto cloud = clouds_.latest_at(t, kMaxSweepAge);
    const auto lidar_pose = cloud ? lidar_poses_.exact(to_ns(cloud->header.stamp)) : nullptr;

    auto out = std::make_unique<vision_msgs::msg::Detection3DArray>();
    out->header = dets.header;
    out->header.frame_id = "map";
    if (!info_ || !camera_pose || !lidar_pose) {
      RCLCPP_WARN(get_logger(), "missing calibration, pose or sweep for an image; frame skipped");
      pub_->publish(std::move(out));
      return;
    }

    const Rigid lidar = to_rigid(lidar_pose->pose);
    const Rigid camera = to_rigid(camera_pose->pose);
    const double fx = info_->k[0], cx = info_->k[2], fy = info_->k[4], cy = info_->k[5];

    std::vector<Projected> pts;
    sensor_msgs::PointCloud2ConstIterator<float> x(*cloud, "x"), y(*cloud, "y"), z(*cloud, "z");
    for (; x != x.end(); ++x, ++y, ++z) {
      const double p[3] = {*x, *y, *z};
      std::array<double, 3> m{};
      for (int i = 0; i < 3; ++i)
        m[i] = lidar.r[3 * i] * p[0] + lidar.r[3 * i + 1] * p[1] + lidar.r[3 * i + 2] * p[2] +
               lidar.t[i];
      if (m[2] <= ground_clearance_) continue;  // the map's ground plane is z = 0
      const double d[3] = {m[0] - camera.t[0], m[1] - camera.t[1], m[2] - camera.t[2]};
      double c[3];
      for (int i = 0; i < 3; ++i)  // transpose of sensor -> map
        c[i] = camera.r[i] * d[0] + camera.r[3 + i] * d[1] + camera.r[6 + i] * d[2];
      if (c[2] <= 1.0 || c[2] > max_range_) continue;
      pts.push_back({fx * c[0] / c[2] + cx, fy * c[1] / c[2] + cy, c[2], m});
    }
    std::sort(pts.begin(), pts.end(),
              [](const Projected& a, const Projected& b) { return a.depth < b.depth; });

    for (const auto& det : dets.detections) {
      const double bx = det.bbox.center.position.x, by = det.bbox.center.position.y;
      const double hw = det.bbox.size_x * box_shrink_ / 2, hh = det.bbox.size_y * box_shrink_ / 2;
      std::vector<const Projected*> inside;  // already sorted by depth
      for (const auto& p : pts)
        if (std::abs(p.u - bx) <= hw && std::abs(p.v - by) <= hh) inside.push_back(&p);

      size_t begin = 0, end = 0;
      bool found = false;
      for (size_t i = 1; i <= inside.size() && !found; ++i) {
        if (i == inside.size() || inside[i]->depth - inside[i - 1]->depth > cluster_gap_) {
          if (i - begin >= min_points_) {
            end = i;
            found = true;
          } else {
            begin = i;
          }
        }
      }
      if (!found) continue;

      vision_msgs::msg::Detection3D d3;
      d3.header = out->header;
      std::array<double, 3> median{};
      for (int axis = 0; axis < 3; ++axis) {
        std::vector<double> v;
        for (size_t i = begin; i < end; ++i) v.push_back(inside[i]->map[axis]);
        std::sort(v.begin(), v.end());
        const size_t k = v.size();
        median[axis] = k % 2 ? v[k / 2] : (v[k / 2 - 1] + v[k / 2]) / 2;
      }
      d3.bbox.center.position.x = median[0];
      d3.bbox.center.position.y = median[1];
      d3.bbox.center.position.z = median[2];
      d3.bbox.center.orientation.w = 1.0;
      d3.results = det.results;
      out->detections.push_back(d3);
    }
    pub_->publish(std::move(out));
  }

  double box_shrink_, ground_clearance_, cluster_gap_, max_range_;
  size_t min_points_;
  // Sweeps are kept long enough for a slow detector: an image is fused with the sweep that was
  // current when it was taken, however late its boxes arrive.
  StampBuffer<PointCloud2> clouds_{600};
  StampBuffer<PoseStamped> lidar_poses_{2000};
  StampBuffer<PoseStamped> camera_poses_{2000};
  CameraInfo::ConstSharedPtr info_;
  std::deque<Pending> pending_;
  int64_t newest_cloud_ = 0;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<vision_msgs::msg::Detection3DArray>::SharedPtr pub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Subscription<PoseStamped>::SharedPtr lidar_pose_sub_, camera_pose_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr det_sub_;
};

}  // namespace camlidar_ros

RCLCPP_COMPONENTS_REGISTER_NODE(camlidar_ros::FusionComponent)
