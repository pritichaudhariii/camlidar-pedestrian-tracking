// JPEG -> BGR image. The decoded buffer is published as a unique_ptr so that, inside one
// component container with intra-process communication, the detector receives the same memory.

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <opencv2/imgcodecs.hpp>

#include <cstring>
#include <memory>

namespace camlidar_ros {

class DecoderComponent : public rclcpp::Node {
 public:
  explicit DecoderComponent(const rclcpp::NodeOptions& options) : Node("decoder", options) {
    log_pointers_ = declare_parameter<int>("log_pointers", 3);
    pub_ = create_publisher<sensor_msgs::msg::Image>("camera/image", rclcpp::QoS(100).reliable());
    sub_ = create_subscription<sensor_msgs::msg::CompressedImage>(
        "camera/image/compressed", rclcpp::QoS(500).reliable(),
        [this](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) { decode(*msg); });
  }

 private:
  void decode(const sensor_msgs::msg::CompressedImage& msg) {
    const cv::Mat raw(1, static_cast<int>(msg.data.size()), CV_8UC1,
                      const_cast<uint8_t*>(msg.data.data()));
    const cv::Mat bgr = cv::imdecode(raw, cv::IMREAD_COLOR);
    if (bgr.empty()) {
      RCLCPP_WARN(get_logger(), "could not decode an image");
      return;
    }
    auto out = std::make_unique<sensor_msgs::msg::Image>();
    out->header = msg.header;
    out->height = static_cast<uint32_t>(bgr.rows);
    out->width = static_cast<uint32_t>(bgr.cols);
    out->encoding = "bgr8";
    out->step = static_cast<uint32_t>(bgr.cols * 3);
    out->data.resize(static_cast<size_t>(out->step) * out->height);
    std::memcpy(out->data.data(), bgr.data, out->data.size());
    if (log_pointers_ > 0) {
      --log_pointers_;
      RCLCPP_INFO(get_logger(), "published image buffer %p",
                  static_cast<const void*>(out->data.data()));
    }
    pub_->publish(std::move(out));
  }

  int log_pointers_ = 0;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr sub_;
};

}  // namespace camlidar_ros

RCLCPP_COMPONENTS_REGISTER_NODE(camlidar_ros::DecoderComponent)
