// Publish a 1600x900 BGR image (4.3 MB) from one node to another in the same process, with and
// without intra-process communication. Prints latency and whether the subscriber saw the very
// same buffer the publisher filled. Exit status is 1 if intra-process did not avoid the copy.

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

struct Result {
  double median_ms;
  double p95_ms;
  int same_buffer;
  int received;
};

Result run(bool intra_process, int count) {
  using Image = sensor_msgs::msg::Image;
  const auto options = rclcpp::NodeOptions().use_intra_process_comms(intra_process);
  auto source = std::make_shared<rclcpp::Node>("bench_source", options);
  auto sink = std::make_shared<rclcpp::Node>("bench_sink", options);
  auto pub = source->create_publisher<Image>("bench_image", rclcpp::QoS(10).reliable());

  const uint8_t* sent = nullptr;
  std::chrono::steady_clock::time_point t0;
  std::vector<double> latency;
  int same = 0;
  bool got = false;
  auto sub = sink->create_subscription<Image>(
      "bench_image", rclcpp::QoS(10).reliable(), [&](Image::UniquePtr msg) {
        latency.push_back(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count());
        same += msg->data.data() == sent;
        got = true;
      });

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(source);
  exec.add_node(sink);
  const auto discovery_end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (std::chrono::steady_clock::now() < discovery_end)
    exec.spin_some(std::chrono::milliseconds(50));

  for (int i = 0; i < count && rclcpp::ok(); ++i) {
    auto msg = std::make_unique<Image>();
    msg->height = 900;
    msg->width = 1600;
    msg->encoding = "bgr8";
    msg->step = 1600 * 3;
    msg->data.assign(static_cast<size_t>(msg->step) * msg->height, static_cast<uint8_t>(i));
    sent = msg->data.data();
    got = false;
    t0 = std::chrono::steady_clock::now();
    pub->publish(std::move(msg));
    const auto deadline = t0 + std::chrono::seconds(1);
    while (!got && std::chrono::steady_clock::now() < deadline)
      exec.spin_once(std::chrono::milliseconds(10));
  }
  std::sort(latency.begin(), latency.end());
  if (latency.empty()) return {0, 0, 0, 0};
  return {latency[latency.size() / 2], latency[latency.size() * 95 / 100], same,
          static_cast<int>(latency.size())};
}

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  const int count = 200;
  const Result copy = run(false, count);
  const Result zero = run(true, count);
  std::printf("{\"messages\": %d,\n", count);
  std::printf(" \"inter_process\": {\"median_ms\": %.3f, \"p95_ms\": %.3f, \"same_buffer\": %d, "
              "\"received\": %d},\n",
              copy.median_ms, copy.p95_ms, copy.same_buffer, copy.received);
  std::printf(" \"intra_process\": {\"median_ms\": %.3f, \"p95_ms\": %.3f, \"same_buffer\": %d, "
              "\"received\": %d}}\n",
              zero.median_ms, zero.p95_ms, zero.same_buffer, zero.received);
  rclcpp::shutdown();
  return zero.received > 0 && zero.same_buffer == zero.received ? 0 : 1;
}
