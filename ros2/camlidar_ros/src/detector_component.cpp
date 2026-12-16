// YOLOv8 pedestrian detector on ONNX Runtime (CPU). On a Jetson this is the node whose session
// would move to TensorRT; that has not been done or measured.

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include <onnxruntime_cxx_api.h>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace camlidar_ros {

class DetectorComponent : public rclcpp::Node {
 public:
  explicit DetectorComponent(const rclcpp::NodeOptions& options)
      : Node("detector", options), env_(ORT_LOGGING_LEVEL_WARNING, "camlidar") {
    const auto model = declare_parameter<std::string>("model", "");
    conf_ = declare_parameter<double>("conf", 0.25);
    iou_ = declare_parameter<double>("iou", 0.5);
    imgsz_ = static_cast<int>(declare_parameter<int>("imgsz", 640));
    log_pointers_ = declare_parameter<int>("log_pointers", 3);
    if (model.empty()) throw std::runtime_error("parameter 'model' (ONNX file) is required");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(static_cast<int>(declare_parameter<int>("threads", 4)));
    session_ = std::make_unique<Ort::Session>(env_, model.c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;
    input_name_ = session_->GetInputNameAllocated(0, alloc).get();
    output_name_ = session_->GetOutputNameAllocated(0, alloc).get();

    pub_ = create_publisher<vision_msgs::msg::Detection2DArray>("detections",
                                                                rclcpp::QoS(500).reliable());
    sub_ = create_subscription<sensor_msgs::msg::Image>(
        "camera/image", rclcpp::QoS(100).reliable(),
        [this](sensor_msgs::msg::Image::UniquePtr msg) { detect(*msg); });
  }

 private:
  void detect(sensor_msgs::msg::Image& msg) {
    if (log_pointers_ > 0) {
      --log_pointers_;
      RCLCPP_INFO(get_logger(), "received image buffer %p",
                  static_cast<const void*>(msg.data.data()));
    }
    const cv::Mat bgr(static_cast<int>(msg.height), static_cast<int>(msg.width), CV_8UC3,
                      msg.data.data(), msg.step);

    const double scale = std::min(static_cast<double>(imgsz_) / bgr.rows,
                                  static_cast<double>(imgsz_) / bgr.cols);
    const int nw = cvRound(bgr.cols * scale), nh = cvRound(bgr.rows * scale);
    const int left = (imgsz_ - nw) / 2, top = (imgsz_ - nh) / 2;
    cv::Mat canvas(imgsz_, imgsz_, CV_8UC3, cv::Scalar(114, 114, 114));
    cv::Mat roi = canvas(cv::Rect(left, top, nw, nh));
    cv::resize(bgr, roi, roi.size(), 0, 0, cv::INTER_LINEAR);
    cv::Mat blob = cv::dnn::blobFromImage(canvas, 1.0 / 255.0, cv::Size(), cv::Scalar(), true);

    const std::array<int64_t, 4> shape{1, 3, imgsz_, imgsz_};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(
        mem, blob.ptr<float>(), blob.total(), shape.data(), shape.size());
    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);

    // Output is (1, 4 + classes, anchors); row 4 is class 0 (person / pedestrian).
    const auto dims = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    const size_t n = static_cast<size_t>(dims[2]);
    const float* p = outputs[0].GetTensorData<float>();
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;
    for (size_t i = 0; i < n; ++i) {
      const float score = p[4 * n + i];
      if (score < conf_) continue;
      const double cx = p[i], cy = p[n + i], w = p[2 * n + i], h = p[3 * n + i];
      const double x1 = std::clamp((cx - w / 2 - left) / scale, 0.0, double(bgr.cols));
      const double y1 = std::clamp((cy - h / 2 - top) / scale, 0.0, double(bgr.rows));
      const double x2 = std::clamp((cx + w / 2 - left) / scale, 0.0, double(bgr.cols));
      const double y2 = std::clamp((cy + h / 2 - top) / scale, 0.0, double(bgr.rows));
      boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
      scores.push_back(score);
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, static_cast<float>(conf_), static_cast<float>(iou_), keep);

    auto out = std::make_unique<vision_msgs::msg::Detection2DArray>();
    out->header = msg.header;
    for (const int i : keep) {
      vision_msgs::msg::Detection2D det;
      det.header = msg.header;
      det.bbox.center.position.x = boxes[i].x + boxes[i].width / 2;
      det.bbox.center.position.y = boxes[i].y + boxes[i].height / 2;
      det.bbox.size_x = boxes[i].width;
      det.bbox.size_y = boxes[i].height;
      vision_msgs::msg::ObjectHypothesisWithPose hyp;
      hyp.hypothesis.class_id = "pedestrian";
      hyp.hypothesis.score = scores[i];
      det.results.push_back(hyp);
      out->detections.push_back(det);
    }
    pub_->publish(std::move(out));
  }

  Ort::Env env_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_, output_name_;
  double conf_ = 0.25, iou_ = 0.5;
  int imgsz_ = 640;
  int log_pointers_ = 0;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
};

}  // namespace camlidar_ros

RCLCPP_COMPONENTS_REGISTER_NODE(camlidar_ros::DetectorComponent)
