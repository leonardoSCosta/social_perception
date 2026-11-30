#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cv_bridge/cv_bridge.h"
#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "diagnostic_msgs/msg/key_value.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "hri_msgs/msg/ids_list.hpp"
#include "hri_msgs/msg/normalized_region_of_interest2_d.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "social_perception/math_utils.hpp"
#include "social_perception/yolo_body_detector.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_eigen/tf2_eigen.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"

namespace social_perception
{

class BodyDetector2DNode : public rclcpp::Node
{
public:
  BodyDetector2DNode()
  : Node("body_detector_2d_node")
  {
    image_topic_ = this->declare_parameter<std::string>(
      "image_topic", "/camera_rgb_top/image_raw");
    camera_info_topic_ = this->declare_parameter<std::string>(
      "camera_info_topic", "/camera_rgb_top/camera_info");
    target_frame_ = this->declare_parameter<std::string>("target_frame", "odom");
    ground_frame_ = this->declare_parameter<std::string>("ground_frame", "base_footprint");
    target_fps_ = std::max(1.0, this->declare_parameter<double>("target_fps", 10.0));
    publish_body_tf_ = this->declare_parameter<bool>("publish_body_tf", true);

    YoloBodyDetectorConfig cfg;
    cfg.onnx_model_path = this->declare_parameter<std::string>("onnx_model_path", "");
    cfg.input_width = this->declare_parameter<int>("input_width", 320);
    cfg.input_height = this->declare_parameter<int>("input_height", 320);
    cfg.conf_threshold = static_cast<float>(this->declare_parameter<double>("conf_threshold", 0.40));
    cfg.nms_threshold = static_cast<float>(this->declare_parameter<double>("nms_threshold", 0.45));
    cfg.nominal_person_height_m = this->declare_parameter<double>("nominal_person_height_m", 1.68);
    cfg.max_detection_range_m = this->declare_parameter<double>("max_detection_range_m", 10.0);
    cfg.bottom_border_margin_px = this->declare_parameter<int>("bottom_border_margin_px", 12);
    cfg.iou_match_threshold =
      static_cast<float>(this->declare_parameter<double>("iou_match_threshold", 0.25));
    cfg.max_missed_frames = this->declare_parameter<int>("max_missed_frames", 5);

    detector_.setConfig(cfg);
    if (!detector_.isModelLoaded()) {
      RCLCPP_WARN(
        this->get_logger(),
        "BodyDetector2DNode started in standby: ONNX model '%s' not found or not set. "
        "Use scripts/export_models.py to export yolov8n.onnx (opset 12) for CPU inference.",
        cfg.onnx_model_path.c_str());
    } else {
      RCLCPP_INFO(
        this->get_logger(),
        "Loaded ONNX body model '%s' (%dx%d @ %.1f Hz target)",
        cfg.onnx_model_path.c_str(), cfg.input_width, cfg.input_height, target_fps_);
    }

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    tracked_ids_pub_ = this->create_publisher<hri_msgs::msg::IdsList>("/humans/bodies/tracked", 10);
    diag_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 5);

    cam_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
      camera_info_topic_, rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(info_mutex_);
        if (msg->k[0] > 1.0 && msg->k[4] > 1.0) {
          intrinsics_.fx = msg->k[0];
          intrinsics_.fy = msg->k[4];
          intrinsics_.cx = msg->k[2];
          intrinsics_.cy = msg->k[5];
          intrinsics_.width = static_cast<int>(msg->width);
          intrinsics_.height = static_cast<int>(msg->height);
          has_intrinsics_ = true;
        }
      });

    image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
      image_topic_, rclcpp::SensorDataQoS(),
      std::bind(&BodyDetector2DNode::onImage, this, std::placeholders::_1));
  }

private:
  void onImage(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (!detector_.isModelLoaded()) {
      return;
    }

    const rclcpp::Time now_stamp = this->now();
    const double min_period = 1.0 / target_fps_;
    if (last_process_time_.nanoseconds() > 0 &&
        (now_stamp - last_process_time_).seconds() < min_period * 0.92)
    {
      return;
    }
    last_process_time_ = now_stamp;

    const auto t0 = std::chrono::steady_clock::now();

    CameraIntrinsics K;
    {
      std::lock_guard<std::mutex> lock(info_mutex_);
      K = intrinsics_;
      if (!has_intrinsics_) {
        K.width = static_cast<int>(msg->width);
        K.height = static_cast<int>(msg->height);
        K.cx = 0.5 * K.width;
        K.cy = 0.5 * K.height;
      }
    }

    cv_bridge::CvImageConstPtr cv_ptr;
    try {
      cv_ptr = cv_bridge::toCvShare(msg, "bgr8");
    } catch (const cv_bridge::Exception & ex) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 5000, "cv_bridge error: %s", ex.what());
      return;
    }

    Eigen::Isometry3d optical_to_target = Eigen::Isometry3d::Identity();
    double ground_z_in_target = 0.0;
    bool has_tf = false;

    const std::string opt_frame =
      msg->header.frame_id.empty() ? "camera_rgb_top_optical_frame" : msg->header.frame_id;
    try {
      const auto tf_opt = tf_buffer_->lookupTransform(
        target_frame_, opt_frame, tf2::TimePointZero, tf2::durationFromSec(0.05));
      optical_to_target = tf2::transformToEigen(tf_opt);

      if (target_frame_ != ground_frame_) {
        const auto tf_gnd = tf_buffer_->lookupTransform(
          target_frame_, ground_frame_, tf2::TimePointZero, tf2::durationFromSec(0.05));
        ground_z_in_target = tf_gnd.transform.translation.z;
      }
      has_tf = optical_to_target.matrix().allFinite() && std::isfinite(ground_z_in_target);
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 3000,
        "TF lookup failed for %s -> %s: %s", opt_frame.c_str(), target_frame_.c_str(), ex.what());
    }

    if (!has_tf) {
      // Nominal 1.50m optical mount fallback so 2D ROIs still publish cleanly
      optical_to_target = Eigen::Isometry3d::Identity();
      optical_to_target.translate(Eigen::Vector3d(0.08, 0.0, 1.50));
      Eigen::Matrix3d R_opt;
      R_opt << 0.0,  0.0, 1.0,
              -1.0,  0.0, 0.0,
               0.0, -1.0, 0.0;
      optical_to_target.rotate(R_opt);
    }

    const auto detections =
      detector_.detect(cv_ptr->image, K, optical_to_target, ground_z_in_target);

    hri_msgs::msg::IdsList ids_msg;
    ids_msg.header.stamp = msg->header.stamp;
    ids_msg.header.frame_id = opt_frame;

    std::unordered_set<std::string> active_ids;
    std::vector<geometry_msgs::msg::TransformStamped> tfs_to_send;

    for (const auto & det : detections) {
      ids_msg.ids.push_back(det.body_id);
      active_ids.insert(det.body_id);

      auto it = roi_pubs_.find(det.body_id);
      if (it == roi_pubs_.end()) {
        const std::string topic = "/humans/bodies/" + det.body_id + "/roi";
        it = roi_pubs_.emplace(
          det.body_id,
          this->create_publisher<hri_msgs::msg::NormalizedRegionOfInterest2D>(topic, 5)).first;
      }

      hri_msgs::msg::NormalizedRegionOfInterest2D roi_msg;
      roi_msg.header = msg->header;
      roi_msg.xmin = det.roi_normalized.x;
      roi_msg.ymin = det.roi_normalized.y;
      roi_msg.xmax = std::min(1.0f, det.roi_normalized.x + det.roi_normalized.width);
      roi_msg.ymax = std::min(1.0f, det.roi_normalized.y + det.roi_normalized.height);
      roi_msg.c = det.confidence;
      it->second->publish(roi_msg);

      if (publish_body_tf_ && has_tf && det.position_target.has_value()) {
        geometry_msgs::msg::TransformStamped tf_body;
        tf_body.header.stamp = msg->header.stamp;
        tf_body.header.frame_id = target_frame_;
        tf_body.child_frame_id = "body_" + det.body_id;
        tf_body.transform.translation.x = det.position_target->x();
        tf_body.transform.translation.y = det.position_target->y();
        tf_body.transform.translation.z = det.position_target->z();
        tf2::Quaternion q;
        // Face roughly back toward camera by default when only 2D bbox is known
        q.setRPY(0.0, 0.0, normalizeAngle(det.bearing_rad + M_PI));
        tf_body.transform.rotation = tf2::toMsg(q);
        tfs_to_send.push_back(tf_body);
      }
    }

    // Prune stale per-body ROI publishers so memory never grows unbounded
    for (auto it = roi_pubs_.begin(); it != roi_pubs_.end(); ) {
      if (active_ids.find(it->first) == active_ids.end()) {
        it = roi_pubs_.erase(it);
      } else {
        ++it;
      }
    }

    tracked_ids_pub_->publish(ids_msg);
    if (!tfs_to_send.empty()) {
      tf_broadcaster_->sendTransform(tfs_to_send);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    publishDiagnostics(ms, detections.size());
  }

  void publishDiagnostics(double compute_ms, size_t count)
  {
    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = this->now();
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = "social_perception: body_detector_2d";
    st.level = (compute_ms < 85.0)
                 ? diagnostic_msgs::msg::DiagnosticStatus::OK
                 : diagnostic_msgs::msg::DiagnosticStatus::WARN;
    st.message = "OpenCV DNN CPU body detector (REP-155)";
    diagnostic_msgs::msg::KeyValue kv1, kv2;
    kv1.key = "inference_time_ms";
    kv1.value = std::to_string(compute_ms);
    kv2.key = "num_bodies";
    kv2.value = std::to_string(count);
    st.values = {kv1, kv2};
    arr.status.push_back(st);
    diag_pub_->publish(arr);
  }

  std::string image_topic_;
  std::string camera_info_topic_;
  std::string target_frame_;
  std::string ground_frame_;
  double target_fps_ = 10.0;
  bool publish_body_tf_ = true;

  YoloBodyDetector detector_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

  std::mutex info_mutex_;
  CameraIntrinsics intrinsics_;
  bool has_intrinsics_ = false;
  rclcpp::Time last_process_time_{0, 0, RCL_ROS_TIME};

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Publisher<hri_msgs::msg::IdsList>::SharedPtr tracked_ids_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
  std::unordered_map<
    std::string,
    rclcpp::Publisher<hri_msgs::msg::NormalizedRegionOfInterest2D>::SharedPtr> roi_pubs_;
};

}  // namespace social_perception

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<social_perception::BodyDetector2DNode>());
  rclcpp::shutdown();
  return 0;
}

