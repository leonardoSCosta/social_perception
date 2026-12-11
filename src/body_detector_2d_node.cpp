#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "cv_bridge/cv_bridge.h"
#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "diagnostic_msgs/msg/key_value.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "hri_msgs/msg/ids_list.hpp"
#include "hri_msgs/msg/normalized_region_of_interest2_d.hpp"
#include "opencv2/imgproc.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "social_perception/math_utils.hpp"
#include "social_perception/param_utils.hpp"
#include "social_perception/yolo_body_detector.hpp"
#include "tf2_eigen/tf2_eigen.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker_array.hpp"

namespace social_perception
{

class BodyDetector2DNode : public rclcpp::Node
{
public:
  BodyDetector2DNode()
  : Node("body_detector_2d_node")
  {
    image_topic_ = declareStringParam(
      this, "image_topic", "/camera_rgb_top/image_raw",
      "Topico sensor_msgs/Image da camera RGB superior (~1.50m de altura).", "", true);
    camera_info_topic_ = declareStringParam(
      this, "camera_info_topic", "/camera_rgb_top/camera_info",
      "Topico sensor_msgs/CameraInfo com a matriz intrinseca pinhole K (fx, fy, cx, cy).",
      "", true);
    target_frame_ = declareStringParam(
      this, "target_frame", "odom",
      "Frame fixo de referencia onde os frames TF body_<id> e marcadores 3D sao publicados.",
      "", true);
    ground_frame_ = declareStringParam(
      this, "ground_frame", "base_footprint",
      "Frame que define a cota z do plano do solo (z_ground) para intersecao raio-plano.",
      "", true);
    target_fps_ = std::max(
      1.0,
      declareDoubleParam(
        this, "target_fps", 10.0,
        "Taxa maxima de inferencia em CPU (Hz); quadros excedentes sao descartados antes da CNN.",
        1.0, 30.0));
    publish_body_tf_ = declareBoolParam(
      this, "publish_body_tf", true,
      "Publica frames TF REP-155 'body_<id>' projetados em 3D para consumo via libhri.");
    publish_debug_image_ = declareBoolParam(
      this, "publish_debug_image", true,
      "Publica imagem anotada com bounding boxes, IDs e distancia 3D em /social_perception/body_detections_image.");
    publish_debug_markers_ = declareBoolParam(
      this, "publish_debug_markers", true,
      "Publica raios opticos e cilindros 3D projetados no solo em /social_perception/body_markers.");

    YoloBodyDetectorConfig cfg;
    const std::string raw_model_path = declareStringParam(
      this, "onnx_model_path", "yolov8n.onnx",
      "Caminho absoluto ou relativo (em share/social_perception/models/) para o modelo ONNX YOLOv8n/YOLOv5n (opset=12, 320x320).");
    cfg.onnx_model_path = resolveModelPath(raw_model_path);
    cfg.input_width = declareIntParam(
      this, "input_width", 320,
      "Largura (px) do blob letterbox (alinhada automaticamente ao shape estatico do ONNX quando fixo).",
      160, 640, 32);
    cfg.input_height = declareIntParam(
      this, "input_height", 320,
      "Altura (px) do blob letterbox (alinhada automaticamente ao shape estatico do ONNX quando fixo).",
      160, 640, 32);
    cfg.ort_num_threads = declareIntParam(
      this, "ort_num_threads", 4,
      "Numero de threads intra-op de CPU usadas pelo ONNX Runtime C++.",
      1, 16, 1);
    cfg.conf_threshold = static_cast<float>(declareDoubleParam(
      this, "conf_threshold", 0.40,
      "Limiar minimo de confianca da classe 'person' (COCO id=0) antes do NMS.",
      0.10, 0.95));
    cfg.nms_threshold = static_cast<float>(declareDoubleParam(
      this, "nms_threshold", 0.45,
      "Limiar de IoU do Non-Maximum Suppression (NMS) para suprimir caixas sobrepostas.",
      0.10, 0.90));
    cfg.use_ground_plane_projection = declareBoolParam(
      this, "use_ground_plane_projection", false,
      "Ativa intersecao raio-solo [GROUND] para a distancia 3D (false usa PINHOLE-H + bearing horizontal imune a roll/pitch).");
    cfg.nominal_person_height_m = declareDoubleParam(
      this, "nominal_person_height_m", 1.68,
      "Altura humana nominal H_nom (m) usada no fallback pinhole (fy * H_nom / h_px) quando os pes saem pela borda inferior.",
      1.20, 2.10);
    cfg.max_detection_range_m = declareDoubleParam(
      this, "max_detection_range_m", 10.0,
      "Alcance horizontal maximo (m) permitido na projecao 3D raio-solo.",
      2.0, 25.0);
    cfg.bottom_border_margin_px = declareIntParam(
      this, "bottom_border_margin_px", 12,
      "Margem inferior da imagem (px) abaixo da qual os pes sao considerados truncados (ativa fallback por altura).",
      0, 80);
    cfg.iou_match_threshold = static_cast<float>(declareDoubleParam(
      this, "iou_match_threshold", 0.25,
      "IoU minimo entre frames consecutivos para manter o mesmo ID REP-155 (ex: b0001).",
      0.05, 0.85));
    cfg.max_missed_frames = declareIntParam(
      this, "max_missed_frames", 5,
      "Numero maximo de frames perdidos antes de reciclar um ID 2D interno.",
      1, 30);

    detector_.setConfig(cfg);
    if (!detector_.isModelLoaded()) {
      RCLCPP_WARN(
        this->get_logger(),
        "BodyDetector2DNode started in standby: ONNX model '%s' (resolved: '%s') could not be loaded: %s",
        raw_model_path.c_str(), cfg.onnx_model_path.c_str(), detector_.getLastError().c_str());
    } else {
      const int eff_w = detector_.getModelInputWidth();
      const int eff_h = detector_.getModelInputHeight();
      if (eff_w != cfg.input_width || eff_h != cfg.input_height) {
        RCLCPP_WARN(
          this->get_logger(),
          "ONNX model has fixed static input %dx%d (overriding configured %dx%d).",
          eff_w, eff_h, cfg.input_width, cfg.input_height);
      }
      RCLCPP_INFO(
        this->get_logger(),
        "Loaded ONNX body model '%s' via ONNX Runtime CPU (%dx%d, %d threads @ %.1f Hz target)",
        cfg.onnx_model_path.c_str(), eff_w, eff_h, cfg.ort_num_threads, target_fps_);
    }

    param_cb_handle_ = this->add_on_set_parameters_callback(
      std::bind(&BodyDetector2DNode::onParametersChanged, this, std::placeholders::_1));

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    tracked_ids_pub_ = this->create_publisher<hri_msgs::msg::IdsList>("/humans/bodies/tracked", 10);
    debug_img_pub_ = this->create_publisher<sensor_msgs::msg::Image>(
      "/social_perception/body_detections_image", 2);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
      "/social_perception/body_markers", 5);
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
  static std::string resolveModelPath(const std::string & raw_path)
  {
    if (raw_path.empty()) {
      return "";
    }
    const std::filesystem::path p(raw_path);
    if (p.is_absolute() || std::filesystem::exists(p)) {
      return raw_path;
    }
    try {
      const std::filesystem::path share_dir(
        ament_index_cpp::get_package_share_directory("social_perception"));
      const auto in_models = share_dir / "models" / p;
      if (std::filesystem::exists(in_models)) {
        return in_models.string();
      }
      const auto in_share = share_dir / p;
      if (std::filesystem::exists(in_share)) {
        return in_share.string();
      }
      return in_models.string();
    } catch (const std::exception &) {
      return raw_path;
    }
  }

  rcl_interfaces::msg::SetParametersResult onParametersChanged(
    const std::vector<rclcpp::Parameter> & params)
  {
    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;

    std::lock_guard<std::mutex> lock(detector_mutex_);
    YoloBodyDetectorConfig cfg = detector_.getConfig();

    for (const auto & p : params) {
      const auto & name = p.get_name();
      if (name == "target_fps") {
        target_fps_ = std::max(1.0, p.as_double());
      } else if (name == "publish_body_tf") {
        publish_body_tf_ = p.as_bool();
      } else if (name == "publish_debug_image") {
        publish_debug_image_ = p.as_bool();
      } else if (name == "publish_debug_markers") {
        publish_debug_markers_ = p.as_bool();
      } else if (name == "onnx_model_path") {
        cfg.onnx_model_path = resolveModelPath(p.as_string());
      } else if (name == "input_width") {
        cfg.input_width = static_cast<int>(p.as_int());
      } else if (name == "input_height") {
        cfg.input_height = static_cast<int>(p.as_int());
      } else if (name == "ort_num_threads") {
        cfg.ort_num_threads = static_cast<int>(p.as_int());
      } else if (name == "conf_threshold") {
        cfg.conf_threshold = static_cast<float>(p.as_double());
      } else if (name == "nms_threshold") {
        cfg.nms_threshold = static_cast<float>(p.as_double());
      } else if (name == "use_ground_plane_projection") {
        cfg.use_ground_plane_projection = p.as_bool();
      } else if (name == "nominal_person_height_m") {
        cfg.nominal_person_height_m = p.as_double();
      } else if (name == "max_detection_range_m") {
        cfg.max_detection_range_m = p.as_double();
      } else if (name == "bottom_border_margin_px") {
        cfg.bottom_border_margin_px = static_cast<int>(p.as_int());
      } else if (name == "iou_match_threshold") {
        cfg.iou_match_threshold = static_cast<float>(p.as_double());
      } else if (name == "max_missed_frames") {
        cfg.max_missed_frames = static_cast<int>(p.as_int());
      }
    }

    detector_.setConfig(cfg);
    return res;
  }

  void onImage(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    double fps = 10.0;
    bool pub_tf = true;
    bool pub_dbg_img = true;
    bool pub_dbg_mk = true;
    {
      std::lock_guard<std::mutex> lock(detector_mutex_);
      if (!detector_.isModelLoaded()) {
        return;
      }
      fps = target_fps_;
      pub_tf = publish_body_tf_;
      pub_dbg_img = publish_debug_image_;
      pub_dbg_mk = publish_debug_markers_;
    }

    const rclcpp::Time now_stamp = this->now();
    const double min_period = 1.0 / fps;
    if (last_process_time_.nanoseconds() > 0) {
      const double elapsed = (now_stamp - last_process_time_).seconds();
      if (elapsed >= 0.0 && elapsed < min_period * 0.92) {
        return;
      }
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
      optical_to_target = Eigen::Isometry3d::Identity();
      optical_to_target.translate(Eigen::Vector3d(0.08, 0.0, 1.50));
      Eigen::Matrix3d R_opt;
      R_opt << 0.0,  0.0, 1.0,
              -1.0,  0.0, 0.0,
               0.0, -1.0, 0.0;
      optical_to_target.rotate(R_opt);
    }

    std::vector<BodyDetection2D> detections;
    std::string infer_error;
    {
      std::lock_guard<std::mutex> lock(detector_mutex_);
      detections = detector_.detect(cv_ptr->image, K, optical_to_target, ground_z_in_target);
      infer_error = detector_.getLastError();
    }

    if (!infer_error.empty()) {
      RCLCPP_ERROR_THROTTLE(
        this->get_logger(), *this->get_clock(), 3000,
        "Body detector inference failed: %s", infer_error.c_str());
    }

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

      if (pub_tf && has_tf && det.position_target.has_value()) {
        geometry_msgs::msg::TransformStamped tf_body;
        tf_body.header.stamp = msg->header.stamp;
        tf_body.header.frame_id = target_frame_;
        tf_body.child_frame_id = "body_" + det.body_id;
        tf_body.transform.translation.x = det.position_target->x();
        tf_body.transform.translation.y = det.position_target->y();
        tf_body.transform.translation.z = det.position_target->z();
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, normalizeAngle(det.bearing_rad + M_PI));
        tf_body.transform.rotation = tf2::toMsg(q);
        tfs_to_send.push_back(tf_body);
      }
    }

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

    if (pub_dbg_img) {
      publishDebugImage(msg->header, cv_ptr->image, detections);
    }
    if (pub_dbg_mk && has_tf) {
      publishDebugMarkers(
        msg->header.stamp, optical_to_target.translation(), ground_z_in_target, detections);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    publishDiagnostics(ms, detections.size(), infer_error);
  }

  void publishDebugImage(
    const std_msgs::msg::Header & header,
    const cv::Mat & bgr,
    const std::vector<BodyDetection2D> & detections)
  {
    cv::Mat vis = bgr.clone();
    for (const auto & det : detections) {
      const cv::Scalar color =
        det.used_height_fallback ? cv::Scalar(0, 180, 255) : cv::Scalar(40, 230, 60);
      const cv::Rect rect(
        static_cast<int>(std::round(det.bbox_px.x)),
        static_cast<int>(std::round(det.bbox_px.y)),
        static_cast<int>(std::round(det.bbox_px.width)),
        static_cast<int>(std::round(det.bbox_px.height)));
      cv::rectangle(vis, rect, color, 2);

      const cv::Point foot_pt(
        rect.x + rect.width / 2, std::min(vis.rows - 2, rect.y + rect.height));
      cv::circle(vis, foot_pt, 5, cv::Scalar(0, 255, 255), -1);

      char label[96];
      if (det.position_target.has_value()) {
        std::snprintf(
          label, sizeof(label), "%s %.0f%% r=%.2fm %s",
          det.body_id.c_str(), det.confidence * 100.0f, det.estimated_range,
          det.used_height_fallback ? "[PINHOLE-H]" : "[GROUND]");
      } else {
        std::snprintf(
          label, sizeof(label), "%s %.0f%% [2D-ONLY]",
          det.body_id.c_str(), det.confidence * 100.0f);
      }

      int baseline = 0;
      const cv::Size tsize =
        cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.48, 1, &baseline);
      const int ty = std::max(tsize.height + 4, rect.y);
      cv::rectangle(
        vis,
        cv::Point(rect.x, ty - tsize.height - 4),
        cv::Point(rect.x + tsize.width + 6, ty + 2),
        color, cv::FILLED);
      cv::putText(
        vis, label, cv::Point(rect.x + 3, ty - 2),
        cv::FONT_HERSHEY_SIMPLEX, 0.48, cv::Scalar(15, 15, 15), 1, cv::LINE_AA);
    }

    cv_bridge::CvImage out_cv(header, "bgr8", vis);
    debug_img_pub_->publish(*out_cv.toImageMsg());
  }

  void publishDebugMarkers(
    const builtin_interfaces::msg::Time & stamp,
    const Eigen::Vector3d & cam_origin_target,
    double ground_z_target,
    const std::vector<BodyDetection2D> & detections)
  {
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker clear;
    clear.header.stamp = stamp;
    clear.header.frame_id = target_frame_;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(clear);

    double cone_range = 8.5;
    {
      std::lock_guard<std::mutex> lock(detector_mutex_);
      cone_range = std::clamp(detector_.getConfig().max_detection_range_m, 2.0, 12.0);
    }

    for (size_t i = 0; i < detections.size(); ++i) {
      const auto & det = detections[i];
      if (!det.position_target.has_value()) {
        continue;
      }

      // Angular bearing cone projected onto the floor plane (visual cue for LiDAR alignment)
      visualization_msgs::msg::Marker cone;
      cone.header.stamp = stamp;
      cone.header.frame_id = target_frame_;
      cone.ns = "body_bearing_cones";
      cone.id = static_cast<int>(i);
      cone.type = visualization_msgs::msg::Marker::LINE_LIST;
      cone.action = visualization_msgs::msg::Marker::ADD;
      cone.pose.orientation.w = 1.0;
      cone.scale.x = 0.025;
      cone.color.r = 0.0f;
      cone.color.g = 0.90f;
      cone.color.b = 1.0f;
      cone.color.a = 0.70f;
      cone.lifetime = rclcpp::Duration::from_seconds(0.30);

      const double b_left = det.bearing_rad + det.angular_half_width_rad;
      const double b_right = det.bearing_rad - det.angular_half_width_rad;
      geometry_msgs::msg::Point c0, c_left, c_right;
      c0.x = cam_origin_target.x();
      c0.y = cam_origin_target.y();
      c0.z = ground_z_target + 0.06;
      c_left.x = c0.x + cone_range * std::cos(b_left);
      c_left.y = c0.y + cone_range * std::sin(b_left);
      c_left.z = c0.z;
      c_right.x = c0.x + cone_range * std::cos(b_right);
      c_right.y = c0.y + cone_range * std::sin(b_right);
      c_right.z = c0.z;
      cone.points.push_back(c0);
      cone.points.push_back(c_left);
      cone.points.push_back(c0);
      cone.points.push_back(c_right);

      constexpr int kArcSteps = 10;
      for (int s = 0; s < kArcSteps; ++s) {
        const double a0 = b_right + (b_left - b_right) * (static_cast<double>(s) / kArcSteps);
        const double a1 = b_right + (b_left - b_right) * (static_cast<double>(s + 1) / kArcSteps);
        geometry_msgs::msg::Point pa, pb;
        pa.x = c0.x + cone_range * std::cos(a0);
        pa.y = c0.y + cone_range * std::sin(a0);
        pa.z = c0.z;
        pb.x = c0.x + cone_range * std::cos(a1);
        pb.y = c0.y + cone_range * std::sin(a1);
        pb.z = c0.z;
        cone.points.push_back(pa);
        cone.points.push_back(pb);
      }
      ma.markers.push_back(cone);

      visualization_msgs::msg::Marker cyl;
      cyl.header.stamp = stamp;
      cyl.header.frame_id = target_frame_;
      cyl.ns = "body_ground_projection";
      cyl.id = static_cast<int>(i);
      cyl.type = visualization_msgs::msg::Marker::CYLINDER;
      cyl.action = visualization_msgs::msg::Marker::ADD;
      cyl.pose.position.x = det.position_target->x();
      cyl.pose.position.y = det.position_target->y();
      cyl.pose.position.z = det.position_target->z() + 0.85;
      cyl.pose.orientation.w = 1.0;
      cyl.scale.x = 0.36;
      cyl.scale.y = 0.36;
      cyl.scale.z = 1.70;
      cyl.color.r = det.used_height_fallback ? 1.0f : 0.1f;
      cyl.color.g = det.used_height_fallback ? 0.65f : 0.85f;
      cyl.color.b = 1.0f;
      cyl.color.a = 0.42f;
      cyl.lifetime = rclcpp::Duration::from_seconds(0.30);
      ma.markers.push_back(cyl);

      visualization_msgs::msg::Marker ray;
      ray.header = cyl.header;
      ray.ns = "body_rays";
      ray.id = static_cast<int>(i);
      ray.type = visualization_msgs::msg::Marker::LINE_LIST;
      ray.action = visualization_msgs::msg::Marker::ADD;
      ray.pose.orientation.w = 1.0;
      ray.scale.x = 0.015;
      ray.color.r = 0.2f;
      ray.color.g = 0.9f;
      ray.color.b = 1.0f;
      ray.color.a = 0.60f;
      ray.lifetime = cyl.lifetime;
      geometry_msgs::msg::Point p0, p1;
      p0.x = cam_origin_target.x();
      p0.y = cam_origin_target.y();
      p0.z = cam_origin_target.z();
      p1.x = det.position_target->x();
      p1.y = det.position_target->y();
      p1.z = det.position_target->z();
      ray.points = {p0, p1};
      ma.markers.push_back(ray);

      visualization_msgs::msg::Marker txt;
      txt.header = cyl.header;
      txt.ns = "body_labels";
      txt.id = static_cast<int>(i);
      txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      txt.action = visualization_msgs::msg::Marker::ADD;
      txt.pose.position.x = det.position_target->x();
      txt.pose.position.y = det.position_target->y();
      txt.pose.position.z = det.position_target->z() + 1.85;
      txt.pose.orientation.w = 1.0;
      txt.scale.z = 0.16;
      txt.color.r = 0.8f;
      txt.color.g = 1.0f;
      txt.color.b = 1.0f;
      txt.color.a = 0.95f;
      char buf[80];
      std::snprintf(
        buf, sizeof(buf), "body_%s (%.2fm %s)",
        det.body_id.c_str(), det.estimated_range,
        det.used_height_fallback ? "PINHOLE" : "GND");
      txt.text = buf;
      txt.lifetime = cyl.lifetime;
      ma.markers.push_back(txt);
    }

    marker_pub_->publish(ma);
  }

  void publishDiagnostics(double compute_ms, size_t count, const std::string & error_msg)
  {
    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = this->now();
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = "social_perception: body_detector_2d";
    if (!error_msg.empty()) {
      st.level = diagnostic_msgs::msg::DiagnosticStatus::ERROR;
      st.message = "ONNX Runtime CPU inference error: " + error_msg;
    } else {
      st.level = (compute_ms < 85.0)
                   ? diagnostic_msgs::msg::DiagnosticStatus::OK
                   : diagnostic_msgs::msg::DiagnosticStatus::WARN;
      st.message = "ONNX Runtime CPU body detector (REP-155)";
    }
    diagnostic_msgs::msg::KeyValue kv1, kv2;
    kv1.key = "inference_time_ms";
    kv1.value = std::to_string(compute_ms);
    kv2.key = "num_bodies";
    kv2.value = std::to_string(count);
    st.values = {kv1, kv2};
    if (!error_msg.empty()) {
      diagnostic_msgs::msg::KeyValue kv3;
      kv3.key = "last_error";
      kv3.value = error_msg;
      st.values.push_back(kv3);
    }
    arr.status.push_back(st);
    diag_pub_->publish(arr);
  }

  std::string image_topic_;
  std::string camera_info_topic_;
  std::string target_frame_;
  std::string ground_frame_;

  std::mutex detector_mutex_;
  double target_fps_ = 10.0;
  bool publish_body_tf_ = true;
  bool publish_debug_image_ = true;
  bool publish_debug_markers_ = true;
  YoloBodyDetector detector_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

  rclcpp::Time last_process_time_{0, 0, RCL_ROS_TIME};

  std::mutex info_mutex_;
  CameraIntrinsics intrinsics_;
  bool has_intrinsics_ = false;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Publisher<hri_msgs::msg::IdsList>::SharedPtr tracked_ids_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr debug_img_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
  std::unordered_map<std::string,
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
