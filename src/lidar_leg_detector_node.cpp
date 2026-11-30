#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "diagnostic_msgs/msg/key_value.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "people_msgs/msg/position_measurement.hpp"
#include "people_msgs/msg/position_measurement_array.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "social_perception/lidar_pipeline.hpp"
#include "social_perception/math_utils.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2/utils.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker_array.hpp"

namespace social_perception
{

class LidarLegDetectorNode : public rclcpp::Node
{
public:
  LidarLegDetectorNode()
  : Node("lidar_leg_detector_node")
  {
    scan_topic_ = this->declare_parameter<std::string>("scan_topic", "/base_scan_front_filtered");
    target_frame_ = this->declare_parameter<std::string>("target_frame", "odom");
    map_topic_ = this->declare_parameter<std::string>("map_topic", "/map");
    keepout_topic_ = this->declare_parameter<std::string>("keepout_topic", "/keepout_filter_mask");
    output_topic_ = this->declare_parameter<std::string>(
      "detections_topic", "/social_perception/lidar_detections");
    publish_debug_markers_ = this->declare_parameter<bool>("publish_debug_markers", true);

    LidarPipelineConfig cfg;
    cfg.min_range = this->declare_parameter<double>("min_range", 0.10);
    cfg.max_range = this->declare_parameter<double>("max_range", 7.50);
    cfg.use_static_map_filter = this->declare_parameter<bool>("use_static_map_filter", true);
    cfg.map_inflation_radius = this->declare_parameter<double>("map_inflation_radius", 0.22);

    const std::string seg_str =
      this->declare_parameter<std::string>("segmentation_method", "jump_iepf");
    cfg.segmentation_method =
      (seg_str == "euclidean") ? SegmentationMethod::kEuclidean : SegmentationMethod::kJumpIepf;
    cfg.jump_dist_c0 = this->declare_parameter<double>("jump_dist_c0", 0.12);
    cfg.jump_dist_c1 = this->declare_parameter<double>("jump_dist_c1", 0.035);
    cfg.euclidean_cluster_dist = this->declare_parameter<double>("euclidean_cluster_dist", 0.16);
    cfg.iepf_split_threshold = this->declare_parameter<double>("iepf_split_threshold", 0.06);
    cfg.wall_line_min_length = this->declare_parameter<double>("wall_line_min_length", 0.30);
    cfg.wall_line_max_residual = this->declare_parameter<double>("wall_line_max_residual", 0.025);
    cfg.min_cluster_points = this->declare_parameter<int>("min_cluster_points", 3);
    cfg.max_cluster_points = this->declare_parameter<int>("max_cluster_points", 80);

    const std::string cls_str =
      this->declare_parameter<std::string>("classifier_method", "geometric_taubin");
    if (cls_str == "cnn_1d_onnx") {
      cfg.classifier_method = ClassifierMethod::kCnn1dOnnx;
    } else if (cls_str == "naive_cluster") {
      cfg.classifier_method = ClassifierMethod::kNaiveCluster;
    } else {
      cfg.classifier_method = ClassifierMethod::kGeometricTaubin;
    }

    cfg.min_leg_width = this->declare_parameter<double>("min_leg_width", 0.035);
    cfg.max_leg_width = this->declare_parameter<double>("max_leg_width", 0.25);
    cfg.min_circle_radius = this->declare_parameter<double>("min_circle_radius", 0.025);
    cfg.max_circle_radius = this->declare_parameter<double>("max_circle_radius", 0.18);
    cfg.max_circle_rmse = this->declare_parameter<double>("max_circle_rmse", 0.035);
    cfg.min_leg_confidence = this->declare_parameter<double>("min_leg_confidence", 0.38);
    cfg.cnn_onnx_model_path = this->declare_parameter<std::string>("cnn_onnx_model_path", "");
    cfg.cnn_window_size = this->declare_parameter<int>("cnn_window_size", 48);
    cfg.cnn_fallback_to_geometric =
      this->declare_parameter<bool>("cnn_fallback_to_geometric", true);

    cfg.enable_leg_pairing = this->declare_parameter<bool>("enable_leg_pairing", true);
    cfg.min_leg_pair_dist = this->declare_parameter<double>("min_leg_pair_dist", 0.08);
    cfg.max_leg_pair_dist = this->declare_parameter<double>("max_leg_pair_dist", 0.50);
    cfg.emit_unpaired_legs = this->declare_parameter<bool>("emit_unpaired_legs", true);
    cfg.paired_pos_std = this->declare_parameter<double>("paired_pos_std", 0.06);
    cfg.unpaired_pos_std = this->declare_parameter<double>("unpaired_pos_std", 0.14);

    pipeline_.setConfig(cfg);
    if (cfg.classifier_method == ClassifierMethod::kCnn1dOnnx && !pipeline_.hasLoadedOnnxModel()) {
      RCLCPP_WARN(
        this->get_logger(),
        "classifier_method='cnn_1d_onnx' selected but model '%s' was not loaded; fallback_to_geometric=%d",
        cfg.cnn_onnx_model_path.c_str(), cfg.cnn_fallback_to_geometric);
    }

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    auto map_qos = rclcpp::QoS(1).transient_local().reliable();
    map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
      map_topic_, map_qos,
      [this](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        static_map_ = msg;
      });
    keepout_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
      keepout_topic_, rclcpp::QoS(5),
      [this](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        keepout_map_ = msg;
      });

    det_pub_ = this->create_publisher<people_msgs::msg::PositionMeasurementArray>(output_topic_, 10);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
      "/social_perception/lidar_markers", 5);
    diag_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 5);

    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      scan_topic_, rclcpp::SensorDataQoS(),
      std::bind(&LidarLegDetectorNode::onScan, this, std::placeholders::_1));

    RCLCPP_INFO(
      this->get_logger(),
      "LidarLegDetectorNode ready (scan='%s', seg='%s', cls='%s', leg_pairing=%d)",
      scan_topic_.c_str(), seg_str.c_str(), cls_str.c_str(), cfg.enable_leg_pairing);
  }

private:
  bool lookupIsometry2D(
    const std::string & target_frame,
    const std::string & source_frame,
    Eigen::Isometry2d & out_iso)
  {
    if (target_frame == source_frame) {
      out_iso = Eigen::Isometry2d::Identity();
      return true;
    }
    try {
      const auto tf_msg = tf_buffer_->lookupTransform(
        target_frame, source_frame, tf2::TimePointZero, tf2::durationFromSec(0.05));
      const double yaw = tf2::getYaw(tf_msg.transform.rotation);
      out_iso = Eigen::Isometry2d::Identity();
      out_iso.translate(Eigen::Vector2d(
        tf_msg.transform.translation.x, tf_msg.transform.translation.y));
      out_iso.rotate(Eigen::Rotation2Dd(yaw));
      return out_iso.matrix().allFinite();
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 3000,
        "TF lookup %s <- %s failed: %s",
        target_frame.c_str(), source_frame.c_str(), ex.what());
      return false;
    }
  }

  void onScan(const sensor_msgs::msg::LaserScan::SharedPtr scan)
  {
    const auto t0 = std::chrono::steady_clock::now();

    Eigen::Isometry2d sensor_to_target = Eigen::Isometry2d::Identity();
    if (!lookupIsometry2D(target_frame_, scan->header.frame_id, sensor_to_target)) {
      return;
    }

    std::vector<OccupancyMapView> maps;
    nav_msgs::msg::OccupancyGrid::SharedPtr map_copy;
    nav_msgs::msg::OccupancyGrid::SharedPtr keepout_copy;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      map_copy = static_map_;
      keepout_copy = keepout_map_;
    }

    auto appendMapView = [this, &maps](const nav_msgs::msg::OccupancyGrid::SharedPtr & grid, int thresh) {
      if (!grid || grid->data.empty()) {
        return;
      }
      Eigen::Isometry2d target_to_map = Eigen::Isometry2d::Identity();
      const std::string mframe = grid->header.frame_id.empty() ? "map" : grid->header.frame_id;
      if (!lookupIsometry2D(mframe, target_frame_, target_to_map)) {
        return;
      }
      OccupancyMapView view;
      view.width = static_cast<int>(grid->info.width);
      view.height = static_cast<int>(grid->info.height);
      view.resolution = grid->info.resolution;
      view.origin_x = grid->info.origin.position.x;
      view.origin_y = grid->info.origin.position.y;
      view.target_to_map = target_to_map;
      view.data = &grid->data;
      view.occupancy_threshold = thresh;
      maps.push_back(view);
    };

    appendMapView(map_copy, 50);
    appendMapView(keepout_copy, 1);

    std::vector<LegClusterCandidate> debug_clusters;
    const auto detections = pipeline_.processScan(
      scan->ranges,
      scan->angle_min,
      scan->angle_increment,
      scan->range_min,
      scan->range_max,
      sensor_to_target,
      maps,
      publish_debug_markers_ ? &debug_clusters : nullptr);

    people_msgs::msg::PositionMeasurementArray out_msg;
    out_msg.header.stamp = scan->header.stamp;
    out_msg.header.frame_id = target_frame_;
    out_msg.people.reserve(detections.size());

    for (size_t i = 0; i < detections.size(); ++i) {
      const auto & d = detections[i];
      people_msgs::msg::PositionMeasurement pm;
      pm.header = out_msg.header;
      pm.name = d.is_paired_legs ? "lidar_leg_pair" : "lidar_single_leg";
      pm.object_id = std::to_string(i);
      pm.pos.x = d.position.x();
      pm.pos.y = d.position.y();
      pm.pos.z = 0.0;
      pm.reliability = d.confidence;
      pm.covariance.fill(0.0);
      pm.covariance[0] = d.covariance(0, 0);
      pm.covariance[1] = d.covariance(0, 1);
      pm.covariance[3] = d.covariance(1, 0);
      pm.covariance[4] = d.covariance(1, 1);
      pm.covariance[8] = 0.10;
      pm.initialization = d.is_paired_legs ? 1 : 0;
      out_msg.people.push_back(pm);
    }

    det_pub_->publish(out_msg);

    if (publish_debug_markers_) {
      publishMarkers(out_msg.header, detections);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    publishDiagnostics(ms, detections.size());
  }

  void publishMarkers(
    const std_msgs::msg::Header & header,
    const std::vector<LidarPersonDetection> & detections)
  {
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker clear;
    clear.header = header;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(clear);

    for (size_t i = 0; i < detections.size(); ++i) {
      visualization_msgs::msg::Marker m;
      m.header = header;
      m.ns = "lidar_candidates";
      m.id = static_cast<int>(i);
      m.type = visualization_msgs::msg::Marker::CYLINDER;
      m.action = visualization_msgs::msg::Marker::ADD;
      m.pose.position.x = detections[i].position.x();
      m.pose.position.y = detections[i].position.y();
      m.pose.position.z = 0.20;
      m.pose.orientation.w = 1.0;
      m.scale.x = detections[i].is_paired_legs ? 0.30 : 0.16;
      m.scale.y = detections[i].is_paired_legs ? 0.30 : 0.16;
      m.scale.z = 0.40;
      m.color.r = detections[i].is_paired_legs ? 0.1f : 1.0f;
      m.color.g = detections[i].is_paired_legs ? 0.9f : 0.7f;
      m.color.b = 0.2f;
      m.color.a = 0.75f;
      m.lifetime = rclcpp::Duration::from_seconds(0.2);
      ma.markers.push_back(m);
    }
    marker_pub_->publish(ma);
  }

  void publishDiagnostics(double compute_ms, size_t count)
  {
    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = this->now();
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = "social_perception: lidar_leg_detector";
    st.level = (compute_ms < 25.0)
                 ? diagnostic_msgs::msg::DiagnosticStatus::OK
                 : diagnostic_msgs::msg::DiagnosticStatus::WARN;
    st.message = "2D LiDAR leg detection pipeline";
    diagnostic_msgs::msg::KeyValue kv1, kv2;
    kv1.key = "process_time_ms";
    kv1.value = std::to_string(compute_ms);
    kv2.key = "num_detections";
    kv2.value = std::to_string(count);
    st.values = {kv1, kv2};
    arr.status.push_back(st);
    diag_pub_->publish(arr);
  }

  std::string scan_topic_;
  std::string target_frame_;
  std::string map_topic_;
  std::string keepout_topic_;
  std::string output_topic_;
  bool publish_debug_markers_ = true;

  LidarDetectionPipeline pipeline_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  std::mutex map_mutex_;
  nav_msgs::msg::OccupancyGrid::SharedPtr static_map_;
  nav_msgs::msg::OccupancyGrid::SharedPtr keepout_map_;

  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr keepout_sub_;
  rclcpp::Publisher<people_msgs::msg::PositionMeasurementArray>::SharedPtr det_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
};

}  // namespace social_perception

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<social_perception::LidarLegDetectorNode>());
  rclcpp::shutdown();
  return 0;
}

