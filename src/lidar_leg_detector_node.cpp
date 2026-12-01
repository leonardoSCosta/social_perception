#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "diagnostic_msgs/msg/key_value.hpp"
#include "laser_geometry/laser_geometry.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "people_msgs/msg/position_measurement.hpp"
#include "people_msgs/msg/position_measurement_array.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "social_perception/lidar_pipeline.hpp"
#include "social_perception/math_utils.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2/utils.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/create_timer_ros.h"
#include "tf2_ros/message_filter.h"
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
    odom_topic_ = this->declare_parameter<std::string>("odom_topic", "/odometry/filtered");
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
    cfg.map_inflation_radius = this->declare_parameter<double>("map_inflation_radius", 0.30);

    const std::string seg_str =
      this->declare_parameter<std::string>("segmentation_method", "jump_iepf");
    cfg.segmentation_method =
      (seg_str == "euclidean") ? SegmentationMethod::kEuclidean : SegmentationMethod::kJumpIepf;
    cfg.jump_dist_c0 = this->declare_parameter<double>("jump_dist_c0", 0.12);
    cfg.jump_dist_c1 = this->declare_parameter<double>("jump_dist_c1", 0.035);
    cfg.euclidean_cluster_dist = this->declare_parameter<double>("euclidean_cluster_dist", 0.16);
    cfg.iepf_split_threshold = this->declare_parameter<double>("iepf_split_threshold", 0.06);
    cfg.wall_line_min_length = this->declare_parameter<double>("wall_line_min_length", 0.30);
    cfg.wall_line_max_residual = this->declare_parameter<double>("wall_line_max_residual", 0.028);
    cfg.reject_wall_corner_stubs =
      this->declare_parameter<bool>("reject_wall_corner_stubs", true);
    cfg.wall_corner_index_margin = this->declare_parameter<int>("wall_corner_index_margin", 4);
    cfg.wall_corner_dist_margin = this->declare_parameter<double>("wall_corner_dist_margin", 0.15);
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
    cfg.min_leg_confidence = this->declare_parameter<double>("min_leg_confidence", 0.45);
    cfg.allow_sim_cylinder_clusters =
      this->declare_parameter<bool>("allow_sim_cylinder_clusters", false);
    cfg.sim_cylinder_max_width = this->declare_parameter<double>("sim_cylinder_max_width", 0.50);
    cfg.sim_cylinder_max_radius = this->declare_parameter<double>("sim_cylinder_max_radius", 0.28);
    cfg.cnn_onnx_model_path = this->declare_parameter<std::string>("cnn_onnx_model_path", "");
    cfg.cnn_window_size = this->declare_parameter<int>("cnn_window_size", 48);
    cfg.cnn_fallback_to_geometric =
      this->declare_parameter<bool>("cnn_fallback_to_geometric", true);

    cfg.enable_leg_pairing = this->declare_parameter<bool>("enable_leg_pairing", true);
    cfg.min_leg_pair_dist = this->declare_parameter<double>("min_leg_pair_dist", 0.08);
    cfg.max_leg_pair_dist = this->declare_parameter<double>("max_leg_pair_dist", 0.50);
    cfg.emit_unpaired_legs = this->declare_parameter<bool>("emit_unpaired_legs", true);
    cfg.paired_pos_std = this->declare_parameter<double>("paired_pos_std", 0.06);
    cfg.unpaired_pos_std = this->declare_parameter<double>("unpaired_pos_std", 0.12);
    cfg.ego_motion_sync_tolerance_s =
      this->declare_parameter<double>("ego_motion_sync_tolerance_s", 0.035);

    pipeline_.setConfig(cfg);
    if (cfg.classifier_method == ClassifierMethod::kCnn1dOnnx && !pipeline_.hasLoadedOnnxModel()) {
      RCLCPP_WARN(
        this->get_logger(),
        "classifier_method='cnn_1d_onnx' selected but model '%s' was not loaded; fallback_to_geometric=%d",
        cfg.cnn_onnx_model_path.c_str(), cfg.cnn_fallback_to_geometric);
    }

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    auto timer_interface = std::make_shared<tf2_ros::CreateTimerROS>(
      this->get_node_base_interface(), this->get_node_timers_interface());
    tf_buffer_->setCreateTimerInterface(timer_interface);
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, rclcpp::SensorDataQoS(),
      [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(odom_mutex_);
        const double vx = msg->twist.twist.linear.x;
        const double vy = msg->twist.twist.linear.y;
        const double wz = msg->twist.twist.angular.z;
        if (std::isfinite(vx) && std::isfinite(vy)) {
          robot_linear_speed_ = std::hypot(vx, vy);
        }
        if (std::isfinite(wz)) {
          robot_angular_speed_ = std::abs(wz);
        }
      });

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

    // Synchronize incoming LaserScan with target_frame_ TF across [t_start, t_end]
    // so laser_geometry::transformLaserScanToPointCloud never extrapolates into the future.
    tf_scan_filter_ = std::make_unique<tf2_ros::MessageFilter<sensor_msgs::msg::LaserScan>>(
      *tf_buffer_, target_frame_, 15,
      this->get_node_logging_interface(), this->get_node_clock_interface(),
      std::chrono::milliseconds(250));
    tf_scan_filter_->registerCallback(
      std::bind(&LidarLegDetectorNode::onSynchronizedScan, this, std::placeholders::_1));
    raw_scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      scan_topic_, rclcpp::SensorDataQoS(),
      std::bind(&LidarLegDetectorNode::onRawScan, this, std::placeholders::_1));

    RCLCPP_INFO(
      this->get_logger(),
      "LidarLegDetectorNode ready (scan='%s', laser_geometry deskewing ON, seg='%s', cls='%s')",
      scan_topic_.c_str(), seg_str.c_str(), cls_str.c_str());
  }

private:
  static double computeScanDuration(const sensor_msgs::msg::LaserScan & scan)
  {
    if (scan.ranges.size() <= 1 || !std::isfinite(scan.time_increment) ||
        scan.time_increment <= 0.0f)
    {
      return 0.0;
    }
    return static_cast<double>(scan.ranges.size() - 1) * static_cast<double>(scan.time_increment);
  }

  void onRawScan(const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan)
  {
    if (!filter_tolerance_initialized_ && scan->ranges.size() > 1) {
      const double scan_duration = std::min(0.5, computeScanDuration(*scan));
      if (scan_duration > 1e-4) {
        // Real spinning LiDARs (e.g. sllidar_ros2) stamp header.stamp = t_start and publish right
        // at t_end = t_start + scan_duration, which can arrive 3-25ms ahead of the latest 60Hz EKF
        // TF tick. Setting tolerance = scan_duration + 15ms makes MessageFilter wait asynchronously
        // for t_end to enter tf_buffer_ before invoking onSynchronizedScan.
        const double tol_s = scan_duration + 0.015;
        tf_scan_filter_->setTolerance(rclcpp::Duration::from_seconds(tol_s));
        RCLCPP_INFO(
          this->get_logger(),
          "Configured TF scan filter tolerance to %.1f ms for intra-scan deskewing "
          "(scan_duration=%.1f ms)",
          tol_s * 1000.0, scan_duration * 1000.0);
      }
      filter_tolerance_initialized_ = true;
    }
    tf_scan_filter_->add(scan);
  }

  bool lookupMapFromTarget(
    const std::string & map_frame,
    const rclcpp::Time & stamp,
    Eigen::Isometry2d & out_iso)
  {
    if (map_frame == target_frame_) {
      out_iso = Eigen::Isometry2d::Identity();
      return true;
    }
    try {
      geometry_msgs::msg::TransformStamped tf_msg;
      if (tf_buffer_->canTransform(map_frame, target_frame_, stamp)) {
        tf_msg = tf_buffer_->lookupTransform(map_frame, target_frame_, stamp);
      } else {
        // map -> odom is piecewise slowly updated by AMCL; fallback to latest map -> odom is safe
        tf_msg = tf_buffer_->lookupTransform(map_frame, target_frame_, tf2::TimePointZero);
      }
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
        map_frame.c_str(), target_frame_.c_str(), ex.what());
      return false;
    }
  }

  void onSynchronizedScan(const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const rclcpp::Time scan_stamp(scan->header.stamp);
    const double scan_duration = computeScanDuration(*scan);
    const rclcpp::Time end_stamp = scan_stamp + rclcpp::Duration::from_seconds(scan_duration);
    const auto & cfg = pipeline_.getConfig();

    // 1. Native ROS 2 Humble intra-scan deskewing & exact timestamp projection via laser_geometry
    sensor_msgs::msg::PointCloud2 deskewed_cloud;
    Eigen::Vector2d sensor_origin_target = Eigen::Vector2d::Zero();
    try {
      const int channels =
        laser_geometry::channel_option::Index | laser_geometry::channel_option::Distance;

      const bool start_ready =
        tf_buffer_->canTransform(target_frame_, scan->header.frame_id, scan_stamp);
      const bool end_ready =
        (scan_duration <= 0.0) ||
        tf_buffer_->canTransform(target_frame_, scan->header.frame_id, end_stamp);

      if (start_ready && end_ready) {
        const auto tf_sensor =
          tf_buffer_->lookupTransform(target_frame_, scan->header.frame_id, scan_stamp);
        sensor_origin_target = Eigen::Vector2d(
          tf_sensor.transform.translation.x, tf_sensor.transform.translation.y);
        projector_.transformLaserScanToPointCloud(
          target_frame_, *scan, deskewed_cloud, *tf_buffer_, cfg.max_range, channels);
      } else {
        // Safety fallback if a momentary motor RPM spike exceeded the filter tolerance margin:
        // anchor the end of the scan to the latest TF in buffer so deskewing still runs cleanly.
        const auto tf_latest =
          tf_buffer_->lookupTransform(target_frame_, scan->header.frame_id, tf2::TimePointZero);
        const rclcpp::Time latest_stamp(tf_latest.header.stamp);
        sensor_msgs::msg::LaserScan adjusted_scan = *scan;

        if (scan_duration > 0.0 && latest_stamp.nanoseconds() > 0) {
          const rclcpp::Time shifted_start =
            latest_stamp - rclcpp::Duration::from_seconds(scan_duration);
          if (tf_buffer_->canTransform(target_frame_, scan->header.frame_id, shifted_start)) {
            adjusted_scan.header.stamp = static_cast<builtin_interfaces::msg::Time>(shifted_start);
            const auto tf_sensor =
              tf_buffer_->lookupTransform(target_frame_, scan->header.frame_id, shifted_start);
            sensor_origin_target = Eigen::Vector2d(
              tf_sensor.transform.translation.x, tf_sensor.transform.translation.y);
          } else {
            adjusted_scan.header.stamp = tf_latest.header.stamp;
            adjusted_scan.time_increment = 0.0f;
            sensor_origin_target = Eigen::Vector2d(
              tf_latest.transform.translation.x, tf_latest.transform.translation.y);
          }
        } else {
          adjusted_scan.header.stamp = tf_latest.header.stamp;
          adjusted_scan.time_increment = 0.0f;
          sensor_origin_target = Eigen::Vector2d(
            tf_latest.transform.translation.x, tf_latest.transform.translation.y);
        }

        projector_.transformLaserScanToPointCloud(
          target_frame_, adjusted_scan, deskewed_cloud, *tf_buffer_, cfg.max_range, channels);
      }
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 3000,
        "laser_geometry deskewing failed (%s <- %s): %s",
        target_frame_.c_str(), scan->header.frame_id.c_str(), ex.what());
      return;
    }

    const double r_min = std::max(
      cfg.min_range, std::isfinite(scan->range_min) ? static_cast<double>(scan->range_min) : 0.0);
    const double r_max = std::min(
      cfg.max_range,
      std::isfinite(scan->range_max) ? static_cast<double>(scan->range_max) : cfg.max_range);

    std::vector<LaserPoint2D> valid_pts;
    valid_pts.reserve(deskewed_cloud.width * deskewed_cloud.height);

    if (deskewed_cloud.width * deskewed_cloud.height > 0) {
      sensor_msgs::PointCloud2ConstIterator<float> iter_x(deskewed_cloud, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iter_y(deskewed_cloud, "y");
      sensor_msgs::PointCloud2ConstIterator<int32_t> iter_idx(deskewed_cloud, "index");

      for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_idx) {
        const int idx = *iter_idx;
        if (idx < 0 || static_cast<size_t>(idx) >= scan->ranges.size()) {
          continue;
        }
        const double raw_r = static_cast<double>(scan->ranges[static_cast<size_t>(idx)]);
        if (!std::isfinite(raw_r) || raw_r < r_min || raw_r > r_max) {
          continue;
        }
        const double px = static_cast<double>(*iter_x);
        const double py = static_cast<double>(*iter_y);
        if (!std::isfinite(px) || !std::isfinite(py)) {
          continue;
        }
        const double angle =
          scan->angle_min + static_cast<double>(idx) * scan->angle_increment;
        valid_pts.push_back({px, py, raw_r, angle, idx});
      }
    }

    // 2. Gather Static Map & Keepout Views
    std::vector<OccupancyMapView> maps;
    nav_msgs::msg::OccupancyGrid::SharedPtr map_copy;
    nav_msgs::msg::OccupancyGrid::SharedPtr keepout_copy;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      map_copy = static_map_;
      keepout_copy = keepout_map_;
    }

    auto appendMapView =
      [this, &maps, &scan_stamp](const nav_msgs::msg::OccupancyGrid::SharedPtr & grid, int thresh) {
        if (!grid || grid->data.empty()) {
          return;
        }
        Eigen::Isometry2d target_to_map = Eigen::Isometry2d::Identity();
        const std::string mframe = grid->header.frame_id.empty() ? "map" : grid->header.frame_id;
        if (!lookupMapFromTarget(mframe, scan_stamp, target_to_map)) {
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

    // 3. Gather current robot ego-motion state from /odometry/filtered
    EgoMotionState ego;
    ego.sensor_origin_target = sensor_origin_target;
    {
      std::lock_guard<std::mutex> lock(odom_mutex_);
      ego.linear_speed = robot_linear_speed_;
      ego.angular_speed = robot_angular_speed_;
    }

    // 4. Run Reordered Pipeline (IEPF + Corner Rejection -> Static Map Filter -> Classification -> Pairing)
    std::vector<LegClusterCandidate> debug_clusters;
    const auto detections = pipeline_.processDeskewedPoints(
      valid_pts,
      scan->ranges,
      scan->angle_min,
      scan->angle_increment,
      maps,
      ego,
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
    st.message = "2D LiDAR deskewed leg detection pipeline";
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
  std::string odom_topic_;
  std::string target_frame_;
  std::string map_topic_;
  std::string keepout_topic_;
  std::string output_topic_;
  bool publish_debug_markers_ = true;

  LidarDetectionPipeline pipeline_;
  laser_geometry::LaserProjection projector_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  std::mutex odom_mutex_;
  double robot_linear_speed_ = 0.0;
  double robot_angular_speed_ = 0.0;

  std::mutex map_mutex_;
  nav_msgs::msg::OccupancyGrid::SharedPtr static_map_;
  nav_msgs::msg::OccupancyGrid::SharedPtr keepout_map_;

  bool filter_tolerance_initialized_ = false;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr raw_scan_sub_;
  std::unique_ptr<tf2_ros::MessageFilter<sensor_msgs::msg::LaserScan>> tf_scan_filter_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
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
