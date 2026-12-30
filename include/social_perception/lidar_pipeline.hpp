#ifndef SOCIAL_PERCEPTION__LIDAR_PIPELINE_HPP_
#define SOCIAL_PERCEPTION__LIDAR_PIPELINE_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "opencv2/dnn.hpp"

namespace social_perception
{

enum class SegmentationMethod
{
  kJumpIepf = 0,   // Dietmayer adaptive jump distance + Iterative-End-Point-Fit line splitting
  kEuclidean = 1   // Fixed Euclidean distance clustering
};

enum class ClassifierMethod
{
  kGeometricTaubin = 0,  // Taubin algebraic circle fit + shin geometric descriptors
  kCnn1dOnnx = 1,        // 1D spatial window CNN via OpenCV DNN (upo_laser_people_detector style)
  kNaiveCluster = 2      // Baseline width + point-count filter
};

struct LaserPoint2D
{
  double x = 0.0;        // Deskewed position in target frame (e.g., odom)
  double y = 0.0;
  double range = 0.0;    // Raw polar range in sensor frame (m)
  double angle = 0.0;    // Raw polar angle in sensor frame (rad)
  int scan_index = 0;    // Original ray index in LaserScan
};

struct EgoMotionState
{
  Eigen::Vector2d sensor_origin_target = Eigen::Vector2d::Zero();
  double linear_speed = 0.0;   // Robot |v| (m/s)
  double angular_speed = 0.0;  // Robot |omega| (rad/s)
};

struct OccupancyMapView
{
  int width = 0;
  int height = 0;
  double resolution = 0.05;
  Eigen::Isometry2d target_to_map = Eigen::Isometry2d::Identity();
  double origin_x = 0.0;
  double origin_y = 0.0;
  const std::vector<int8_t> * data = nullptr;
  int occupancy_threshold = 50;
};

struct CircleFitResult
{
  bool valid = false;
  double center_x = 0.0;
  double center_y = 0.0;
  double radius = 0.0;
  double rmse = 0.0;
};

struct LegClusterCandidate
{
  Eigen::Vector2d center = Eigen::Vector2d::Zero();
  double width = 0.0;
  double fitted_radius = 0.0;
  double circle_rmse = 0.0;
  double line_max_deviation = 0.0;
  double boundary_jump_score = 0.0;
  double confidence = 0.0;
  int num_points = 0;
  bool is_leg = false;
  std::vector<LaserPoint2D> points;
};

struct LidarPersonDetection
{
  Eigen::Vector2d position = Eigen::Vector2d::Zero();
  Eigen::Matrix2d covariance = Eigen::Matrix2d::Identity() * 0.04;
  double confidence = 0.0;
  bool is_paired_legs = false;
};

struct LidarPipelineConfig
{
  // Preprocessing & Post-Segmentation Static Map Filter
  double min_range = 0.10;
  double max_range = 7.50;
  bool use_static_map_filter = true;
  double map_inflation_radius = 0.30;

  // Segmentation & Wall / L-Corner Rejection
  SegmentationMethod segmentation_method = SegmentationMethod::kJumpIepf;
  double jump_dist_c0 = 0.12;        // Base jump threshold (m)
  double jump_dist_c1 = 0.035;       // Proportional jump factor
  double euclidean_cluster_dist = 0.16;
  double iepf_split_threshold = 0.06;
  double wall_line_min_length = 0.45;
  double wall_line_max_residual = 0.028;
  bool reject_wall_corner_stubs = true;
  int wall_corner_index_margin = 4;
  double wall_corner_dist_margin = 0.15;
  int min_cluster_points = 3;
  int max_cluster_points = 350;

  // Classification (20cm shin/ankle height, plus optional Gazebo cylinder mode)
  ClassifierMethod classifier_method = ClassifierMethod::kGeometricTaubin;
  double min_leg_width = 0.035;
  double max_leg_width = 0.32;
  double min_circle_radius = 0.025;
  double max_circle_radius = 0.18;
  double max_circle_rmse = 0.035;
  double min_leg_confidence = 0.45;
  bool allow_sim_cylinder_clusters = false;
  double sim_cylinder_max_width = 0.50;
  double sim_cylinder_max_radius = 0.28;

  // 1D-CNN ONNX classifier parameters (upo_laser_people_detector style)
  std::string cnn_onnx_model_path = "";
  int cnn_window_size = 48;
  double cnn_fov_window_rad = 0.50;
  bool cnn_fallback_to_geometric = true;

  // Leg Pairing & Anisotropic Ego-Motion Covariance
  bool enable_leg_pairing = true;
  double min_leg_pair_dist = 0.08;
  double max_leg_pair_dist = 0.50;
  bool emit_unpaired_legs = true;
  double unpaired_confidence_scale = 0.65;
  double paired_pos_std = 0.06;
  double unpaired_pos_std = 0.12;
  double ego_motion_sync_tolerance_s = 0.035;
};

class LidarDetectionPipeline
{
public:
  explicit LidarDetectionPipeline(const LidarPipelineConfig & config = LidarPipelineConfig{});

  void setConfig(const LidarPipelineConfig & config);
  const LidarPipelineConfig & getConfig() const noexcept { return config_; }

  bool loadOnnxModel(const std::string & model_path);
  bool hasLoadedOnnxModel() const noexcept { return cnn_loaded_; }

  /**
   * @brief Numerically stable Taubin algebraic circle fit for 2D arcs.
   * Returns valid = false when points are fewer than 3 or nearly collinear.
   */
  static CircleFitResult fitCircleTaubin(const std::vector<LaserPoint2D> & pts) noexcept;

  /**
   * @brief Check if a 2D point in target frame lies on or near a static map obstacle.
   */
  static bool isNearStaticObstacle(
    const Eigen::Vector2d & pt_target,
    const OccupancyMapView & map_view,
    double inflation_radius) noexcept;

  /**
   * @brief Run full segmentation (IEPF + corner rejection) -> static map filter -> classification
   * -> leg pairing -> ego-motion covariance inflation on pre-deskewed 2D points.
   */
  std::vector<LidarPersonDetection> processDeskewedPoints(
    const std::vector<LaserPoint2D> & valid_pts,
    const std::vector<float> & raw_ranges,
    double angle_min,
    double angle_increment,
    const std::vector<OccupancyMapView> & static_maps = {},
    const EgoMotionState & ego_motion = EgoMotionState{},
    std::vector<LegClusterCandidate> * debug_clusters = nullptr);

  /**
   * @brief Convenience overload transforming a raw LaserScan with a rigid sensor_to_target pose.
   */
  std::vector<LidarPersonDetection> processScan(
    const std::vector<float> & ranges,
    double angle_min,
    double angle_increment,
    double scan_range_min,
    double scan_range_max,
    const Eigen::Isometry2d & sensor_to_target,
    const std::vector<OccupancyMapView> & static_maps = {},
    std::vector<LegClusterCandidate> * debug_clusters = nullptr,
    const EgoMotionState * optional_ego_motion = nullptr);

  /**
   * @brief Filter out long flat walls (IEPF), L-corner stubs, and static map / keepout points,
   * returning surviving foreground 2D points with original scan_index preserved.
   */
  std::vector<LaserPoint2D> extractForegroundLaserPoints(
    const std::vector<LaserPoint2D> & valid_pts,
    const std::vector<OccupancyMapView> & static_maps = {}) const;

  /**
   * @brief Filter out long flat walls (IEPF), L-corner stubs, and static map / keepout points,
   * returning surviving foreground 2D points (reused by PointClusterLocker).
   */
  std::vector<Eigen::Vector2d> extractForegroundPoints(
    const std::vector<LaserPoint2D> & valid_pts,
    const std::vector<OccupancyMapView> & static_maps = {}) const;

  Eigen::Matrix2d computeEgoMotionAwareCovariance(
    const Eigen::Vector2d & pos_target,
    double base_std,
    const EgoMotionState & ego_motion) const noexcept;

private:
  struct RejectedWallSegment
  {
    LaserPoint2D start_pt;
    LaserPoint2D end_pt;
  };

  void splitIepfRecursive(
    const std::vector<LaserPoint2D> & segment,
    size_t first,
    size_t last,
    std::vector<std::vector<LaserPoint2D>> & out_subsegments,
    std::vector<RejectedWallSegment> & out_rejected_walls) const;

  bool isAttachedToRejectedWall(
    const std::vector<LaserPoint2D> & subseg,
    const std::vector<RejectedWallSegment> & rejected_walls) const noexcept;

  bool isClusterOnStaticMap(
    const std::vector<LaserPoint2D> & subseg,
    const std::vector<OccupancyMapView> & static_maps) const noexcept;

  LegClusterCandidate evaluateCluster(
    const std::vector<LaserPoint2D> & pts,
    const std::vector<float> & raw_ranges) const;

  double scoreGeometricTaubin(const LegClusterCandidate & cand) const noexcept;
  double scoreCnn1d(
    const LegClusterCandidate & cand,
    const std::vector<float> & raw_ranges,
    double angle_min,
    double angle_increment) const;

  std::vector<LidarPersonDetection> pairLegCandidates(
    const std::vector<LegClusterCandidate> & legs,
    const EgoMotionState & ego_motion) const;

  LidarPipelineConfig config_;
  mutable cv::dnn::Net cnn_net_;
  bool cnn_loaded_ = false;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__LIDAR_PIPELINE_HPP_
