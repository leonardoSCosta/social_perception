#ifndef SOCIAL_PERCEPTION__POINT_CLUSTER_LOCKER_HPP_
#define SOCIAL_PERCEPTION__POINT_CLUSTER_LOCKER_HPP_

#include <Eigen/Core>
#include <cstdint>
#include <string>
#include <vector>

#include "social_perception/lidar_pipeline.hpp"

namespace social_perception
{

enum class LockClusterStatus
{
  kValid = 0,
  kTooFewPoints = 1,
  kTooManyPointsOrWide = 2
};

struct PointClusterLockConfig
{
  bool enabled = true;
  bool lock_as_primary_measurement = true;

  double personal_zone_radius_m = 0.50;
  double uncertainty_expansion_gain = 1.0;
  double max_gate_radius_m = 0.85;
  double euclidean_cluster_dist_m = 0.35;

  int min_points = 3;
  int max_points = 500;
  double max_cluster_diameter_m = 0.85;
  double max_lock_range_m = 8.50;
  int invalid_scans_to_discard = 2;

  double voxel_leaf_size_m = 0.03;
  double lock_pos_std_m = 0.07;
  double ego_motion_sync_tolerance_s = 0.035;

  // Anti-wall / static-map preprocessing before clustering
  double wall_line_min_length_m = 0.45;
  double wall_line_max_residual_m = 0.028;
  double map_inflation_radius_m = 0.28;
};

struct LockTrackTarget
{
  uint64_t track_id = 0;
  std::string name;
  Eigen::Vector2d predicted_pos = Eigen::Vector2d::Zero();
  double pos_std = 0.15;
};

struct LockClusterResult
{
  uint64_t track_id = 0;
  std::string name;
  LockClusterStatus status = LockClusterStatus::kTooFewPoints;

  Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
  Eigen::Matrix2d covariance = Eigen::Matrix2d::Identity() * 0.01;
  double effective_gate_radius_m = 0.50;
  double diameter_m = 0.0;
  int raw_point_count = 0;
  std::vector<Eigen::Vector2d> cluster_points;
  std::vector<int> cluster_scan_indices;
};

struct VisionBearingCone
{
  std::string hri_body_id;
  Eigen::Vector2d sensor_origin = Eigen::Vector2d::Zero();
  double bearing_rad = 0.0;
  double half_angle_rad = 0.10;
  double confidence = 0.80;
};

struct VisionGuidedCluster
{
  std::string hri_body_id;
  Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
  Eigen::Matrix2d covariance = Eigen::Matrix2d::Identity() * 0.01;
  double range_m = 0.0;
  double diameter_m = 0.0;
  int raw_point_count = 0;
  double confidence = 0.70;
};

/**
 * @brief Track-Guided Point-Cluster Locker.
 *
 * Once a pedestrian track is Confirmed, locks onto the local Euclidean point cluster
 * inside the person's personal zone (after filtering out static map obstacles and flat
 * walls), decoupling continuous tracking from strict shin-circle geometry at very close
 * (< 1m) or long (4-8m) ranges.
 */
class PointClusterLocker
{
public:
  explicit PointClusterLocker(const PointClusterLockConfig & config = PointClusterLockConfig{});

  void setConfig(const PointClusterLockConfig & config) noexcept;
  const PointClusterLockConfig & getConfig() const noexcept { return config_; }

  std::vector<LockClusterResult> extractLockedClusters(
    const std::vector<LaserPoint2D> & valid_pts,
    const std::vector<LockTrackTarget> & targets,
    const std::vector<OccupancyMapView> & static_maps = {},
    const EgoMotionState & ego_motion = EgoMotionState{}) const;

  /**
   * @brief Extract human-sized foreground LiDAR clusters inside monocular RGB bearing cones
   * (enables long-range 6-8m person discovery where strict 2-leg geometric detection fails).
   */
  std::vector<VisionGuidedCluster> extractClustersInBearingCones(
    const std::vector<LaserPoint2D> & valid_pts,
    const std::vector<VisionBearingCone> & cones,
    const std::vector<Eigen::Vector2d> & exclude_centers = {},
    double exclude_radius_m = 0.55,
    double angular_margin_rad = 0.08,
    const std::vector<OccupancyMapView> & static_maps = {},
    const EgoMotionState & ego_motion = EgoMotionState{}) const;

  /**
   * @brief Compute deduplicated sorted scan indices belonging to Confirmed (Hard) pedestrians.
   *
   * Combines exact scan_indices captured by valid PointClusterLock clusters with a circular
   * foreground fallback around Confirmed (Hard) track positions. Flat walls (IEPF) and static
   * map obstacles are always excluded so walls adjacent to pedestrians are never erased.
   */
  std::vector<int> computePedestrianScanMaskIndices(
    const std::vector<LaserPoint2D> & valid_pts,
    const std::vector<LockClusterResult> & lock_results,
    const std::vector<Eigen::Vector2d> & confirmed_hard_positions,
    double fallback_mask_radius_m,
    const std::vector<OccupancyMapView> & static_maps = {}) const;

private:
  static double estimateDiameter(const std::vector<Eigen::Vector2d> & pts) noexcept;
  Eigen::Vector2d computeVoxelizedCentroid(const std::vector<Eigen::Vector2d> & pts) const;

  PointClusterLockConfig config_;
  LidarDetectionPipeline wall_filter_pipeline_;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__POINT_CLUSTER_LOCKER_HPP_

