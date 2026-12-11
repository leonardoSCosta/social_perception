#ifndef SOCIAL_PERCEPTION__MHT_TRACKER_HPP_
#define SOCIAL_PERCEPTION__MHT_TRACKER_HPP_

#include <Eigen/Core>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "social_perception/kalman_models.hpp"
#include "social_perception/lidar_pipeline.hpp"
#include "social_perception/occlusion_model.hpp"
#include "social_perception/point_cluster_locker.hpp"

namespace social_perception
{

enum class AssociationMethod
{
  kMht = 0,  // Track-Oriented Multiple Hypothesis Tracking (Murty K-best + N-scan pruning)
  kGnn = 1   // Global Nearest Neighbor (single-hypothesis Hungarian)
};

enum class TrackStatus
{
  kTentative = 0,
  kConfirmed = 1,
  kOccluded = 2,
  kDeleted = 3
};

enum class ModalitySource
{
  kLidar = 0,
  kVisionBody = 1,
  kVisionFace = 2,
  kHriPerson = 3
};

struct MultiModalMeasurement
{
  ModalitySource source = ModalitySource::kLidar;
  bool is_polar = false;

  // Cartesian fields (target frame)
  Eigen::Vector2d position = Eigen::Vector2d::Zero();
  Eigen::Matrix2d covariance = Eigen::Matrix2d::Identity() * 0.04;

  // Polar fields (bearing/range relative to sensor_origin in target frame)
  Eigen::Vector2d sensor_origin = Eigen::Vector2d::Zero();
  double bearing_rad = 0.0;
  double range_m = 0.0;
  double bearing_std = 0.035;
  double range_std = 0.45;

  double confidence = 0.7;
  bool is_paired_legs = false;
  bool is_vision_guided_cluster = false;  // Foreground LiDAR cluster discovered inside an RGB bearing cone
  std::string hri_id;                     // Optional body_id, face_id, or person_id
  std::optional<double> observed_yaw_rad; // E.g. from face gaze / person TF
};

struct TrackedPedestrian
{
  uint64_t track_id = 0;
  std::string name;           // Stable string ID ("p0001" or bound HRI person ID)
  std::string hri_person_id;
  std::string hri_body_id;
  std::string hri_face_id;
  std::string group_id;

  TrackStatus status = TrackStatus::kTentative;
  VisibilityState visibility = VisibilityState::kVisible;
  bool is_hard_confirmed = false;  // False while Soft-confirmed (stationary vision-guided at long range)

  Eigen::Vector2d position = Eigen::Vector2d::Zero();
  Eigen::Vector2d velocity = Eigen::Vector2d::Zero();
  Eigen::Matrix4d covariance = Eigen::Matrix4d::Identity() * 0.25;

  double yaw = 0.0;
  bool has_valid_orientation = false;
  bool is_stationary = true;
  double reliability = 0.5;
  double age_sec = 0.0;
  double time_since_update_sec = 0.0;
};

struct MhtTrackerConfig
{
  AssociationMethod association_method = AssociationMethod::kMht;

  // Motion & Filter Parameters
  double accel_noise_std = 0.75;
  double occluded_velocity_damping = 0.88;
  double max_pedestrian_speed = 2.60;
  double stationary_speed_threshold = 0.12;
  double init_vel_std = 0.65;

  // Gating & MHT Parameters
  double gating_chi2_2dof = 9.2103;   // 99% 2-DOF chi-square gate
  int max_global_hypotheses = 6;      // K-best Murty hypotheses per scan
  int n_scan_pruning = 3;             // N-scan tree commit depth
  double prob_detection_visible = 0.85;
  double prob_detection_occluded = 0.15;
  double clutter_spatial_density = 0.03;
  double new_track_cost = 4.2;

  // Modality-Differentiated Track Confirmation (eliminates static furniture false positives!)
  int hits_to_confirm = 3;                       // Visual / multi-modal confirmation hits (allows stationary!)
  int confirm_Immediately_if_multimodal = 2;     // Fast confirmation when LiDAR + Vision agree
  int lidar_only_hits_to_confirm = 5;            // Minimum hits for LiDAR-only track confirmation
  double min_lidar_displacement_to_confirm = 0.30; // Net displacement (m) from birth required for LiDAR-only
  double turn_displacement_penalty_gain = 0.25;  // Extra displacement (m per rad/s of robot turn)
  double min_lidar_speed_to_confirm = 0.20;      // Minimum coherent filter speed (m/s) for LiDAR-only confirm
  double max_confirm_heading_mismatch_rad = 1.15; // Max angle between velocity and net displacement (~65 deg)
  double max_tentative_stationary_age_sec = 1.50; // Recycle unconfirmed stationary LiDAR candidates

  // Occlusion & Expiration Rules
  int min_confirmed_hits_for_occlusion = 8;      // Only mature tracks get multi-second [OCC] coasting
  double max_visible_miss_time_sec = 0.80;
  double max_out_of_fov_time_sec = 0.60;
  double max_occluded_Hold_time_sec = 3.00;
  double static_wall_clearance_m = 0.12;         // Kill occluded coasting tracks entering static map walls
  double min_birth_separation_m = 0.45;

  // Bearing-Only Monocular Fusion & Soft -> Hard Vision-Guided Confirmation
  bool allow_monocular_track_birth = false;      // Prevent ghost tracks from inaccurate monocular range
  double vision_bearing_gate_margin_rad = 0.12;  // Extra 1D angular gating margin around RGB bbox cone
  int vision_soft_confirm_hits = 3;              // Hits for Soft confirmation of stationary vision-guided LiDAR cluster
  double vision_soft_timeout_sec = 1.00;         // Expire Soft track quickly if RGB cone stops seeing it
  double vision_hard_min_displacement_m = 0.15;  // Net odom displacement to promote Soft -> Hard (+ PointClusterLocker)
  double vision_hard_min_speed_m_s = 0.12;       // Min odom speed to promote Soft -> Hard
};

/**
 * @brief Multi-Modal Pedestrian Tracker supporting both Track-Oriented MHT and GNN
 * with kinematic confirmation for LiDAR-only candidates, LaserScan occlusion awareness,
 * static-wall coasting culling, and ROS4HRI identity persistence.
 */
class MultiModalMhtTracker
{
public:
  explicit MultiModalMhtTracker(const MhtTrackerConfig & config = MhtTrackerConfig{});

  void setConfig(const MhtTrackerConfig & config) noexcept { config_ = config; }
  const MhtTrackerConfig & getConfig() const noexcept { return config_; }

  void setRobotAngularSpeed(double angular_speed_rad_s) noexcept
  {
    robot_angular_speed_ = std::isfinite(angular_speed_rad_s) ? std::abs(angular_speed_rad_s) : 0.0;
  }

  void reset();

  /**
   * @brief Advance all hypothesis worlds to timestamp_sec.
   */
  void predict(double timestamp_sec);

  /**
   * @brief Process a batch of synchronous/near-synchronous measurements from a modality
   * using MHT (or GNN) data association, occlusion checking, and optional static map culling.
   */
  void processMeasurements(
    double timestamp_sec,
    const std::vector<MultiModalMeasurement> & measurements,
    const LaserOcclusionModel * occlusion_model = nullptr,
    const std::vector<OccupancyMapView> & static_maps = {},
    const std::unordered_set<uint64_t> * externally_handled_track_ids = nullptr);

  /**
   * @brief Associate monocular RGB body detections by 1D bearing only (never modifying LiDAR range).
   * Marks matched tracks as vision-supported, links hri_body_id, and returns cones that did NOT
   * match an already Hard-confirmed/Occluded track (so LiDAR cone extraction can discover/track
   * long-range 6-8m pedestrians).
   */
  std::vector<VisionBearingCone> applyBearingOnlyVisionCues(
    double timestamp_sec,
    const std::vector<VisionBearingCone> & cones);

  /**
   * @brief Retrieve Confirmed / Occluded tracks from the best hypothesis world as
   * spatial targets for Track-Guided Point-Cluster Locking.
   */
  std::vector<LockTrackTarget> getLockedTrackTargets() const;

  /**
   * @brief Apply PointClusterLocker measurements and cardinality rules to Confirmed/Occluded tracks.
   * When only_for_missed_tracks is true (Fallback mode), only tracks that missed detection in
   * the current scan are updated/checked.
   * Returns track IDs that were updated or handled by the lock in this scan.
   */
  std::unordered_set<uint64_t> applyPointClusterLockResults(
    double timestamp_sec,
    const std::vector<LockClusterResult> & results,
    int invalid_scans_to_discard,
    bool only_for_missed_tracks,
    const LaserOcclusionModel * occlusion_model = nullptr,
    const std::vector<OccupancyMapView> & static_maps = {});

  /**
   * @brief Prune coasting/occluded tracks that drift into static map walls.
   */
  void pruneStaticWallCollisions(const std::vector<OccupancyMapView> & static_maps);

  /**
   * @brief Retrieve confirmed and actively coasting (occluded) pedestrian tracks from the
   * highest-likelihood hypothesis world.
   */
  std::vector<TrackedPedestrian> getActiveTracks() const;

  size_t numHypotheses() const noexcept { return worlds_.size(); }

private:
  struct TrackHypothesisState
  {
    uint64_t track_id = 0;
    std::string name;
    std::string hri_person_id;
    std::string hri_body_id;
    std::string hri_face_id;

    PedestrianSrEkf filter;
    Eigen::Vector2d birth_position = Eigen::Vector2d::Zero();
    TrackStatus status = TrackStatus::kTentative;
    VisibilityState visibility = VisibilityState::kVisible;

    int total_hits = 1;
    int consecutive_misses = 0;
    int consecutive_invalid_lock_scans = 0;
    bool seen_lidar = false;
    bool seen_vision = false;
    bool is_hard_confirmed = false;

    double creation_time_sec = 0.0;
    double last_update_time_sec = 0.0;
    double last_vision_time_sec = -1e9;

    double heading_yaw = 0.0;
    bool has_heading = false;
    double reliability = 0.5;

    std::deque<int> assoc_history;  // Recent scan measurement indices for N-scan pruning
  };

  struct HypothesisWorld
  {
    double log_likelihood = 0.0;
    std::vector<TrackHypothesisState> tracks;
  };

  TrackHypothesisState createNewTrack(
    const MultiModalMeasurement & meas,
    double timestamp_sec);

  void updateTrackWithMeasurement(
    TrackHypothesisState & trk,
    const MultiModalMeasurement & meas,
    double timestamp_sec) const;

  void applyMissedDetection(
    TrackHypothesisState & trk,
    VisibilityState vis,
    double timestamp_sec) const;

  bool isPositionInsideStaticWall(
    const Eigen::Vector2d & pos,
    const std::vector<OccupancyMapView> & static_maps) const noexcept;

  void pruneAndNormalizeWorlds();

  MhtTrackerConfig config_;
  double robot_angular_speed_ = 0.0;
  std::vector<HypothesisWorld> worlds_;
  std::optional<double> last_predict_time_sec_;
  uint64_t next_track_id_ = 1;
  std::unordered_map<std::string, uint64_t> hri_person_to_track_id_;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__MHT_TRACKER_HPP_
