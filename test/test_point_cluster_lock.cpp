#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "social_perception/mht_tracker.hpp"
#include "social_perception/point_cluster_locker.hpp"

namespace social_perception
{
namespace
{

std::vector<LaserPoint2D> makeBlobPoints(
  double cx,
  double cy,
  int count,
  double spread_x = 0.14,
  double spread_y = 0.18,
  int base_idx = 100)
{
  std::vector<LaserPoint2D> pts;
  pts.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    const double u = (count > 1) ? (static_cast<double>(i) / static_cast<double>(count - 1) - 0.5) : 0.0;
    const double px = cx + spread_x * std::cos(u * M_PI);
    const double py = cy + spread_y * u;
    pts.push_back({px, py, std::hypot(px, py), std::atan2(py, px), base_idx + i});
  }
  return pts;
}

TEST(PointClusterLockTest, MaintainsLockOnAmorphousLongRangeCluster)
{
  PointClusterLockConfig cfg;
  cfg.personal_zone_radius_m = 0.50;
  cfg.min_points = 3;
  cfg.max_points = 500;
  PointClusterLocker locker(cfg);

  // At 6.0m, 6 amorphous points (no circle/leg shape) around (6.0, 0.2)
  const auto pts = makeBlobPoints(6.0, 0.2, 6, 0.06, 0.15);
  LockTrackTarget tgt{1, "p0001", Eigen::Vector2d(5.92, 0.18), 0.10};

  const auto res = locker.extractLockedClusters(pts, {tgt});
  ASSERT_EQ(res.size(), 1u);
  EXPECT_EQ(res[0].status, LockClusterStatus::kValid);
  EXPECT_EQ(res[0].raw_point_count, 6);
  EXPECT_NEAR(res[0].centroid.x(), 6.0, 0.10);
  EXPECT_NEAR(res[0].centroid.y(), 0.2, 0.10);
}

TEST(PointClusterLockTest, IgnoresAdjacentStaticWallInsidePersonalZone)
{
  PointClusterLockConfig cfg;
  cfg.personal_zone_radius_m = 0.55;
  cfg.wall_line_min_length_m = 0.45;
  PointClusterLocker locker(cfg);

  // Person at (2.0, 0.0) with 16 points
  std::vector<LaserPoint2D> pts = makeBlobPoints(2.0, 0.0, 16, 0.05, 0.16, 100);
  // Long flat wall 0.35m beside the person at x = 2.35 (y from -1.0 to +1.0, 100 pts)
  for (int i = 0; i < 100; ++i) {
    const double y = -1.0 + 2.0 * static_cast<double>(i) / 99.0;
    const double x = 2.35;
    pts.push_back({x, y, std::hypot(x, y), std::atan2(y, x), 300 + i});
  }

  LockTrackTarget tgt{1, "p0001", Eigen::Vector2d(2.02, 0.0), 0.08};
  const auto res = locker.extractLockedClusters(pts, {tgt});
  ASSERT_EQ(res.size(), 1u);
  EXPECT_EQ(res[0].status, LockClusterStatus::kValid);
  // Centroid must stay on the person (~2.0), NOT dragged toward the wall at 2.35
  EXPECT_NEAR(res[0].centroid.x(), 2.0, 0.08);
  EXPECT_LE(res[0].raw_point_count, 20);
}

TEST(PointClusterLockTest, RejectsOver500PointsAndDiscardsInMht)
{
  PointClusterLockConfig cfg;
  cfg.max_points = 500;
  cfg.invalid_scans_to_discard = 2;
  PointClusterLocker locker(cfg);

  // Build confirmed track via MHT
  MultiModalMhtTracker tracker;
  for (int k = 0; k < 5; ++k) {
    MultiModalMeasurement m;
    m.source = ModalitySource::kHriPerson;
    m.position = Eigen::Vector2d(2.0 + 0.1 * k, 0.0);
    m.covariance = Eigen::Matrix2d::Identity() * 0.04;
    tracker.processMeasurements(0.1 * k, {m});
  }
  ASSERT_EQ(tracker.getActiveTracks().size(), 1u);

  // Feed 520 non-wall points in a tight circular cluster (exceeding max_points=500)
  std::vector<LaserPoint2D> dense_pts;
  dense_pts.reserve(520);
  for (int i = 0; i < 520; ++i) {
    const double th = (2.0 * M_PI * i) / 520.0;
    const double px = 2.4 + 0.12 * std::cos(th);
    const double py = 0.0 + 0.12 * std::sin(th);
    dense_pts.push_back({px, py, std::hypot(px, py), std::atan2(py, px), 200 + i});
  }

  const auto targets = tracker.getLockedTrackTargets();
  const auto res = locker.extractLockedClusters(dense_pts, targets);
  ASSERT_EQ(res.size(), 1u);
  EXPECT_EQ(res[0].status, LockClusterStatus::kTooManyPointsOrWide);

  // Scan 1: still alive (invalid_scans_to_discard = 2)
  tracker.applyPointClusterLockResults(0.6, res, 2, false);
  EXPECT_EQ(tracker.getActiveTracks().size(), 1u);

  // Scan 2: discarded immediately!
  tracker.applyPointClusterLockResults(0.7, res, 2, false);
  EXPECT_TRUE(tracker.getActiveTracks().empty());
}

TEST(PointClusterLockTest, PreservesOcclusionVsClearLineOfSightTooFewPoints)
{
  MultiModalMhtTracker tracker;
  for (int k = 0; k < 8; ++k) {
    MultiModalMeasurement m;
    m.source = ModalitySource::kHriPerson;
    m.position = Eigen::Vector2d(4.0, 0.0);
    m.covariance = Eigen::Matrix2d::Identity() * 0.04;
    tracker.processMeasurements(0.1 * k, {m});
  }
  ASSERT_EQ(tracker.getActiveTracks().size(), 1u);

  // Build occlusion scan with a closer foreground obstacle at r=1.5m along angle=0
  std::vector<float> ranges(360, 10.0f);
  for (int i = 175; i <= 185; ++i) {
    ranges[static_cast<size_t>(i)] = 1.5f;
  }
  LaserOcclusionModel occ_model;
  occ_model.updateScan(ranges, -M_PI, M_PI, 2.0 * M_PI / 360.0, Eigen::Isometry2d::Identity());

  LockClusterResult few;
  few.track_id = tracker.getActiveTracks()[0].track_id;
  few.name = tracker.getActiveTracks()[0].name;
  few.status = LockClusterStatus::kTooFewPoints;

  // Under physical occlusion, track must transition to kOccluded and NOT be discarded
  tracker.applyPointClusterLockResults(0.9, {few}, 2, false, &occ_model);
  tracker.applyPointClusterLockResults(1.0, {few}, 2, false, &occ_model);
  auto active = tracker.getActiveTracks();
  ASSERT_EQ(active.size(), 1u);
  EXPECT_EQ(active[0].status, TrackStatus::kOccluded);

  // Now clear line-of-sight (no foreground obstacle), 2 scans with < min_points -> deleted!
  std::fill(ranges.begin(), ranges.end(), 12.0f);
  occ_model.updateScan(ranges, -M_PI, M_PI, 2.0 * M_PI / 360.0, Eigen::Isometry2d::Identity());
  tracker.applyPointClusterLockResults(1.1, {few}, 2, false, &occ_model);
  tracker.applyPointClusterLockResults(1.2, {few}, 2, false, &occ_model);
  EXPECT_TRUE(tracker.getActiveTracks().empty());
}

TEST(PointClusterLockTest, SupportsPrimaryAndFallbackModes)
{
  PointClusterLocker locker;
  const auto blob = makeBlobPoints(3.2, 0.5, 18);

  // 1. Primary mode: updates track directly even with zero lidar_detections
  MultiModalMhtTracker primary_tracker;
  for (int k = 0; k < 4; ++k) {
    MultiModalMeasurement m;
    m.source = ModalitySource::kHriPerson;
    m.position = Eigen::Vector2d(3.0, 0.5);
    m.covariance = Eigen::Matrix2d::Identity() * 0.04;
    primary_tracker.processMeasurements(0.1 * k, {m});
  }
  const auto res1 = locker.extractLockedClusters(blob, primary_tracker.getLockedTrackTargets());
  const auto handled = primary_tracker.applyPointClusterLockResults(0.4, res1, 2, false);
  EXPECT_EQ(handled.size(), 1u);
  primary_tracker.processMeasurements(0.4, {}, nullptr, {}, &handled);
  auto trk1 = primary_tracker.getActiveTracks();
  ASSERT_EQ(trk1.size(), 1u);
  EXPECT_GT(trk1[0].position.x(), 3.05);  // Moved toward 3.2 via lock

  // 2. Fallback mode: only updates tracks that missed primary lidar_detections
  MultiModalMhtTracker fallback_tracker;
  for (int k = 0; k < 4; ++k) {
    MultiModalMeasurement m;
    m.source = ModalitySource::kHriPerson;
    m.position = Eigen::Vector2d(3.0, 0.5);
    m.covariance = Eigen::Matrix2d::Identity() * 0.04;
    fallback_tracker.processMeasurements(0.1 * k, {m});
  }
  fallback_tracker.processMeasurements(0.4, {});  // Missed detection -> consecutive_misses == 1
  const auto res2 = locker.extractLockedClusters(blob, fallback_tracker.getLockedTrackTargets());
  const auto fb_handled = fallback_tracker.applyPointClusterLockResults(0.4, res2, 2, true);
  EXPECT_EQ(fb_handled.size(), 1u);
  auto trk2 = fallback_tracker.getActiveTracks();
  ASSERT_EQ(trk2.size(), 1u);
  EXPECT_GT(trk2[0].position.x(), 3.05);
}

TEST(PointClusterLockTest, ExtractsLongRangeClusterInBearingConeAndPromotesSoftToHard)
{
  PointClusterLocker locker;
  MultiModalMhtTracker tracker;

  auto makeLongRangeScan = [](double cx, double cy) {
    std::vector<LaserPoint2D> pts;
    // 5 sparse points at ~7.0m (no circle geometry, typical far-range blob)
    for (int i = 0; i < 5; ++i) {
      LaserPoint2D lp;
      lp.x = cx + (i - 2) * 0.05;
      lp.y = cy + (i % 2) * 0.06;
      lp.range = std::hypot(lp.x, lp.y);
      lp.angle = std::atan2(lp.y, lp.x);
      lp.scan_index = i;
      pts.push_back(lp);
    }
    return pts;
  };

  VisionBearingCone cone;
  cone.hri_body_id = "b0001";
  cone.sensor_origin = Eigen::Vector2d::Zero();
  cone.bearing_rad = std::atan2(0.4, 7.0);
  cone.half_angle_rad = 0.08;
  cone.confidence = 0.85;

  // 1) Stationary person at 7.0m for 3 cycles -> Soft Confirmed (NOT Hard, NOT in PointClusterLocker)
  for (int k = 0; k < 3; ++k) {
    const double t = 0.1 * k;
    const auto unmatched = tracker.applyBearingOnlyVisionCues(t, {cone});
    ASSERT_EQ(unmatched.size(), 1u);
    const auto clusters = locker.extractClustersInBearingCones(
      makeLongRangeScan(7.0, 0.4), unmatched);
    ASSERT_EQ(clusters.size(), 1u);
    EXPECT_NEAR(clusters[0].centroid.x(), 7.0, 0.10);

    MultiModalMeasurement m;
    m.source = ModalitySource::kLidar;
    m.position = clusters[0].centroid;
    m.covariance = clusters[0].covariance;
    m.confidence = clusters[0].confidence;
    m.is_vision_guided_cluster = true;
    m.hri_id = clusters[0].hri_body_id;
    tracker.processMeasurements(t, {m});
  }

  auto active_soft = tracker.getActiveTracks();
  ASSERT_EQ(active_soft.size(), 1u);
  EXPECT_FALSE(active_soft[0].is_hard_confirmed);
  EXPECT_LE(active_soft[0].reliability, 0.65);
  EXPECT_TRUE(tracker.getLockedTrackTargets().empty());  // Lock NOT active while Soft!

  // 2) Person starts walking toward robot (-0.08m per 0.1s = 0.8 m/s in odom) -> Promotes to Hard!
  for (int k = 3; k < 9; ++k) {
    const double t = 0.1 * k;
    const double px = 7.0 - 0.08 * (k - 2);
    cone.bearing_rad = std::atan2(0.4, px);
    const auto unmatched = tracker.applyBearingOnlyVisionCues(t, {cone});
    if (!unmatched.empty()) {
      const auto clusters = locker.extractClustersInBearingCones(
        makeLongRangeScan(px, 0.4), unmatched);
      ASSERT_EQ(clusters.size(), 1u);
      MultiModalMeasurement m;
      m.source = ModalitySource::kLidar;
      m.position = clusters[0].centroid;
      m.covariance = clusters[0].covariance;
      m.confidence = clusters[0].confidence;
      m.is_vision_guided_cluster = true;
      m.hri_id = clusters[0].hri_body_id;
      tracker.processMeasurements(t, {m});
    }
  }

  auto active_hard = tracker.getActiveTracks();
  ASSERT_EQ(active_hard.size(), 1u);
  EXPECT_TRUE(active_hard[0].is_hard_confirmed);
  EXPECT_EQ(tracker.getLockedTrackTargets().size(), 1u);  // PointClusterLocker now active!

  // 3) Verify a stationary Soft track expires quickly when RGB cone disappears (blocks static chairs)
  MultiModalMhtTracker soft_expire_tracker;
  for (int k = 0; k < 3; ++k) {
    MultiModalMeasurement m;
    m.source = ModalitySource::kLidar;
    m.position = Eigen::Vector2d(6.5, 0.2);
    m.covariance = Eigen::Matrix2d::Identity() * 0.02;
    m.confidence = 0.75;
    m.is_vision_guided_cluster = true;
    m.hri_id = "b0099";
    soft_expire_tracker.processMeasurements(0.1 * k, {m});
  }
  ASSERT_EQ(soft_expire_tracker.getActiveTracks().size(), 1u);
  EXPECT_FALSE(soft_expire_tracker.getActiveTracks()[0].is_hard_confirmed);
  // 1.5s later without RGB cone -> must expire!
  soft_expire_tracker.predict(1.8);
  EXPECT_TRUE(soft_expire_tracker.getActiveTracks().empty());
}

TEST(PointClusterLockTest, BearingOnlyVisionDoesNotSpawnGhostTrackOrPullLidarRange)
{
  MultiModalMhtTracker tracker;
  // Create a Hard-confirmed LiDAR track at (7.0, 0.5)
  for (int k = 0; k < 6; ++k) {
    MultiModalMeasurement m;
    m.source = ModalitySource::kLidar;
    m.position = Eigen::Vector2d(6.0 + 0.2 * k, 0.5);
    m.covariance = Eigen::Matrix2d::Identity() * 0.01;
    m.confidence = 0.85;
    m.is_paired_legs = true;
    tracker.processMeasurements(0.1 * k, {m});
  }
  ASSERT_EQ(tracker.getActiveTracks().size(), 1u);
  const double lidar_x_before = tracker.getActiveTracks()[0].position.x();

  // Monocular RGB body at same bearing, even if monocular range were 4.0m instead of 7.0m:
  // 1) Bearing-only cue binds hri_body_id, returns 0 unmatched cones, and keeps exact LiDAR x
  VisionBearingCone cone;
  cone.hri_body_id = "b0001";
  cone.sensor_origin = Eigen::Vector2d::Zero();
  cone.bearing_rad = std::atan2(0.5, lidar_x_before);
  cone.half_angle_rad = 0.08;
  const auto unmatched = tracker.applyBearingOnlyVisionCues(0.55, {cone});
  EXPECT_TRUE(unmatched.empty());

  // 2) Even if a raw monocular kVisionBody at wrong range 4.0m is fed directly, no ghost track is born!
  MultiModalMeasurement ghost_m;
  ghost_m.source = ModalitySource::kVisionBody;
  ghost_m.is_polar = true;
  ghost_m.sensor_origin = Eigen::Vector2d::Zero();
  ghost_m.bearing_rad = cone.bearing_rad;
  ghost_m.range_m = 4.0;
  ghost_m.range_std = 0.42;
  ghost_m.confidence = 0.85;
  ghost_m.hri_id = "b0001";
  tracker.processMeasurements(0.56, {ghost_m});

  const auto active = tracker.getActiveTracks();
  ASSERT_EQ(active.size(), 1u);
  EXPECT_EQ(active[0].hri_body_id, "b0001");
  EXPECT_NEAR(active[0].position.x(), lidar_x_before, 0.15);
}

TEST(PointClusterLockTest, MasksConfirmedPedestrianRaysWhilePreservingAdjacentWall)
{
  PointClusterLocker locker;
  std::vector<LaserPoint2D> scan;

  // Flat 1.2m wall at x = 3.25m, y in [-0.6, +0.6], indices 0..24
  int idx = 0;
  std::vector<int> wall_indices;
  for (int i = 0; i < 25; ++i) {
    const double y = -0.60 + 0.05 * static_cast<double>(i);
    const double x = 3.25;
    scan.push_back({x, y, std::hypot(x, y), std::atan2(y, x), idx});
    wall_indices.push_back(idx++);
  }

  // Pedestrian legs at x = 3.00m (0.25m in front of wall), indices 30..39
  std::vector<int> ped_indices;
  for (int i = 0; i < 10; ++i) {
    const double y = -0.10 + 0.02 * static_cast<double>(i);
    const double x = 3.00;
    scan.push_back({x, y, std::hypot(x, y), std::atan2(y, x), 30 + i});
    ped_indices.push_back(30 + i);
  }

  LockTrackTarget target;
  target.track_id = 1;
  target.name = "p0001";
  target.predicted_pos = Eigen::Vector2d(3.00, 0.0);
  target.pos_std = 0.06;

  const auto lock_results = locker.extractLockedClusters(scan, {target});
  ASSERT_EQ(lock_results.size(), 1u);
  ASSERT_EQ(lock_results[0].status, LockClusterStatus::kValid);
  ASSERT_EQ(lock_results[0].cluster_scan_indices.size(), ped_indices.size());

  const auto masked = locker.computePedestrianScanMaskIndices(
    scan, lock_results, {target.predicted_pos}, 0.40);

  for (int pidx : ped_indices) {
    EXPECT_NE(std::find(masked.begin(), masked.end(), pidx), masked.end())
      << "Expected pedestrian ray index " << pidx << " to be masked";
  }
  for (int widx : wall_indices) {
    EXPECT_EQ(std::find(masked.begin(), masked.end(), widx), masked.end())
      << "Wall ray index " << widx << " must NOT be masked";
  }
}

TEST(PointClusterLockTest, FallbackCircularMaskCoversHardConfirmedTrackWithoutLockAndIgnoresWalls)
{
  PointClusterLocker locker;
  std::vector<LaserPoint2D> scan;

  // Flat 1.2m wall at x = 3.30m, y in [-0.6, +0.6], indices 0..24
  std::vector<int> wall_indices;
  for (int i = 0; i < 25; ++i) {
    const double y = -0.60 + 0.05 * static_cast<double>(i);
    const double x = 3.30;
    scan.push_back({x, y, std::hypot(x, y), std::atan2(y, x), i});
    wall_indices.push_back(i);
  }

  // Foreground pedestrian cluster at x = 3.00m, indices 40..44 (no lock result provided)
  std::vector<int> ped_indices;
  for (int i = 0; i < 5; ++i) {
    const double y = -0.05 + 0.025 * static_cast<double>(i);
    const double x = 3.00;
    scan.push_back({x, y, std::hypot(x, y), std::atan2(y, x), 40 + i});
    ped_indices.push_back(40 + i);
  }

  // Distant foreground point at x = 5.00m, index 60 (must remain unmasked)
  scan.push_back({5.00, 0.0, 5.00, 0.0, 60});

  const auto masked = locker.computePedestrianScanMaskIndices(
    scan, {}, {Eigen::Vector2d(3.00, 0.0)}, 0.40);

  for (int pidx : ped_indices) {
    EXPECT_NE(std::find(masked.begin(), masked.end(), pidx), masked.end());
  }
  for (int widx : wall_indices) {
    EXPECT_EQ(std::find(masked.begin(), masked.end(), widx), masked.end());
  }
  EXPECT_EQ(std::find(masked.begin(), masked.end(), 60), masked.end());
}

}  // namespace
}  // namespace social_perception

