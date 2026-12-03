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
    m.source = ModalitySource::kVisionBody;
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
    m.source = ModalitySource::kVisionBody;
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
    m.source = ModalitySource::kVisionBody;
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
    m.source = ModalitySource::kVisionBody;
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

}  // namespace
}  // namespace social_perception

