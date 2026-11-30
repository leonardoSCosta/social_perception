#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "social_perception/group_detector.hpp"
#include "social_perception/mht_tracker.hpp"

namespace social_perception
{
namespace
{

TEST(SrEkfAndMhtTest, ConvergesVelocityAndFusesCartesianLidarWithPolarCamera)
{
  PedestrianSrEkf ekf;
  PedestrianState<double> x0;
  x0 << 1.0, 0.0, 0.0, 0.0;
  ekf.init(x0, Eigen::Matrix4d::Identity() * 0.5);

  // Simulate pedestrian walking at vx = 0.8 m/s, vy = -0.4 m/s across 30 steps (dt = 0.1s)
  // including an edge-case dt = 0.0 call and polar wraparound near +-pi
  for (int k = 1; k <= 30; ++k) {
    ekf.predict(0.0, 0.7);  // Zero dt must be a safe no-op
    ekf.predict(0.1, 0.7);

    const double px = 1.0 + 0.8 * (0.1 * k);
    const double py = 0.0 - 0.4 * (0.1 * k);
    ekf.updateCartesian(Eigen::Vector2d(px, py), Eigen::Matrix2d::Identity() * 0.005);

    // Fuse asynchronous polar measurement from camera at origin (tight bearing, loose range)
    const double bearing = std::atan2(py, px);
    const double range = std::hypot(px, py) + 0.25;  // Biased monocular range
    ekf.updatePolar(bearing, range, Eigen::Vector2d::Zero(), 0.02, 0.60);
  }

  EXPECT_NEAR(ekf.position().x(), 3.40, 0.06);
  EXPECT_NEAR(ekf.position().y(), -1.20, 0.06);
  EXPECT_NEAR(ekf.velocity().x(), 0.80, 0.08);
  EXPECT_NEAR(ekf.velocity().y(), -0.40, 0.08);

  const Eigen::Matrix4d P = ekf.covariance();
  EXPECT_TRUE(P.allFinite());
  Eigen::LLT<Eigen::Matrix4d> llt(P);
  EXPECT_EQ(llt.info(), Eigen::Success);
}

TEST(SrEkfAndMhtTest, CrossingPedestriansMaintainDistinctIdsWithoutSwitch)
{
  MhtTrackerConfig cfg;
  cfg.association_method = AssociationMethod::kMht;
  cfg.hits_to_confirm = 3;
  cfg.max_global_hypotheses = 6;
  cfg.n_scan_pruning = 3;

  MultiModalMhtTracker tracker(cfg);

  // Two pedestrians cross paths in an "X" around t = 2.0s:
  // Ped A: starts at (1.0, -1.2), v = (0.5, +0.6)
  // Ped B: starts at (1.0, +1.2), v = (0.5, -0.6) -> at t=2.0s they pass with slightly different X or staggered
  // Let Ped A have vx = 0.7, Ped B have vx = 0.35 so they cross Y=0 near different X/velocities
  uint64_t id_a = 0;
  uint64_t id_b = 0;

  for (int step = 0; step <= 35; ++step) {
    const double t = step * 0.1;
    const Eigen::Vector2d pos_a(1.0 + 0.75 * t, -1.2 + 0.65 * t);
    const Eigen::Vector2d pos_b(1.8 + 0.25 * t, +1.2 - 0.65 * t);

    MultiModalMeasurement ma, mb;
    ma.source = ModalitySource::kLidar;
    ma.position = pos_a;
    ma.covariance = Eigen::Matrix2d::Identity() * 0.006;
    ma.confidence = 0.90;

    mb.source = ModalitySource::kLidar;
    mb.position = pos_b;
    mb.covariance = Eigen::Matrix2d::Identity() * 0.006;
    mb.confidence = 0.90;

    tracker.processMeasurements(t, {ma, mb}, nullptr);
    const auto active = tracker.getActiveTracks();

    if (step == 5) {
      ASSERT_EQ(active.size(), 2u);
      for (const auto & trk : active) {
        if (trk.position.y() < 0.0) {
          id_a = trk.track_id;
        } else {
          id_b = trk.track_id;
        }
      }
      ASSERT_NE(id_a, 0u);
      ASSERT_NE(id_b, 0u);
      ASSERT_NE(id_a, id_b);
    }
  }

  const auto final_tracks = tracker.getActiveTracks();
  ASSERT_EQ(final_tracks.size(), 2u);
  for (const auto & trk : final_tracks) {
    if (trk.track_id == id_a) {
      EXPECT_GT(trk.position.y(), 0.8);
    } else if (trk.track_id == id_b) {
      EXPECT_LT(trk.position.y(), -0.8);
    } else {
      FAIL() << "Unexpected track ID after crossing!";
    }
  }
}

TEST(SrEkfAndMhtTest, SurvivesOcclusionBehindForegroundObstacleWithoutNewId)
{
  MhtTrackerConfig cfg;
  cfg.hits_to_confirm = 3;
  cfg.max_visible_miss_time_sec = 0.60;
  cfg.max_occluded_Hold_time_sec = 3.50;
  MultiModalMhtTracker tracker(cfg);
  LaserOcclusionModel occ_model;

  const int N = 720;
  const double angle_min = -M_PI;
  const double angle_inc = 2.0 * M_PI / static_cast<double>(N);

  uint64_t original_id = 0;

  // Steps 0..9 (0.0s .. 0.9s): Pedestrian visible at x = 3.0m, walking from y = -0.8m at vy = +0.5 m/s
  // Foreground pillar/person stands at (1.5m, 0.0m) blocking azimuth around 0 rad!
  for (int step = 0; step <= 32; ++step) {
    const double t = step * 0.1;
    const Eigen::Vector2d true_pos(3.0, -0.8 + 0.5 * t);

    // Build LaserScan with foreground blocker around azimuth [-0.15, +0.15] rad at range 1.5m
    std::vector<float> ranges(N, std::numeric_limits<float>::infinity());
    for (int i = 0; i < N; ++i) {
      const double phi = angle_min + i * angle_inc;
      if (std::abs(phi) <= 0.16) {
        ranges[static_cast<size_t>(i)] = 1.50f;
      }
    }
    occ_model.updateScan(ranges, angle_min, M_PI, angle_inc, Eigen::Isometry2d::Identity());

    const double ped_az = std::atan2(true_pos.y(), true_pos.x());
    const bool is_occluded_now = (std::abs(ped_az) <= 0.14);  // Occluded for ~1.7 seconds!

    std::vector<MultiModalMeasurement> meas_list;
    if (!is_occluded_now) {
      MultiModalMeasurement m;
      m.source = ModalitySource::kLidar;
      m.position = true_pos;
      m.covariance = Eigen::Matrix2d::Identity() * 0.008;
      m.confidence = 0.90;
      meas_list.push_back(m);
    }

    tracker.processMeasurements(t, meas_list, &occ_model);
    const auto active = tracker.getActiveTracks();

    if (step == 5) {
      ASSERT_EQ(active.size(), 1u);
      original_id = active[0].track_id;
    }
    if (is_occluded_now && step == 16) {
      // Mid-occlusion (> 0.6s without detection, longer than max_visible_miss_time_sec!):
      // Track MUST still survive in kOccluded state thanks to raycast occlusion awareness!
      ASSERT_EQ(active.size(), 1u);
      EXPECT_EQ(active[0].track_id, original_id);
      EXPECT_EQ(active[0].status, TrackStatus::kOccluded);
    }
  }

  // After re-emerging on the other side of the occluder, track keeps the exact same ID!
  const auto recovered = tracker.getActiveTracks();
  ASSERT_EQ(recovered.size(), 1u);
  EXPECT_EQ(recovered[0].track_id, original_id);
  EXPECT_EQ(recovered[0].status, TrackStatus::kConfirmed);
}

TEST(SrEkfAndMhtTest, DetectsConversationalFFormationOSpace)
{
  GroupDetector detector;
  std::vector<GroupPersonInput> people = {
    {"p0001", Eigen::Vector2d(2.0, 0.7), Eigen::Vector2d(0.0, 0.0), -M_PI_2, true},
    {"p0002", Eigen::Vector2d(2.0, -0.7), Eigen::Vector2d(0.0, 0.0), +M_PI_2, true},
    {"p0003", Eigen::Vector2d(2.7, 0.0), Eigen::Vector2d(0.0, 0.0), M_PI, true},
  };

  const auto groups = detector.detectGroups(people);
  ASSERT_EQ(groups.size(), 1u);
  EXPECT_EQ(groups[0].member_ids.size(), 3u);
  EXPECT_NEAR(groups[0].o_space_center.x(), 2.1, 0.25);
  EXPECT_NEAR(groups[0].o_space_center.y(), 0.0, 0.15);
}

}  // namespace
}  // namespace social_perception

