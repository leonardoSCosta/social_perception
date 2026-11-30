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

  for (int k = 1; k <= 30; ++k) {
    ekf.predict(0.0, 0.7);
    ekf.predict(0.1, 0.7);

    const double px = 1.0 + 0.8 * (0.1 * k);
    const double py = 0.0 - 0.4 * (0.1 * k);
    ekf.updateCartesian(Eigen::Vector2d(px, py), Eigen::Matrix2d::Identity() * 0.005);

    const double bearing = std::atan2(py, px);
    const double range = std::hypot(px, py) + 0.25;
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

TEST(SrEkfAndMhtTest, UnmappedStaticTableLegsNeverConfirmEvenUnderRotationalJitter)
{
  MultiModalMhtTracker tracker;
  tracker.setRobotAngularSpeed(0.65);  // Robot actively turning at 0.65 rad/s

  // Three static unmapped café table legs in the bookstore with +/- 6cm rotational jitter
  const std::vector<Eigen::Vector2d> table_legs = {
    Eigen::Vector2d(2.50, 1.20),
    Eigen::Vector2d(3.10, -0.90),
    Eigen::Vector2d(4.00, 0.40),
  };

  for (int step = 0; step < 50; ++step) {
    const double t = step * 0.1;
    const double jitter = 0.06 * std::sin(step * 1.1);

    std::vector<MultiModalMeasurement> batch;
    for (const auto & leg : table_legs) {
      MultiModalMeasurement m;
      m.source = ModalitySource::kLidar;
      m.position = leg + Eigen::Vector2d(-jitter * 0.5, jitter);
      m.covariance = Eigen::Matrix2d::Identity() * 0.025;
      m.confidence = 0.85;
      batch.push_back(m);
    }

    tracker.processMeasurements(t, batch, nullptr);
    EXPECT_TRUE(tracker.getActiveTracks().empty())
      << "Static obstacle falsely confirmed at step " << step;
  }
}

TEST(SrEkfAndMhtTest, WalkingPedestrianConfirmsAndRemainsTrackedWhenStopping)
{
  MultiModalMhtTracker tracker;

  // Walk for 1.2s at 0.7 m/s (displacement = 0.84m >= 0.30m -> confirms!), then stop for 2.5s
  Eigen::Vector2d pos(1.5, 0.0);
  uint64_t confirmed_id = 0;

  for (int step = 0; step <= 37; ++step) {
    const double t = step * 0.1;
    if (step <= 12) {
      pos.x() = 1.5 + 0.70 * t;
    }

    MultiModalMeasurement m;
    m.source = ModalitySource::kLidar;
    m.position = pos;
    m.covariance = Eigen::Matrix2d::Identity() * 0.005;
    m.confidence = 0.90;

    tracker.processMeasurements(t, {m}, nullptr);
    const auto active = tracker.getActiveTracks();

    if (step == 8) {
      ASSERT_EQ(active.size(), 1u);
      confirmed_id = active[0].track_id;
      EXPECT_FALSE(active[0].is_stationary);
    }
    if (step == 35) {
      // Stopped for > 2s: MUST still be tracked with the exact same ID and is_stationary == true!
      ASSERT_EQ(active.size(), 1u);
      EXPECT_EQ(active[0].track_id, confirmed_id);
      EXPECT_TRUE(active[0].is_stationary);
    }
  }
}

TEST(SrEkfAndMhtTest, StationaryPedestrianWithVisionConfirmsWithoutMoving)
{
  MultiModalMhtTracker tracker;

  // Immobile person standing at (2.8, 0.3) seen by Vision Body/Face + LiDAR
  for (int step = 0; step < 5; ++step) {
    const double t = step * 0.1;

    MultiModalMeasurement m_lidar;
    m_lidar.source = ModalitySource::kLidar;
    m_lidar.position = Eigen::Vector2d(2.8, 0.3);
    m_lidar.covariance = Eigen::Matrix2d::Identity() * 0.008;
    m_lidar.confidence = 0.85;
    tracker.processMeasurements(t, {m_lidar}, nullptr);

    MultiModalMeasurement m_vis;
    m_vis.source = ModalitySource::kVisionBody;
    m_vis.is_polar = true;
    m_vis.sensor_origin = Eigen::Vector2d::Zero();
    m_vis.bearing_rad = std::atan2(0.3, 2.8);
    m_vis.range_m = std::hypot(2.8, 0.3);
    m_vis.bearing_std = 0.03;
    m_vis.range_std = 0.35;
    m_vis.confidence = 0.88;
    m_vis.hri_id = "b0001";
    tracker.processMeasurements(t + 0.02, {m_vis}, nullptr);
  }

  const auto active = tracker.getActiveTracks();
  ASSERT_EQ(active.size(), 1u);
  EXPECT_EQ(active[0].hri_body_id, "b0001");
  EXPECT_TRUE(active[0].is_stationary);
}

TEST(SrEkfAndMhtTest, CrossingPedestriansMaintainDistinctIdsWithoutSwitch)
{
  MhtTrackerConfig cfg;
  cfg.association_method = AssociationMethod::kMht;
  cfg.max_global_hypotheses = 6;
  cfg.n_scan_pruning = 3;

  MultiModalMhtTracker tracker(cfg);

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

    if (step == 6) {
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

TEST(SrEkfAndMhtTest, SurvivesOcclusionBehindForegroundObstacleAndPrunesStaticWallEntry)
{
  MhtTrackerConfig cfg;
  cfg.max_visible_miss_time_sec = 0.60;
  cfg.max_occluded_Hold_time_sec = 3.00;
  cfg.min_confirmed_hits_for_occlusion = 8;
  MultiModalMhtTracker tracker(cfg);
  LaserOcclusionModel occ_model;

  const int N = 720;
  const double angle_min = -M_PI;
  const double angle_inc = 2.0 * M_PI / static_cast<double>(N);

  uint64_t original_id = 0;

  for (int step = 0; step <= 32; ++step) {
    const double t = step * 0.1;
    const Eigen::Vector2d true_pos(3.0, -0.9 + 0.55 * t);

    std::vector<float> ranges(N, std::numeric_limits<float>::infinity());
    for (int i = 0; i < N; ++i) {
      const double phi = angle_min + i * angle_inc;
      if (std::abs(phi) <= 0.15) {
        ranges[static_cast<size_t>(i)] = 1.50f;
      }
    }
    occ_model.updateScan(ranges, angle_min, M_PI, angle_inc, Eigen::Isometry2d::Identity());

    const double ped_az = std::atan2(true_pos.y(), true_pos.x());
    const bool is_occluded_now = (std::abs(ped_az) <= 0.13);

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

    if (step == 7) {
      ASSERT_EQ(active.size(), 1u);
      original_id = active[0].track_id;
    }
    if (is_occluded_now && step == 16) {
      ASSERT_EQ(active.size(), 1u);
      EXPECT_EQ(active[0].track_id, original_id);
      EXPECT_EQ(active[0].status, TrackStatus::kOccluded);
    }
  }

  const auto recovered = tracker.getActiveTracks();
  ASSERT_EQ(recovered.size(), 1u);
  EXPECT_EQ(recovered[0].track_id, original_id);
  EXPECT_EQ(recovered[0].status, TrackStatus::kConfirmed);

  // Now verify static-wall culling when an occluded track coasts into an occupied wall cell
  std::vector<int8_t> wall_grid(200 * 200, 0);
  const auto cur_pos = recovered[0].position;
  const int wx = static_cast<int>((cur_pos.x() + 5.0) / 0.05);
  const int wy = static_cast<int>((cur_pos.y() + 0.15 + 5.0) / 0.05);
  wall_grid[static_cast<size_t>(wy * 200 + wx)] = 100;

  OccupancyMapView map_view;
  map_view.width = 200;
  map_view.height = 200;
  map_view.resolution = 0.05;
  map_view.origin_x = -5.0;
  map_view.origin_y = -5.0;
  map_view.data = &wall_grid;
  map_view.occupancy_threshold = 50;

  // Force occlusion at current azimuth and advance into the wall cell
  std::vector<float> blocked_all(N, 1.0f);
  occ_model.updateScan(blocked_all, angle_min, M_PI, angle_inc, Eigen::Isometry2d::Identity());
  tracker.processMeasurements(3.5, {}, &occ_model, {map_view});
  EXPECT_TRUE(tracker.getActiveTracks().empty());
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
