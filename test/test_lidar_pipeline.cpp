#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "social_perception/lidar_pipeline.hpp"

namespace social_perception
{
namespace
{

void stampCircleIntoScan(
  double cx,
  double cy,
  double radius,
  double angle_min,
  double angle_inc,
  std::vector<float> & ranges)
{
  for (size_t i = 0; i < ranges.size(); ++i) {
    const double phi = angle_min + static_cast<double>(i) * angle_inc;
    const double dx = std::cos(phi);
    const double dy = std::sin(phi);
    const double b = -2.0 * (dx * cx + dy * cy);
    const double c = cx * cx + cy * cy - radius * radius;
    const double disc = b * b - 4.0 * c;
    if (disc >= 0.0) {
      const double t = 0.5 * (-b - std::sqrt(disc));
      if (t > 0.05 && t < ranges[i]) {
        ranges[i] = static_cast<float>(t);
      }
    }
  }
}

void stampWallSegmentIntoScan(
  const Eigen::Vector2d & a,
  const Eigen::Vector2d & b,
  double angle_min,
  double angle_inc,
  std::vector<float> & ranges)
{
  const Eigen::Vector2d s = b - a;
  for (size_t i = 0; i < ranges.size(); ++i) {
    const double phi = angle_min + static_cast<double>(i) * angle_inc;
    const Eigen::Vector2d r(std::cos(phi), std::sin(phi));
    const double denom = r.x() * s.y() - r.y() * s.x();
    if (std::abs(denom) < 1e-9) {
      continue;
    }
    const double t = (a.x() * s.y() - a.y() * s.x()) / denom;
    const double u = (a.x() * r.y() - a.y() * r.x()) / denom;
    if (t > 0.05 && u >= 0.0 && u <= 1.0 && t < ranges[i]) {
      ranges[i] = static_cast<float>(t);
    }
  }
}

TEST(LidarPipelineTest, HandlesNanInfZeroAndCollinearPointsSafely)
{
  std::vector<LaserPoint2D> collinear = {
    {1.0, 0.0, 1.0, 0.0, 0},
    {1.0, 0.05, 1.001, 0.05, 1},
    {1.0, 0.10, 1.005, 0.10, 2},
    {1.0, 0.15, 1.011, 0.15, 3},
  };
  const auto fit = LidarDetectionPipeline::fitCircleTaubin(collinear);
  EXPECT_FALSE(fit.valid);

  LidarDetectionPipeline pipeline;
  std::vector<float> bad_scan(360, std::numeric_limits<float>::infinity());
  bad_scan[10] = std::numeric_limits<float>::quiet_NaN();
  bad_scan[11] = -std::numeric_limits<float>::infinity();
  bad_scan[12] = 0.0f;
  bad_scan[13] = -2.0f;

  const auto dets = pipeline.processScan(
    bad_scan, -M_PI, 2.0 * M_PI / 360.0, 0.08, 8.0, Eigen::Isometry2d::Identity());
  EXPECT_TRUE(dets.empty());
}

TEST(LidarPipelineTest, DetectsPairedShinsAndRejectsFlatWall)
{
  const int N = 1440;
  const double angle_min = -M_PI;
  const double angle_inc = 2.0 * M_PI / static_cast<double>(N);
  std::vector<float> ranges(N, std::numeric_limits<float>::infinity());

  stampCircleIntoScan(2.20, -0.12, 0.06, angle_min, angle_inc, ranges);
  stampCircleIntoScan(2.20, +0.12, 0.06, angle_min, angle_inc, ranges);

  stampWallSegmentIntoScan({3.5, -2.0}, {3.5, -0.4}, angle_min, angle_inc, ranges);
  stampWallSegmentIntoScan({3.5, +0.4}, {3.5, +2.0}, angle_min, angle_inc, ranges);

  LidarPipelineConfig cfg;
  cfg.segmentation_method = SegmentationMethod::kJumpIepf;
  cfg.classifier_method = ClassifierMethod::kGeometricTaubin;
  cfg.enable_leg_pairing = true;

  LidarDetectionPipeline pipeline(cfg);
  const auto dets = pipeline.processScan(
    ranges, angle_min, angle_inc, 0.08, 8.0, Eigen::Isometry2d::Identity());

  ASSERT_EQ(dets.size(), 1u);
  EXPECT_TRUE(dets[0].is_paired_legs);
  EXPECT_NEAR(dets[0].position.x(), 2.20, 0.08);
  EXPECT_NEAR(dets[0].position.y(), 0.00, 0.05);
  EXPECT_GT(dets[0].confidence, 0.5);
  EXPECT_TRUE(dets[0].covariance.allFinite());
}

TEST(LidarPipelineTest, RejectsBookshelfLCornerStubsEvenWithoutStaticMap)
{
  const int N = 1800;
  const double angle_min = -M_PI;
  const double angle_inc = 2.0 * M_PI / static_cast<double>(N);
  std::vector<float> ranges(N, std::numeric_limits<float>::infinity());

  // L-shaped bookshelf: 1.8m front wall from (2.5, -1.5) to (2.5, +0.3) + short 0.12m side return
  // from (2.5, +0.3) to (2.62, +0.3) that previously got chopped into a fake single leg!
  stampWallSegmentIntoScan({2.50, -1.50}, {2.50, +0.30}, angle_min, angle_inc, ranges);
  stampWallSegmentIntoScan({2.50, +0.30}, {2.62, +0.30}, angle_min, angle_inc, ranges);

  LidarDetectionPipeline pipeline;
  const auto dets = pipeline.processScan(
    ranges, angle_min, angle_inc, 0.08, 8.0, Eigen::Isometry2d::Identity());
  EXPECT_TRUE(dets.empty());
}

TEST(LidarPipelineTest, InflatesTangentialCovarianceUnderRobotRotation)
{
  const int N = 1440;
  const double angle_min = -M_PI;
  const double angle_inc = 2.0 * M_PI / static_cast<double>(N);
  std::vector<float> ranges(N, std::numeric_limits<float>::infinity());

  // Paired legs along +X at (3.5m, 0.0m) -> radial is X, tangential is Y
  stampCircleIntoScan(3.50, -0.12, 0.06, angle_min, angle_inc, ranges);
  stampCircleIntoScan(3.50, +0.12, 0.06, angle_min, angle_inc, ranges);

  LidarDetectionPipeline pipeline;
  EgoMotionState still_ego{Eigen::Vector2d::Zero(), 0.0, 0.0};
  EgoMotionState spinning_ego{Eigen::Vector2d::Zero(), 0.2, 0.8};

  const auto dets_still = pipeline.processScan(
    ranges, angle_min, angle_inc, 0.08, 8.0, Eigen::Isometry2d::Identity(), {}, nullptr, &still_ego);
  const auto dets_spin = pipeline.processScan(
    ranges, angle_min, angle_inc, 0.08, 8.0, Eigen::Isometry2d::Identity(), {}, nullptr, &spinning_ego);

  ASSERT_EQ(dets_still.size(), 1u);
  ASSERT_EQ(dets_spin.size(), 1u);
  // Tangential variance (Y-Y at azimuth 0) must increase substantially under fast robot spin!
  EXPECT_GT(dets_spin[0].covariance(1, 1), dets_still[0].covariance(1, 1) * 2.0);
  EXPECT_GT(dets_spin[0].covariance(1, 1), dets_spin[0].covariance(0, 0));
}

TEST(LidarPipelineTest, StaticMapFilterSuppressesMapPillars)
{
  const int N = 1080;
  const double angle_min = -M_PI;
  const double angle_inc = 2.0 * M_PI / static_cast<double>(N);
  std::vector<float> ranges(N, std::numeric_limits<float>::infinity());

  stampCircleIntoScan(1.80, 1.00, 0.07, angle_min, angle_inc, ranges);

  std::vector<int8_t> map_data(100 * 100, 0);
  const int mx = static_cast<int>(1.80 / 0.05);
  const int my = static_cast<int>(1.00 / 0.05);
  map_data[static_cast<size_t>(my * 100 + mx)] = 100;

  OccupancyMapView view;
  view.width = 100;
  view.height = 100;
  view.resolution = 0.05;
  view.origin_x = 0.0;
  view.origin_y = 0.0;
  view.data = &map_data;
  view.occupancy_threshold = 50;

  LidarDetectionPipeline pipeline;
  const auto dets = pipeline.processScan(
    ranges, angle_min, angle_inc, 0.08, 8.0, Eigen::Isometry2d::Identity(), {view});
  EXPECT_TRUE(dets.empty());
}

}  // namespace
}  // namespace social_perception
