#ifndef SOCIAL_PERCEPTION__OCCLUSION_MODEL_HPP_
#define SOCIAL_PERCEPTION__OCCLUSION_MODEL_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>

namespace social_perception
{

enum class VisibilityState
{
  kVisible = 0,
  kOccluded = 1,
  kOutOfFov = 2
};

struct OcclusionConfig
{
  double occlusion_margin_m = 0.25;     // Foreground ray shorter than track_range - margin => occluded
  double angular_half_window_rad = 0.04; // Cone around track azimuth to inspect rays
  double min_valid_scan_range = 0.08;
  double max_sensor_range = 7.50;
};

/**
 * @brief Lightweight O(1) polar raycasting occlusion checker built from the latest 2D LaserScan.
 */
class LaserOcclusionModel
{
public:
  explicit LaserOcclusionModel(const OcclusionConfig & config = OcclusionConfig{})
  : config_(config) {}

  void setConfig(const OcclusionConfig & config) noexcept { config_ = config; }
  const OcclusionConfig & getConfig() const noexcept { return config_; }

  void updateScan(
    const std::vector<float> & ranges,
    double angle_min,
    double angle_max,
    double angle_increment,
    const Eigen::Isometry2d & target_to_sensor);

  bool hasScan() const noexcept { return has_scan_; }

  VisibilityState checkVisibility(const Eigen::Vector2d & pos_target) const noexcept;

private:
  OcclusionConfig config_;
  std::vector<float> ranges_;
  double angle_min_ = -3.14159;
  double angle_max_ = 3.14159;
  double angle_increment_ = 0.01;
  Eigen::Isometry2d target_to_sensor_ = Eigen::Isometry2d::Identity();
  bool has_scan_ = false;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__OCCLUSION_MODEL_HPP_

