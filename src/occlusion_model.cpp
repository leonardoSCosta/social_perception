#include "social_perception/occlusion_model.hpp"

#include <algorithm>
#include <cmath>

#include "social_perception/math_utils.hpp"

namespace social_perception
{

void LaserOcclusionModel::updateScan(
  const std::vector<float> & ranges,
  double angle_min,
  double angle_max,
  double angle_increment,
  const Eigen::Isometry2d & target_to_sensor)
{
  if (ranges.empty() || !std::isfinite(angle_min) || !std::isfinite(angle_increment) ||
      std::abs(angle_increment) < 1e-7 || !target_to_sensor.matrix().allFinite())
  {
    has_scan_ = false;
    return;
  }
  ranges_ = ranges;
  angle_min_ = angle_min;
  angle_max_ = angle_max;
  angle_increment_ = angle_increment;
  target_to_sensor_ = target_to_sensor;
  has_scan_ = true;
}

VisibilityState LaserOcclusionModel::checkVisibility(const Eigen::Vector2d & pos_target) const noexcept
{
  if (!has_scan_ || !pos_target.allFinite()) {
    return VisibilityState::kVisible;
  }

  const Eigen::Vector2d pos_sensor = target_to_sensor_ * pos_target;
  const double track_range = pos_sensor.norm();
  if (!std::isfinite(track_range) || track_range < config_.min_valid_scan_range) {
    return VisibilityState::kOutOfFov;
  }
  if (track_range > config_.max_sensor_range) {
    return VisibilityState::kOutOfFov;
  }

  const double azimuth = std::atan2(pos_sensor.y(), pos_sensor.x());
  const double a_low = std::min(angle_min_, angle_max_);
  const double a_high = std::max(angle_min_, angle_max_);
  if (azimuth < a_low || azimuth > a_high) {
    return VisibilityState::kOutOfFov;
  }

  const int center_idx = static_cast<int>(std::llround((azimuth - angle_min_) / angle_increment_));
  const int half_rays = std::max(
    1, static_cast<int>(std::ceil(config_.angular_half_window_rad / std::abs(angle_increment_))));
  const int i0 = std::clamp(center_idx - half_rays, 0, static_cast<int>(ranges_.size()) - 1);
  const int i1 = std::clamp(center_idx + half_rays, 0, static_cast<int>(ranges_.size()) - 1);

  int total_checked = 0;
  int blocked_count = 0;

  for (int i = i0; i <= i1; ++i) {
    const float raw_r = ranges_[static_cast<size_t>(i)];
    ++total_checked;
    if (!std::isfinite(raw_r)) {
      // Infinite return means free space all the way past max range -> line of sight is clear!
      continue;
    }
    if (raw_r < config_.min_valid_scan_range) {
      continue;
    }
    if (static_cast<double>(raw_r) < track_range - config_.occlusion_margin_m) {
      ++blocked_count;
    }
  }

  if (total_checked > 0 && blocked_count * 2 >= total_checked) {
    return VisibilityState::kOccluded;
  }
  return VisibilityState::kVisible;
}

}  // namespace social_perception

