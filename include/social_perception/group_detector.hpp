#ifndef SOCIAL_PERCEPTION__GROUP_DETECTOR_HPP_
#define SOCIAL_PERCEPTION__GROUP_DETECTOR_HPP_

#include <Eigen/Core>
#include <string>
#include <vector>

namespace social_perception
{

struct GroupPersonInput
{
  std::string id;
  Eigen::Vector2d position = Eigen::Vector2d::Zero();
  Eigen::Vector2d velocity = Eigen::Vector2d::Zero();
  double yaw = 0.0;
  bool has_valid_orientation = false;
};

struct DetectedSocialGroup
{
  std::string group_id;
  std::vector<std::string> member_ids;
  Eigen::Vector2d o_space_center = Eigen::Vector2d::Zero();
  double o_space_radius = 0.60;
  double p_space_radius = 1.20;
};

struct GroupDetectorConfig
{
  double max_stationary_speed = 0.25;     // Max speed (m/s) for conversing group members
  double max_member_distance = 2.20;      // Max pairwise distance (m)
  double focal_projection_dist = 0.65;    // Expected distance from person to O-Space center (m)
  double max_focal_cluster_dist = 0.75;   // Max distance from person's focal point to group O-Space center
  double max_facing_angle_err = 1.15;     // ~65 deg tolerance toward O-Space center
};

/**
 * @brief Kendon F-formation (O-Space / p-Space) detector for interacting groups of pedestrians.
 */
class GroupDetector
{
public:
  explicit GroupDetector(const GroupDetectorConfig & config = GroupDetectorConfig{})
  : config_(config) {}

  void setConfig(const GroupDetectorConfig & config) noexcept { config_ = config; }

  std::vector<DetectedSocialGroup> detectGroups(
    const std::vector<GroupPersonInput> & people) const;

private:
  GroupDetectorConfig config_;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__GROUP_DETECTOR_HPP_

