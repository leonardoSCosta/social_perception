#include "social_perception/group_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "social_perception/math_utils.hpp"

namespace social_perception
{

std::vector<DetectedSocialGroup> GroupDetector::detectGroups(
  const std::vector<GroupPersonInput> & people) const
{
  std::vector<DetectedSocialGroup> groups;
  if (people.size() < 2) {
    return groups;
  }

  // Filter stationary / slow-moving people eligible for conversational F-formations
  std::vector<size_t> candidates;
  std::vector<Eigen::Vector2d> focal_pts;
  for (size_t i = 0; i < people.size(); ++i) {
    if (!people[i].position.allFinite() || !people[i].velocity.allFinite()) {
      continue;
    }
    if (people[i].velocity.norm() > config_.max_stationary_speed) {
      continue;
    }
    candidates.push_back(i);
    if (people[i].has_valid_orientation) {
      const Eigen::Vector2d heading(std::cos(people[i].yaw), std::sin(people[i].yaw));
      focal_pts.push_back(people[i].position + config_.focal_projection_dist * heading);
    } else {
      focal_pts.push_back(people[i].position);
    }
  }

  const size_t m = candidates.size();
  if (m < 2) {
    return groups;
  }

  // Connected-components clustering over mutually compatible conversational pairs
  std::vector<bool> visited(m, false);
  int group_counter = 1;

  for (size_t a = 0; a < m; ++a) {
    if (visited[a]) {
      continue;
    }
    std::vector<size_t> cluster = {a};
    visited[a] = true;

    for (size_t q_idx = 0; q_idx < cluster.size(); ++q_idx) {
      const size_t u = cluster[q_idx];
      const auto & pu = people[candidates[u]];

      for (size_t v = 0; v < m; ++v) {
        if (visited[v]) {
          continue;
        }
        const auto & pv = people[candidates[v]];
        const double dist_uv = (pu.position - pv.position).norm();
        if (dist_uv < 0.20 || dist_uv > config_.max_member_distance) {
          continue;
        }
        const double focal_dist = (focal_pts[u] - focal_pts[v]).norm();
        if (focal_dist > config_.max_focal_cluster_dist * 1.4) {
          continue;
        }
        visited[v] = true;
        cluster.push_back(v);
      }
    }

    if (cluster.size() < 2) {
      continue;
    }

    // Compute candidate O-Space center as mean of focal points (or positions)
    Eigen::Vector2d o_center = Eigen::Vector2d::Zero();
    for (size_t idx : cluster) {
      o_center += focal_pts[idx];
    }
    o_center /= static_cast<double>(cluster.size());

    // Validate each member faces roughly toward O-Space center (when orientation is known)
    std::vector<size_t> valid_members;
    for (size_t idx : cluster) {
      const auto & p = people[candidates[idx]];
      if (p.has_valid_orientation) {
        const Eigen::Vector2d to_center = o_center - p.position;
        if (to_center.norm() > 0.08) {
          const double dir_to_center = std::atan2(to_center.y(), to_center.x());
          const double err = std::abs(shortestAngularDistance(p.yaw, dir_to_center));
          if (err > config_.max_facing_angle_err) {
            continue;
          }
        }
      }
      valid_members.push_back(idx);
    }

    if (valid_members.size() < 2) {
      continue;
    }

    // Recompute O-Space center and radii from validated members
    Eigen::Vector2d pos_mean = Eigen::Vector2d::Zero();
    Eigen::Vector2d focal_mean = Eigen::Vector2d::Zero();
    for (size_t idx : valid_members) {
      pos_mean += people[candidates[idx]].position;
      focal_mean += focal_pts[idx];
    }
    pos_mean /= static_cast<double>(valid_members.size());
    focal_mean /= static_cast<double>(valid_members.size());

    DetectedSocialGroup grp;
    char gbuf[16];
    std::snprintf(gbuf, sizeof(gbuf), "g%04d", group_counter++);
    grp.group_id = gbuf;
    grp.o_space_center = 0.5 * (pos_mean + focal_mean);

    double max_r = 0.35;
    for (size_t idx : valid_members) {
      const auto & p = people[candidates[idx]];
      grp.member_ids.push_back(p.id);
      max_r = std::max(max_r, (p.position - grp.o_space_center).norm());
    }
    grp.o_space_radius = std::clamp(max_r * 0.75, 0.35, 1.50);
    grp.p_space_radius = grp.o_space_radius + 0.55;
    groups.push_back(std::move(grp));
  }

  return groups;
}

}  // namespace social_perception

