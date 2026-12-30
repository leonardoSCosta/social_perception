#include "social_perception/point_cluster_locker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

#include "social_perception/math_utils.hpp"

namespace social_perception
{

PointClusterLocker::PointClusterLocker(const PointClusterLockConfig & config)
{
  setConfig(config);
}

void PointClusterLocker::setConfig(const PointClusterLockConfig & config) noexcept
{
  config_ = config;
  LidarPipelineConfig wcfg;
  wcfg.min_range = 0.08;
  wcfg.max_range = std::max(1.0, config_.max_lock_range_m + 1.0);
  wcfg.use_static_map_filter = true;
  wcfg.map_inflation_radius = std::max(0.0, config_.map_inflation_radius_m);
  wcfg.segmentation_method = SegmentationMethod::kJumpIepf;
  wcfg.wall_line_min_length = std::max(0.20, config_.wall_line_min_length_m);
  wcfg.wall_line_max_residual = std::max(0.005, config_.wall_line_max_residual_m);
  wcfg.reject_wall_corner_stubs = true;
  wcfg.min_cluster_points = 1;
  wcfg.max_cluster_points = std::max(500, config_.max_points * 2);
  wcfg.ego_motion_sync_tolerance_s = config_.ego_motion_sync_tolerance_s;
  wall_filter_pipeline_.setConfig(wcfg);
}

double PointClusterLocker::estimateDiameter(const std::vector<Eigen::Vector2d> & pts) noexcept
{
  if (pts.size() < 2) {
    return 0.0;
  }
  // 2-pass furthest-point sweep in O(N)
  size_t idx_a = 0;
  double best_d2 = -1.0;
  for (size_t i = 1; i < pts.size(); ++i) {
    const double d2 = (pts[i] - pts[0]).squaredNorm();
    if (d2 > best_d2) {
      best_d2 = d2;
      idx_a = i;
    }
  }
  double max_d2 = 0.0;
  for (size_t i = 0; i < pts.size(); ++i) {
    const double d2 = (pts[i] - pts[idx_a]).squaredNorm();
    if (d2 > max_d2) {
      max_d2 = d2;
    }
  }
  return std::sqrt(max_d2);
}

Eigen::Vector2d PointClusterLocker::computeVoxelizedCentroid(
  const std::vector<Eigen::Vector2d> & pts) const
{
  if (pts.empty()) {
    return Eigen::Vector2d::Zero();
  }
  const double leaf = std::max(0.005, config_.voxel_leaf_size_m);
  const double inv_leaf = 1.0 / leaf;

  struct VoxelAccum
  {
    Eigen::Vector2d sum = Eigen::Vector2d::Zero();
    int count = 0;
  };
  std::unordered_map<int64_t, VoxelAccum> voxels;
  voxels.reserve(pts.size());

  for (const auto & p : pts) {
    const int64_t ix = static_cast<int64_t>(std::floor(p.x() * inv_leaf));
    const int64_t iy = static_cast<int64_t>(std::floor(p.y() * inv_leaf));
    const int64_t key = (ix << 32) ^ (iy & 0xffffffffLL);
    auto & acc = voxels[key];
    acc.sum += p;
    ++acc.count;
  }

  Eigen::Vector2d mean = Eigen::Vector2d::Zero();
  for (const auto & kv : voxels) {
    mean += kv.second.sum / static_cast<double>(kv.second.count);
  }
  return mean / static_cast<double>(voxels.size());
}

std::vector<LockClusterResult> PointClusterLocker::extractLockedClusters(
  const std::vector<LaserPoint2D> & valid_pts,
  const std::vector<LockTrackTarget> & targets,
  const std::vector<OccupancyMapView> & static_maps,
  const EgoMotionState & ego_motion) const
{
  std::vector<LockClusterResult> results;
  if (!config_.enabled || targets.empty()) {
    return results;
  }

  results.resize(targets.size());
  std::vector<double> eff_radii(targets.size(), config_.personal_zone_radius_m);
  for (size_t ti = 0; ti < targets.size(); ++ti) {
    results[ti].track_id = targets[ti].track_id;
    results[ti].name = targets[ti].name;
    const double expanded =
      config_.personal_zone_radius_m +
      std::max(0.0, config_.uncertainty_expansion_gain) * std::max(0.0, targets[ti].pos_std);
    eff_radii[ti] = std::clamp(
      expanded, config_.personal_zone_radius_m,
      std::max(config_.personal_zone_radius_m, config_.max_gate_radius_m));
    results[ti].effective_gate_radius_m = eff_radii[ti];
  }

  const std::vector<LaserPoint2D> fg_pts =
    wall_filter_pipeline_.extractForegroundLaserPoints(valid_pts, static_maps);
  if (fg_pts.empty()) {
    return results;
  }

  // Voronoi partition: assign each foreground point inside any gate to the nearest predicted track
  std::vector<std::vector<LaserPoint2D>> gated_pts(targets.size());
  for (const auto & lp : fg_pts) {
    const Eigen::Vector2d pt(lp.x, lp.y);
    if (!pt.allFinite()) {
      continue;
    }
    int best_ti = -1;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (size_t ti = 0; ti < targets.size(); ++ti) {
      if (!targets[ti].predicted_pos.allFinite()) {
        continue;
      }
      const double d2 = (pt - targets[ti].predicted_pos).squaredNorm();
      const double r = eff_radii[ti];
      if (d2 <= r * r && d2 < best_d2) {
        best_d2 = d2;
        best_ti = static_cast<int>(ti);
      }
    }
    if (best_ti >= 0) {
      gated_pts[static_cast<size_t>(best_ti)].push_back(lp);
    }
  }

  const double euclid_d2 =
    std::max(0.05, config_.euclidean_cluster_dist_m) *
    std::max(0.05, config_.euclidean_cluster_dist_m);

  for (size_t ti = 0; ti < targets.size(); ++ti) {
    auto & res = results[ti];
    const auto & pts = gated_pts[ti];
    if (pts.empty()) {
      res.status = LockClusterStatus::kTooFewPoints;
      continue;
    }

    // Seed Euclidean connected-component from the point closest to the predicted track center
    size_t seed_idx = 0;
    double seed_d2 =
      (Eigen::Vector2d(pts[0].x, pts[0].y) - targets[ti].predicted_pos).squaredNorm();
    for (size_t i = 1; i < pts.size(); ++i) {
      const double d2 =
        (Eigen::Vector2d(pts[i].x, pts[i].y) - targets[ti].predicted_pos).squaredNorm();
      if (d2 < seed_d2) {
        seed_d2 = d2;
        seed_idx = i;
      }
    }

    std::vector<bool> visited(pts.size(), false);
    std::queue<size_t> q;
    q.push(seed_idx);
    visited[seed_idx] = true;

    std::vector<Eigen::Vector2d> cluster;
    std::vector<int> cluster_indices;
    cluster.reserve(pts.size());
    cluster_indices.reserve(pts.size());
    while (!q.empty()) {
      const size_t u = q.front();
      q.pop();
      const Eigen::Vector2d pu(pts[u].x, pts[u].y);
      cluster.push_back(pu);
      if (pts[u].scan_index >= 0) {
        cluster_indices.push_back(pts[u].scan_index);
      }

      for (size_t v = 0; v < pts.size(); ++v) {
        if (!visited[v]) {
          const Eigen::Vector2d pv(pts[v].x, pts[v].y);
          if ((pu - pv).squaredNorm() <= euclid_d2) {
            visited[v] = true;
            q.push(v);
          }
        }
      }
    }

    res.raw_point_count = static_cast<int>(cluster.size());
    res.diameter_m = estimateDiameter(cluster);
    res.cluster_points = std::move(cluster);
    res.cluster_scan_indices = std::move(cluster_indices);

    if (res.raw_point_count > config_.max_points ||
        res.diameter_m > config_.max_cluster_diameter_m)
    {
      res.status = LockClusterStatus::kTooManyPointsOrWide;
      continue;
    }

    if (res.raw_point_count < config_.min_points) {
      res.status = LockClusterStatus::kTooFewPoints;
      continue;
    }

    res.centroid = computeVoxelizedCentroid(res.cluster_points);
    const double sensor_range = (res.centroid - ego_motion.sensor_origin_target).norm();
    if (!res.centroid.allFinite() || sensor_range > config_.max_lock_range_m) {
      res.status = LockClusterStatus::kTooFewPoints;
      continue;
    }

    res.covariance = wall_filter_pipeline_.computeEgoMotionAwareCovariance(
      res.centroid, config_.lock_pos_std_m, ego_motion);
    res.status = LockClusterStatus::kValid;
  }

  return results;
}

std::vector<VisionGuidedCluster> PointClusterLocker::extractClustersInBearingCones(
  const std::vector<LaserPoint2D> & valid_pts,
  const std::vector<VisionBearingCone> & cones,
  const std::vector<Eigen::Vector2d> & exclude_centers,
  double exclude_radius_m,
  double angular_margin_rad,
  const std::vector<OccupancyMapView> & static_maps,
  const EgoMotionState & ego_motion) const
{
  std::vector<VisionGuidedCluster> out;
  if (cones.empty() || valid_pts.empty()) {
    return out;
  }

  const std::vector<Eigen::Vector2d> fg_pts =
    wall_filter_pipeline_.extractForegroundPoints(valid_pts, static_maps);
  if (fg_pts.empty()) {
    return out;
  }

  const double euclid_d2 =
    std::max(0.05, config_.euclidean_cluster_dist_m) *
    std::max(0.05, config_.euclidean_cluster_dist_m);
  const double excl_r2 = std::max(0.0, exclude_radius_m) * std::max(0.0, exclude_radius_m);
  const double margin = std::max(0.0, angular_margin_rad);
  const double max_range = std::max(1.0, config_.max_lock_range_m);

  for (const auto & cone : cones) {
    if (!cone.sensor_origin.allFinite() || !std::isfinite(cone.bearing_rad)) {
      continue;
    }
    const double max_ang = std::clamp(cone.half_angle_rad + margin, 0.04, 0.60);

    std::vector<Eigen::Vector2d> sector_pts;
    for (const auto & pt : fg_pts) {
      if (!pt.allFinite()) {
        continue;
      }
      const Eigen::Vector2d rel = pt - cone.sensor_origin;
      const double r = rel.norm();
      if (r < 0.30 || r > max_range) {
        continue;
      }
      const double pt_bearing = std::atan2(rel.y(), rel.x());
      if (std::abs(shortestAngularDistance(cone.bearing_rad, pt_bearing)) > max_ang) {
        continue;
      }
      bool excluded = false;
      for (const auto & ex : exclude_centers) {
        if ((pt - ex).squaredNorm() <= excl_r2) {
          excluded = true;
          break;
        }
      }
      if (!excluded) {
        sector_pts.push_back(pt);
      }
    }

    if (static_cast<int>(sector_pts.size()) < config_.min_points) {
      continue;
    }

    // Euclidean connected components inside the angular cone
    std::vector<bool> visited(sector_pts.size(), false);
    bool found_best = false;
    double best_score = std::numeric_limits<double>::infinity();
    VisionGuidedCluster best_cluster;

    for (size_t i = 0; i < sector_pts.size(); ++i) {
      if (visited[i]) {
        continue;
      }
      std::queue<size_t> q;
      q.push(i);
      visited[i] = true;

      std::vector<Eigen::Vector2d> comp;
      while (!q.empty()) {
        const size_t u = q.front();
        q.pop();
        comp.push_back(sector_pts[u]);
        for (size_t v = 0; v < sector_pts.size(); ++v) {
          if (!visited[v] && (sector_pts[u] - sector_pts[v]).squaredNorm() <= euclid_d2) {
            visited[v] = true;
            q.push(v);
          }
        }
      }

      const int n_pts = static_cast<int>(comp.size());
      if (n_pts < config_.min_points || n_pts > config_.max_points) {
        continue;
      }
      const double diam = estimateDiameter(comp);
      if (diam > config_.max_cluster_diameter_m) {
        continue;
      }

      const Eigen::Vector2d centroid = computeVoxelizedCentroid(comp);
      if (!centroid.allFinite()) {
        continue;
      }
      const Eigen::Vector2d rel_c = centroid - cone.sensor_origin;
      const double r_c = rel_c.norm();
      if (r_c < 0.30 || r_c > max_range) {
        continue;
      }
      const double ang_err = std::abs(
        shortestAngularDistance(cone.bearing_rad, std::atan2(rel_c.y(), rel_c.x())));
      // Prefer clusters closest to cone center (and slightly prefer nearer foreground occluder)
      const double score = ang_err * 6.0 + 0.15 * r_c;
      if (score < best_score) {
        best_score = score;
        found_best = true;
        best_cluster.hri_body_id = cone.hri_body_id;
        best_cluster.centroid = centroid;
        best_cluster.covariance = wall_filter_pipeline_.computeEgoMotionAwareCovariance(
          centroid, std::max(0.08, config_.lock_pos_std_m), ego_motion);
        best_cluster.range_m = r_c;
        best_cluster.diameter_m = diam;
        best_cluster.raw_point_count = n_pts;
        best_cluster.confidence = std::clamp(0.55 + 0.35 * cone.confidence, 0.50, 0.90);
      }
    }

    if (found_best) {
      out.push_back(std::move(best_cluster));
    }
  }

  return out;
}

std::vector<int> PointClusterLocker::computePedestrianScanMaskIndices(
  const std::vector<LaserPoint2D> & valid_pts,
  const std::vector<LockClusterResult> & lock_results,
  const std::vector<Eigen::Vector2d> & confirmed_hard_positions,
  double fallback_mask_radius_m,
  const std::vector<OccupancyMapView> & static_maps) const
{
  std::unordered_set<int> masked;

  for (const auto & lr : lock_results) {
    if (lr.status != LockClusterStatus::kValid) {
      continue;
    }
    for (int idx : lr.cluster_scan_indices) {
      if (idx >= 0) {
        masked.insert(idx);
      }
    }
  }

  if (!confirmed_hard_positions.empty() && fallback_mask_radius_m > 0.0 && !valid_pts.empty()) {
    const double r2 = fallback_mask_radius_m * fallback_mask_radius_m;
    const std::vector<LaserPoint2D> fg_pts =
      wall_filter_pipeline_.extractForegroundLaserPoints(valid_pts, static_maps);
    for (const auto & lp : fg_pts) {
      if (lp.scan_index < 0) {
        continue;
      }
      const Eigen::Vector2d pt(lp.x, lp.y);
      if (!pt.allFinite()) {
        continue;
      }
      for (const auto & pos : confirmed_hard_positions) {
        if (pos.allFinite() && (pt - pos).squaredNorm() <= r2) {
          masked.insert(lp.scan_index);
          break;
        }
      }
    }
  }

  std::vector<int> out(masked.begin(), masked.end());
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace social_perception

