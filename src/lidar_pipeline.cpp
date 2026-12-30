#include "social_perception/lidar_pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>

#include "opencv2/core.hpp"
#include "social_perception/math_utils.hpp"

namespace social_perception
{

LidarDetectionPipeline::LidarDetectionPipeline(const LidarPipelineConfig & config)
: config_(config)
{
  if (!config_.cnn_onnx_model_path.empty()) {
    loadOnnxModel(config_.cnn_onnx_model_path);
  }
}

void LidarDetectionPipeline::setConfig(const LidarPipelineConfig & config)
{
  const bool reload_model =
    (config.cnn_onnx_model_path != config_.cnn_onnx_model_path) &&
    !config.cnn_onnx_model_path.empty();
  config_ = config;
  if (reload_model) {
    loadOnnxModel(config_.cnn_onnx_model_path);
  }
}

bool LidarDetectionPipeline::loadOnnxModel(const std::string & model_path)
{
  cnn_loaded_ = false;
  if (model_path.empty() || !std::filesystem::exists(model_path)) {
    return false;
  }
  try {
    cnn_net_ = cv::dnn::readNetFromONNX(model_path);
    cnn_net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    cnn_net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    cnn_loaded_ = !cnn_net_.empty();
  } catch (const cv::Exception &) {
    cnn_loaded_ = false;
  }
  return cnn_loaded_;
}

CircleFitResult LidarDetectionPipeline::fitCircleTaubin(
  const std::vector<LaserPoint2D> & pts) noexcept
{
  CircleFitResult res;
  const size_t n = pts.size();
  if (n < 3) {
    return res;
  }

  double mean_x = 0.0;
  double mean_y = 0.0;
  for (const auto & p : pts) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      return res;
    }
    mean_x += p.x;
    mean_y += p.y;
  }
  mean_x /= static_cast<double>(n);
  mean_y /= static_cast<double>(n);

  double mxx = 0.0, myy = 0.0, mxy = 0.0, mxz = 0.0, myz = 0.0, mzz = 0.0;
  for (const auto & p : pts) {
    const double xi = p.x - mean_x;
    const double yi = p.y - mean_y;
    const double zi = xi * xi + yi * yi;
    mxx += xi * xi;
    myy += yi * yi;
    mxy += xi * yi;
    mxz += xi * zi;
    myz += yi * zi;
    mzz += zi * zi;
  }
  const double inv_n = 1.0 / static_cast<double>(n);
  mxx *= inv_n;
  myy *= inv_n;
  mxy *= inv_n;
  mxz *= inv_n;
  myz *= inv_n;
  mzz *= inv_n;

  const double mz = mxx + myy;
  if (mz < 1e-10) {
    return res;
  }

  const double cov_xy = mxx * myy - mxy * mxy;
  const double var_z = mzz - mz * mz;
  const double a3 = 4.0 * mz;
  const double a2 = -3.0 * mz * mz - mzz;
  const double a1 = var_z * mz + 4.0 * cov_xy * mz - mxz * mxz - myz * myz;
  const double a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy;

  if (!std::isfinite(a0) || !std::isfinite(a1) || !std::isfinite(a2) || !std::isfinite(a3)) {
    return res;
  }

  double x = 0.0;
  double y = a0;
  for (int iter = 0; iter < 12; ++iter) {
    const double dy = a1 + x * (2.0 * a2 + x * 3.0 * a3);
    if (std::abs(dy) < 1e-14) {
      break;
    }
    const double x_next = std::max(0.0, x - y / dy);
    const double y_next = a0 + x_next * (a1 + x_next * (a2 + x_next * a3));
    if (std::abs(x_next - x) < 1e-12 || std::abs(y_next) >= std::abs(y)) {
      x = x_next;
      break;
    }
    x = x_next;
    y = y_next;
  }

  const double det = x * x - x * mz + cov_xy;
  if (!std::isfinite(det) || std::abs(det) < 1e-10) {
    return res;
  }

  const double cx_local = (mxz * (myy - x) - myz * mxy) / (2.0 * det);
  const double cy_local = (myz * (mxx - x) - mxz * mxy) / (2.0 * det);
  const double r_sq = cx_local * cx_local + cy_local * cy_local + mz;
  if (!std::isfinite(r_sq) || r_sq <= 1e-8 || r_sq > 25.0) {
    return res;
  }

  res.center_x = cx_local + mean_x;
  res.center_y = cy_local + mean_y;
  res.radius = std::sqrt(r_sq);

  double sq_err = 0.0;
  for (const auto & p : pts) {
    const double d = std::hypot(p.x - res.center_x, p.y - res.center_y) - res.radius;
    sq_err += d * d;
  }
  res.rmse = std::sqrt(sq_err * inv_n);
  res.valid = std::isfinite(res.center_x) && std::isfinite(res.center_y) &&
              std::isfinite(res.radius) && std::isfinite(res.rmse);
  return res;
}

bool LidarDetectionPipeline::isNearStaticObstacle(
  const Eigen::Vector2d & pt_target,
  const OccupancyMapView & map_view,
  double inflation_radius) noexcept
{
  if (!map_view.data || map_view.width <= 0 || map_view.height <= 0 ||
      map_view.resolution <= 1e-6 || !pt_target.allFinite())
  {
    return false;
  }

  const Eigen::Vector2d pt_map = map_view.target_to_map * pt_target;
  const int mx = static_cast<int>(std::floor((pt_map.x() - map_view.origin_x) / map_view.resolution));
  const int my = static_cast<int>(std::floor((pt_map.y() - map_view.origin_y) / map_view.resolution));

  if (mx < 0 || mx >= map_view.width || my < 0 || my >= map_view.height) {
    return false;
  }

  const int pad_cells = std::max(0, static_cast<int>(std::ceil(inflation_radius / map_view.resolution)));
  const double r_sq = inflation_radius * inflation_radius;

  for (int dy = -pad_cells; dy <= pad_cells; ++dy) {
    const int ny = my + dy;
    if (ny < 0 || ny >= map_view.height) {
      continue;
    }
    for (int dx = -pad_cells; dx <= pad_cells; ++dx) {
      const int nx = mx + dx;
      if (nx < 0 || nx >= map_view.width) {
        continue;
      }
      const double cell_dist_sq =
        (dx * map_view.resolution) * (dx * map_view.resolution) +
        (dy * map_view.resolution) * (dy * map_view.resolution);
      if (pad_cells > 0 && cell_dist_sq > r_sq + map_view.resolution * map_view.resolution) {
        continue;
      }
      const size_t idx = static_cast<size_t>(ny) * static_cast<size_t>(map_view.width) +
                         static_cast<size_t>(nx);
      if (idx < map_view.data->size()) {
        const int8_t val = (*map_view.data)[idx];
        if (val >= map_view.occupancy_threshold) {
          return true;
        }
      }
    }
  }
  return false;
}

void LidarDetectionPipeline::splitIepfRecursive(
  const std::vector<LaserPoint2D> & segment,
  size_t first,
  size_t last,
  std::vector<std::vector<LaserPoint2D>> & out_subsegments,
  std::vector<RejectedWallSegment> & out_rejected_walls) const
{
  if (last <= first) {
    return;
  }
  const size_t count = last - first + 1;
  if (count < static_cast<size_t>(config_.min_cluster_points)) {
    return;
  }

  const auto & p_start = segment[first];
  const auto & p_end = segment[last];
  const double vx = p_end.x - p_start.x;
  const double vy = p_end.y - p_start.y;
  const double chord_len = std::hypot(vx, vy);

  double max_dev = 0.0;
  size_t split_idx = first;

  if (chord_len > 1e-6) {
    for (size_t i = first + 1; i < last; ++i) {
      const double dev =
        std::abs(vy * segment[i].x - vx * segment[i].y + p_end.x * p_start.y - p_end.y * p_start.x) /
        chord_len;
      if (dev > max_dev) {
        max_dev = dev;
        split_idx = i;
      }
    }
  }

  const double eff_max_width =
    config_.allow_sim_cylinder_clusters
      ? std::max(config_.max_leg_width, config_.sim_cylinder_max_width)
      : config_.max_leg_width;

  // Split L-corners or wide multi-object blobs (even if the corner stub has 2-3 rays)
  if (max_dev > config_.iepf_split_threshold && chord_len > eff_max_width &&
      split_idx > first && split_idx < last)
  {
    splitIepfRecursive(segment, first, split_idx, out_subsegments, out_rejected_walls);
    splitIepfRecursive(segment, split_idx, last, out_subsegments, out_rejected_walls);
    return;
  }

  // Reject long flat wall/bookshelf segments and record their endpoints to suppress L-corner stubs
  if (chord_len >= config_.wall_line_min_length && max_dev <= config_.wall_line_max_residual) {
    out_rejected_walls.push_back({p_start, p_end});
    return;
  }

  out_subsegments.emplace_back(
    segment.begin() + static_cast<std::ptrdiff_t>(first),
    segment.begin() + static_cast<std::ptrdiff_t>(last + 1));
}

bool LidarDetectionPipeline::isAttachedToRejectedWall(
  const std::vector<LaserPoint2D> & subseg,
  const std::vector<RejectedWallSegment> & rejected_walls) const noexcept
{
  if (!config_.reject_wall_corner_stubs || subseg.empty() || rejected_walls.empty()) {
    return false;
  }

  const auto & a = subseg.front();
  const auto & b = subseg.back();

  auto nearWallEndpoint = [this](const LaserPoint2D & pt, const LaserPoint2D & wp) -> bool {
    const int idx_diff = std::abs(pt.scan_index - wp.scan_index);
    if (idx_diff > config_.wall_corner_index_margin) {
      return false;
    }
    return std::hypot(pt.x - wp.x, pt.y - wp.y) <= config_.wall_corner_dist_margin;
  };

  for (const auto & w : rejected_walls) {
    if (nearWallEndpoint(a, w.start_pt) || nearWallEndpoint(a, w.end_pt) ||
        nearWallEndpoint(b, w.start_pt) || nearWallEndpoint(b, w.end_pt))
    {
      return true;
    }
  }
  return false;
}

bool LidarDetectionPipeline::isClusterOnStaticMap(
  const std::vector<LaserPoint2D> & subseg,
  const std::vector<OccupancyMapView> & static_maps) const noexcept
{
  if (!config_.use_static_map_filter || static_maps.empty() || subseg.empty()) {
    return false;
  }

  // Test cluster front, middle, back, and centroid against static map / keepout mask
  Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
  for (const auto & p : subseg) {
    centroid.x() += p.x;
    centroid.y() += p.y;
  }
  centroid /= static_cast<double>(subseg.size());

  const Eigen::Vector2d probes[4] = {
    centroid,
    Eigen::Vector2d(subseg.front().x, subseg.front().y),
    Eigen::Vector2d(subseg[subseg.size() / 2].x, subseg[subseg.size() / 2].y),
    Eigen::Vector2d(subseg.back().x, subseg.back().y),
  };

  for (const auto & m : static_maps) {
    for (const auto & pt : probes) {
      if (isNearStaticObstacle(pt, m, config_.map_inflation_radius)) {
        return true;
      }
    }
  }
  return false;
}

Eigen::Matrix2d LidarDetectionPipeline::computeEgoMotionAwareCovariance(
  const Eigen::Vector2d & pos_target,
  double base_std,
  const EgoMotionState & ego_motion) const noexcept
{
  const double bvar = std::max(1e-4, base_std * base_std);
  const double tau = std::max(0.0, config_.ego_motion_sync_tolerance_s);
  const double v_lin = std::isfinite(ego_motion.linear_speed) ? std::abs(ego_motion.linear_speed) : 0.0;
  const double w_ang = std::isfinite(ego_motion.angular_speed) ? std::abs(ego_motion.angular_speed) : 0.0;

  const Eigen::Vector2d rel = pos_target - ego_motion.sensor_origin_target;
  const double r = rel.norm();
  if (!std::isfinite(r) || r < 1e-3 || (v_lin < 1e-3 && w_ang < 1e-3)) {
    return Eigen::Matrix2d::Identity() * bvar;
  }

  const double phi = std::atan2(rel.y(), rel.x());
  const double c = std::cos(phi);
  const double s = std::sin(phi);
  Eigen::Matrix2d R_rot;
  R_rot << c, -s,
           s,  c;

  const double var_rad = bvar + std::pow(v_lin * tau, 2.0);
  const double var_tan = bvar + std::pow(r * w_ang * tau, 2.0) + std::pow(0.5 * v_lin * tau, 2.0);

  Eigen::DiagonalMatrix<double, 2> D(var_rad, var_tan);
  return ensureBoundedSPD2x2(R_rot * D * R_rot.transpose(), 1e-4, 4.0);
}

LegClusterCandidate LidarDetectionPipeline::evaluateCluster(
  const std::vector<LaserPoint2D> & pts,
  const std::vector<float> & raw_ranges) const
{
  LegClusterCandidate cand;
  cand.points = pts;
  cand.num_points = static_cast<int>(pts.size());
  if (pts.empty()) {
    return cand;
  }

  Eigen::Vector2d sum = Eigen::Vector2d::Zero();
  for (const auto & p : pts) {
    sum.x() += p.x;
    sum.y() += p.y;
  }
  cand.center = sum / static_cast<double>(pts.size());
  cand.width = std::hypot(pts.back().x - pts.front().x, pts.back().y - pts.front().y);

  if (cand.width > 1e-6 && pts.size() >= 3) {
    const double vx = pts.back().x - pts.front().x;
    const double vy = pts.back().y - pts.front().y;
    for (size_t i = 1; i + 1 < pts.size(); ++i) {
      const double dev = std::abs(
        vy * pts[i].x - vx * pts[i].y + pts.back().x * pts.front().y - pts.back().y * pts.front().x) /
        cand.width;
      cand.line_max_deviation = std::max(cand.line_max_deviation, dev);
    }
  }

  // Boundary jump / shadow check: a free-standing leg has background rays farther behind it (or inf)
  int jumps_behind = 0;
  if (!raw_ranges.empty()) {
    const int min_idx = std::min(pts.front().scan_index, pts.back().scan_index);
    const int max_idx = std::max(pts.front().scan_index, pts.back().scan_index);
    const double edge_r_low =
      (pts.front().scan_index <= pts.back().scan_index) ? pts.front().range : pts.back().range;
    const double edge_r_high =
      (pts.front().scan_index <= pts.back().scan_index) ? pts.back().range : pts.front().range;

    const int idx_left = min_idx - 1;
    const int idx_right = max_idx + 1;
    if (idx_left >= 0 && static_cast<size_t>(idx_left) < raw_ranges.size()) {
      const float r_neighbor = raw_ranges[static_cast<size_t>(idx_left)];
      if (!std::isfinite(r_neighbor) || r_neighbor > edge_r_low + 0.14) {
        ++jumps_behind;
      }
    } else {
      ++jumps_behind;
    }
    if (idx_right >= 0 && static_cast<size_t>(idx_right) < raw_ranges.size()) {
      const float r_neighbor = raw_ranges[static_cast<size_t>(idx_right)];
      if (!std::isfinite(r_neighbor) || r_neighbor > edge_r_high + 0.14) {
        ++jumps_behind;
      }
    } else {
      ++jumps_behind;
    }
  } else {
    jumps_behind = 2;
  }
  cand.boundary_jump_score = 0.5 * static_cast<double>(jumps_behind);

  const double eff_max_r =
    config_.allow_sim_cylinder_clusters
      ? std::max(config_.max_circle_radius, config_.sim_cylinder_max_radius)
      : config_.max_circle_radius;

  const CircleFitResult circle = fitCircleTaubin(pts);
  if (circle.valid) {
    cand.fitted_radius = circle.radius;
    cand.circle_rmse = circle.rmse;
    if (circle.radius >= config_.min_circle_radius && circle.radius <= eff_max_r &&
        std::hypot(circle.center_x - cand.center.x(), circle.center_y - cand.center.y()) < eff_max_r)
    {
      cand.center = Eigen::Vector2d(circle.center_x, circle.center_y);
    }
  }

  return cand;
}

double LidarDetectionPipeline::scoreGeometricTaubin(const LegClusterCandidate & cand) const noexcept
{
  if (cand.num_points < config_.min_cluster_points ||
      cand.num_points > config_.max_cluster_points)
  {
    return 0.0;
  }

  const double eff_max_w =
    config_.allow_sim_cylinder_clusters
      ? std::max(config_.max_leg_width, config_.sim_cylinder_max_width)
      : config_.max_leg_width;
  const double eff_max_r =
    config_.allow_sim_cylinder_clusters
      ? std::max(config_.max_circle_radius, config_.sim_cylinder_max_radius)
      : config_.max_circle_radius;

  if (cand.width < config_.min_leg_width || cand.width > eff_max_w) {
    return 0.0;
  }

  // Free-standing objects must detach from background on at least one side
  if (cand.boundary_jump_score < 0.49) {
    return 0.0;
  }

  const double width_mid = (config_.allow_sim_cylinder_clusters && cand.width > config_.max_leg_width)
                             ? 0.36
                             : 0.11;
  const double width_span = std::max(0.06, eff_max_w - width_mid);
  const double width_score = std::clamp(
    1.0 - std::abs(cand.width - width_mid) / (width_span * 1.30), 0.15, 1.0);

  double circle_score = 0.35;
  if (cand.fitted_radius > 0.0) {
    if (cand.fitted_radius >= config_.min_circle_radius &&
        cand.fitted_radius <= eff_max_r &&
        cand.circle_rmse <= config_.max_circle_rmse)
    {
      const double rmse_ratio = cand.circle_rmse / std::max(1e-4, config_.max_circle_rmse);
      circle_score = std::clamp(1.0 - 0.5 * rmse_ratio, 0.5, 1.0);
    } else if (cand.fitted_radius > eff_max_r * 2.2 && cand.width > 0.16) {
      // Close-range frontal shin/shoe profiles (~25-32cm, ~140 pts) look nearly flat:
      // accept if strictly detached from background on BOTH edges, otherwise suppress.
      if (cand.boundary_jump_score >= 0.99 && cand.width <= eff_max_w) {
        circle_score = 0.55;
      } else {
        return 0.10;
      }
    }
  }

  const double shadow_score = 0.25 + 0.75 * cand.boundary_jump_score;
  const double pts_bonus = std::min(1.0, static_cast<double>(cand.num_points) / 6.0);

  const double score = 0.30 * width_score + 0.35 * circle_score +
                       0.25 * shadow_score + 0.10 * pts_bonus;
  return std::clamp(score, 0.0, 1.0);
}

double LidarDetectionPipeline::scoreCnn1d(
  const LegClusterCandidate & cand,
  const std::vector<float> & raw_ranges,
  double /*angle_min*/,
  double angle_increment) const
{
  if (!cnn_loaded_ || raw_ranges.empty() || std::abs(angle_increment) < 1e-7) {
    return config_.cnn_fallback_to_geometric ? scoreGeometricTaubin(cand) : 0.0;
  }

  const int W = std::max(8, config_.cnn_window_size);
  const int center_idx = cand.points[cand.points.size() / 2].scan_index;
  const double ref_range = cand.points[cand.points.size() / 2].range;
  const double half_rays =
    std::max(1.0, 0.5 * config_.cnn_fov_window_rad / std::abs(angle_increment));

  cv::Mat blob(1, W, CV_32F);
  float * ptr = blob.ptr<float>(0);
  for (int k = 0; k < W; ++k) {
    const double u = (W > 1) ? (2.0 * k / static_cast<double>(W - 1) - 1.0) : 0.0;
    const int ray_idx = std::clamp(
      static_cast<int>(std::llround(center_idx + u * half_rays)),
      0, static_cast<int>(raw_ranges.size()) - 1);
    float r = raw_ranges[static_cast<size_t>(ray_idx)];
    if (!std::isfinite(r) || r <= 0.0f) {
      r = static_cast<float>(config_.max_range);
    }
    const double rel = std::clamp(static_cast<double>(r) - ref_range, -1.5, 1.5);
    ptr[k] = static_cast<float>(rel);
  }

  try {
    const std::vector<int> shape = {1, 1, W};
    cv::Mat input_3d = blob.reshape(1, shape);
    cnn_net_.setInput(input_3d);
    cv::Mat out = cnn_net_.forward();
    if (out.total() == 1) {
      const float val = out.at<float>(0);
      return std::isfinite(val) ? std::clamp(static_cast<double>(val), 0.0, 1.0) : 0.0;
    } else if (out.total() >= 2) {
      const float l0 = out.at<float>(0);
      const float l1 = out.at<float>(1);
      const float m = std::max(l0, l1);
      const double p1 = std::exp(l1 - m) / (std::exp(l0 - m) + std::exp(l1 - m));
      return std::isfinite(p1) ? std::clamp(p1, 0.0, 1.0) : 0.0;
    }
  } catch (const cv::Exception &) {
    if (config_.cnn_fallback_to_geometric) {
      return scoreGeometricTaubin(cand);
    }
  }
  return 0.0;
}

std::vector<LidarPersonDetection> LidarDetectionPipeline::pairLegCandidates(
  const std::vector<LegClusterCandidate> & legs,
  const EgoMotionState & ego_motion) const
{
  std::vector<LidarPersonDetection> detections;
  if (legs.empty()) {
    return detections;
  }

  const size_t n = legs.size();
  std::vector<bool> paired(n, false);

  // Do not pair wide simulation cylinders with each other as if they were two shins
  auto canPairAsShin = [this](const LegClusterCandidate & c) -> bool {
    return c.width <= config_.max_leg_width;
  };

  if (config_.enable_leg_pairing && n >= 2) {
    struct PairCand
    {
      size_t i;
      size_t j;
      double dist;
      double score;
    };
    std::vector<PairCand> pairs;
    for (size_t i = 0; i < n; ++i) {
      if (!canPairAsShin(legs[i])) {
        continue;
      }
      for (size_t j = i + 1; j < n; ++j) {
        if (!canPairAsShin(legs[j])) {
          continue;
        }
        const double d = (legs[i].center - legs[j].center).norm();
        if (d >= config_.min_leg_pair_dist && d <= config_.max_leg_pair_dist) {
          const double stance_fit = 1.0 - std::abs(d - 0.25) / std::max(0.25, config_.max_leg_pair_dist);
          const double score = 0.5 * (legs[i].confidence + legs[j].confidence) + 0.2 * stance_fit;
          pairs.push_back({i, j, d, score});
        }
      }
    }

    std::sort(pairs.begin(), pairs.end(), [](const PairCand & a, const PairCand & b) {
      return a.score > b.score;
    });

    for (const auto & pr : pairs) {
      if (paired[pr.i] || paired[pr.j]) {
        continue;
      }
      paired[pr.i] = true;
      paired[pr.j] = true;

      LidarPersonDetection det;
      det.position = 0.5 * (legs[pr.i].center + legs[pr.j].center);
      det.covariance = computeEgoMotionAwareCovariance(
        det.position, config_.paired_pos_std, ego_motion);
      det.confidence = std::clamp(
        0.5 * (legs[pr.i].confidence + legs[pr.j].confidence) * 1.20, 0.0, 0.99);
      det.is_paired_legs = true;
      detections.push_back(det);
    }
  }

  if (!config_.enable_leg_pairing || config_.emit_unpaired_legs) {
    for (size_t i = 0; i < n; ++i) {
      if (paired[i]) {
        continue;
      }
      const bool is_sim_cyl =
        config_.allow_sim_cylinder_clusters && (legs[i].width > config_.max_leg_width);
      LidarPersonDetection det;
      det.position = legs[i].center;
      det.covariance = computeEgoMotionAwareCovariance(
        det.position, is_sim_cyl ? config_.paired_pos_std : config_.unpaired_pos_std, ego_motion);
      det.confidence = std::clamp(
        legs[i].confidence * (is_sim_cyl ? 1.0 : config_.unpaired_confidence_scale), 0.0, 0.92);
      det.is_paired_legs = is_sim_cyl;
      detections.push_back(det);
    }
  }

  return detections;
}

std::vector<LidarPersonDetection> LidarDetectionPipeline::processDeskewedPoints(
  const std::vector<LaserPoint2D> & valid_pts,
  const std::vector<float> & raw_ranges,
  double angle_min,
  double angle_increment,
  const std::vector<OccupancyMapView> & static_maps,
  const EgoMotionState & ego_motion,
  std::vector<LegClusterCandidate> * debug_clusters)
{
  if (debug_clusters) {
    debug_clusters->clear();
  }
  if (valid_pts.size() < static_cast<size_t>(config_.min_cluster_points)) {
    return {};
  }

  // Stage 1: Segmentation on FULL valid scan BEFORE static map filtering so walls/shelves stay intact!
  std::vector<std::vector<LaserPoint2D>> raw_segments;
  std::vector<LaserPoint2D> current;
  current.push_back(valid_pts.front());

  for (size_t i = 1; i < valid_pts.size(); ++i) {
    const auto & prev = valid_pts[i - 1];
    const auto & curr = valid_pts[i];
    const double dist = std::hypot(curr.x - prev.x, curr.y - prev.y);
    const int idx_gap = std::abs(curr.scan_index - prev.scan_index);

    double threshold = config_.euclidean_cluster_dist;
    if (config_.segmentation_method == SegmentationMethod::kJumpIepf) {
      threshold = config_.jump_dist_c0 + config_.jump_dist_c1 * std::min(prev.range, curr.range);
    }

    if (dist <= threshold && idx_gap <= 2) {
      current.push_back(curr);
    } else {
      if (current.size() >= static_cast<size_t>(config_.min_cluster_points)) {
        raw_segments.push_back(std::move(current));
      }
      current.clear();
      current.push_back(curr);
    }
  }
  if (current.size() >= static_cast<size_t>(config_.min_cluster_points)) {
    raw_segments.push_back(std::move(current));
  }

  // Stage 2: IEPF Wall Splitting & Rejection + L-Corner Stub Suppression
  std::vector<std::vector<LaserPoint2D>> refined_segments;
  std::vector<RejectedWallSegment> rejected_walls;

  if (config_.segmentation_method == SegmentationMethod::kJumpIepf) {
    for (const auto & seg : raw_segments) {
      splitIepfRecursive(seg, 0, seg.size() - 1, refined_segments, rejected_walls);
    }
  } else {
    refined_segments = std::move(raw_segments);
  }

  // Stage 3: Post-Segmentation Static Map Filter + Classification
  std::vector<LegClusterCandidate> leg_candidates;
  leg_candidates.reserve(refined_segments.size());

  for (const auto & seg : refined_segments) {
    if (static_cast<int>(seg.size()) < config_.min_cluster_points ||
        static_cast<int>(seg.size()) > config_.max_cluster_points)
    {
      continue;
    }

    if (isAttachedToRejectedWall(seg, rejected_walls)) {
      continue;
    }

    if (isClusterOnStaticMap(seg, static_maps)) {
      continue;
    }

    LegClusterCandidate cand = evaluateCluster(seg, raw_ranges);
    switch (config_.classifier_method) {
      case ClassifierMethod::kGeometricTaubin:
        cand.confidence = scoreGeometricTaubin(cand);
        break;
      case ClassifierMethod::kCnn1dOnnx:
        cand.confidence = scoreCnn1d(cand, raw_ranges, angle_min, angle_increment);
        break;
      case ClassifierMethod::kNaiveCluster: {
        const double max_w = config_.allow_sim_cylinder_clusters
                               ? config_.sim_cylinder_max_width
                               : config_.max_leg_width;
        cand.confidence =
          (cand.width >= config_.min_leg_width && cand.width <= max_w) ? 0.65 : 0.0;
        break;
      }
    }

    cand.is_leg = (cand.confidence >= config_.min_leg_confidence);
    if (debug_clusters) {
      debug_clusters->push_back(cand);
    }
    if (cand.is_leg) {
      leg_candidates.push_back(std::move(cand));
    }
  }

  // Stage 4: Leg Pairing & Ego-Motion Aware Covariance
  return pairLegCandidates(leg_candidates, ego_motion);
}

std::vector<LaserPoint2D> LidarDetectionPipeline::extractForegroundLaserPoints(
  const std::vector<LaserPoint2D> & valid_pts,
  const std::vector<OccupancyMapView> & static_maps) const
{
  std::vector<LaserPoint2D> fg_pts;
  if (valid_pts.empty()) {
    return fg_pts;
  }

  std::vector<std::vector<LaserPoint2D>> raw_segments;
  std::vector<LaserPoint2D> current;
  current.push_back(valid_pts.front());

  for (size_t i = 1; i < valid_pts.size(); ++i) {
    const auto & prev = valid_pts[i - 1];
    const auto & curr = valid_pts[i];
    const double dist = std::hypot(curr.x - prev.x, curr.y - prev.y);
    const int idx_gap = std::abs(curr.scan_index - prev.scan_index);
    const double threshold =
      config_.jump_dist_c0 + config_.jump_dist_c1 * std::min(prev.range, curr.range);

    if (dist <= threshold && idx_gap <= 2) {
      current.push_back(curr);
    } else {
      raw_segments.push_back(std::move(current));
      current.clear();
      current.push_back(curr);
    }
  }
  if (!current.empty()) {
    raw_segments.push_back(std::move(current));
  }

  std::vector<std::vector<LaserPoint2D>> non_wall_segments;
  std::vector<RejectedWallSegment> rejected_walls;
  for (const auto & seg : raw_segments) {
    if (seg.size() < 3) {
      // Preserve sparse 1-2 point clusters at long range (4-8m) for PointClusterLocker
      non_wall_segments.push_back(seg);
      continue;
    }
    splitIepfRecursive(seg, 0, seg.size() - 1, non_wall_segments, rejected_walls);
  }

  fg_pts.reserve(valid_pts.size());
  for (const auto & seg : non_wall_segments) {
    if (isAttachedToRejectedWall(seg, rejected_walls)) {
      continue;
    }
    for (const auto & pt : seg) {
      const Eigen::Vector2d p2(pt.x, pt.y);
      bool on_map = false;
      for (const auto & m : static_maps) {
        if (isNearStaticObstacle(p2, m, config_.map_inflation_radius)) {
          on_map = true;
          break;
        }
      }
      if (!on_map) {
        fg_pts.push_back(pt);
      }
    }
  }

  return fg_pts;
}

std::vector<Eigen::Vector2d> LidarDetectionPipeline::extractForegroundPoints(
  const std::vector<LaserPoint2D> & valid_pts,
  const std::vector<OccupancyMapView> & static_maps) const
{
  const auto fg_laser = extractForegroundLaserPoints(valid_pts, static_maps);
  std::vector<Eigen::Vector2d> fg_pts;
  fg_pts.reserve(fg_laser.size());
  for (const auto & pt : fg_laser) {
    fg_pts.emplace_back(pt.x, pt.y);
  }
  return fg_pts;
}

std::vector<LidarPersonDetection> LidarDetectionPipeline::processScan(
  const std::vector<float> & ranges,
  double angle_min,
  double angle_increment,
  double scan_range_min,
  double scan_range_max,
  const Eigen::Isometry2d & sensor_to_target,
  const std::vector<OccupancyMapView> & static_maps,
  std::vector<LegClusterCandidate> * debug_clusters,
  const EgoMotionState * optional_ego_motion)
{
  if (debug_clusters) {
    debug_clusters->clear();
  }
  if (ranges.empty() || !std::isfinite(angle_min) || !std::isfinite(angle_increment) ||
      !sensor_to_target.matrix().allFinite())
  {
    return {};
  }

  const double r_min = std::max(config_.min_range, std::isfinite(scan_range_min) ? scan_range_min : 0.0);
  const double r_max = std::min(config_.max_range, std::isfinite(scan_range_max) ? scan_range_max : config_.max_range);

  std::vector<LaserPoint2D> valid_pts;
  valid_pts.reserve(ranges.size());

  for (size_t i = 0; i < ranges.size(); ++i) {
    const double r = static_cast<double>(ranges[i]);
    if (!std::isfinite(r) || r < r_min || r > r_max) {
      continue;
    }
    const double angle = angle_min + static_cast<double>(i) * angle_increment;
    const Eigen::Vector2d p_sensor(r * std::cos(angle), r * std::sin(angle));
    const Eigen::Vector2d p_target = sensor_to_target * p_sensor;
    if (!p_target.allFinite()) {
      continue;
    }
    valid_pts.push_back({p_target.x(), p_target.y(), r, angle, static_cast<int>(i)});
  }

  EgoMotionState ego;
  if (optional_ego_motion) {
    ego = *optional_ego_motion;
  } else {
    ego.sensor_origin_target = sensor_to_target.translation();
  }

  return processDeskewedPoints(
    valid_pts, ranges, angle_min, angle_increment, static_maps, ego, debug_clusters);
}

}  // namespace social_perception
