#include "social_perception/mht_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_set>

#include "social_perception/assignment_solver.hpp"
#include "social_perception/math_utils.hpp"

namespace social_perception
{

MultiModalMhtTracker::MultiModalMhtTracker(const MhtTrackerConfig & config)
: config_(config)
{
  reset();
}

void MultiModalMhtTracker::reset()
{
  worlds_.clear();
  worlds_.push_back(HypothesisWorld{0.0, {}});
  last_predict_time_sec_.reset();
  next_track_id_ = 1;
  robot_angular_speed_ = 0.0;
  hri_person_to_track_id_.clear();
}

void MultiModalMhtTracker::predict(double timestamp_sec)
{
  if (!std::isfinite(timestamp_sec)) {
    return;
  }
  if (!last_predict_time_sec_.has_value()) {
    last_predict_time_sec_ = timestamp_sec;
    return;
  }

  double dt = timestamp_sec - *last_predict_time_sec_;
  if (dt < -1.0) {
    // Backwards clock jump (e.g. ros2 bag play --loop): reset tracks cleanly for the new pass
    reset();
    last_predict_time_sec_ = timestamp_sec;
    return;
  }
  if (dt < -0.5) {
    last_predict_time_sec_ = timestamp_sec;
    for (auto & w : worlds_) {
      for (auto & t : w.tracks) {
        t.last_update_time_sec = timestamp_sec;
        t.creation_time_sec = std::min(t.creation_time_sec, timestamp_sec);
      }
    }
    return;
  }
  if (dt <= 1e-4) {
    return;
  }
  dt = std::min(dt, 1.0);
  last_predict_time_sec_ = timestamp_sec;

  for (auto & w : worlds_) {
    for (auto & t : w.tracks) {
      const double damping =
        (t.status == TrackStatus::kOccluded) ? config_.occluded_velocity_damping : 1.0;
      t.filter.predict(dt, config_.accel_noise_std, damping, config_.max_pedestrian_speed);

      const Eigen::Vector2d vel = t.filter.velocity();
      const double speed = vel.norm();
      if (speed >= config_.stationary_speed_threshold) {
        const double motion_yaw = std::atan2(vel.y(), vel.x());
        if (t.has_heading) {
          t.heading_yaw = normalizeAngle(
            t.heading_yaw + 0.35 * shortestAngularDistance(t.heading_yaw, motion_yaw));
        } else {
          t.heading_yaw = motion_yaw;
          t.has_heading = true;
        }
      }

      // Soft-confirmed vision-guided tracks expire promptly if the RGB cone stops seeing them
      if (t.status == TrackStatus::kConfirmed && !t.is_hard_confirmed &&
          (timestamp_sec - t.last_vision_time_sec) > config_.vision_soft_timeout_sec)
      {
        t.status = TrackStatus::kDeleted;
      }
    }
    w.tracks.erase(
      std::remove_if(
        w.tracks.begin(), w.tracks.end(),
        [](const TrackHypothesisState & trk) { return trk.status == TrackStatus::kDeleted; }),
      w.tracks.end());
  }
}

MultiModalMhtTracker::TrackHypothesisState MultiModalMhtTracker::createNewTrack(
  const MultiModalMeasurement & meas,
  double timestamp_sec)
{
  TrackHypothesisState trk;

  uint64_t assigned_id = 0;
  if (meas.source == ModalitySource::kHriPerson && !meas.hri_id.empty()) {
    auto it = hri_person_to_track_id_.find(meas.hri_id);
    if (it != hri_person_to_track_id_.end()) {
      assigned_id = it->second;
    } else {
      assigned_id = next_track_id_++;
      hri_person_to_track_id_[meas.hri_id] = assigned_id;
    }
  } else {
    assigned_id = next_track_id_++;
  }

  trk.track_id = assigned_id;
  char nbuf[24];
  std::snprintf(nbuf, sizeof(nbuf), "p%04lu", static_cast<unsigned long>(trk.track_id));
  trk.name = nbuf;

  Eigen::Vector2d init_pos = meas.position;
  Eigen::Matrix2d init_pos_cov = meas.covariance;

  if (meas.is_polar) {
    const double r = std::clamp(meas.range_m, 0.15, 10.0);
    init_pos = meas.sensor_origin + Eigen::Vector2d(
      r * std::cos(meas.bearing_rad), r * std::sin(meas.bearing_rad));
    const double c = std::cos(meas.bearing_rad);
    const double s = std::sin(meas.bearing_rad);
    Eigen::Matrix2d R_rot;
    R_rot << c, -s,
             s,  c;
    Eigen::Matrix2d D = Eigen::Matrix2d::Zero();
    D(0, 0) = meas.range_std * meas.range_std;
    D(1, 1) = std::pow(r * meas.bearing_std, 2.0);
    init_pos_cov = ensureBoundedSPD2x2(R_rot * D * R_rot.transpose(), 1e-3, 4.0);
  }

  trk.birth_position = init_pos;

  PedestrianState<double> x0;
  x0.px() = init_pos.x();
  x0.py() = init_pos.y();
  x0.vx() = 0.0;
  x0.vy() = 0.0;

  Eigen::Matrix4d P0 = Eigen::Matrix4d::Zero();
  P0.topLeftCorner<2, 2>() = ensureBoundedSPD2x2(init_pos_cov, 1e-4, 4.0);
  const double v_var = std::max(0.05, config_.init_vel_std * config_.init_vel_std);
  P0(2, 2) = v_var;
  P0(3, 3) = v_var;
  trk.filter.init(x0, P0);

  trk.creation_time_sec = timestamp_sec;
  trk.last_update_time_sec = timestamp_sec;
  trk.total_hits = 1;
  trk.consecutive_misses = 0;
  trk.reliability = std::clamp(meas.confidence, 0.25, 0.85);

  if (meas.source == ModalitySource::kLidar) {
    trk.seen_lidar = true;
    if (meas.is_vision_guided_cluster) {
      trk.seen_vision = true;
      trk.last_vision_time_sec = timestamp_sec;
      if (!meas.hri_id.empty()) {
        trk.hri_body_id = meas.hri_id;
      }
    }
  } else {
    trk.seen_vision = true;
    trk.last_vision_time_sec = timestamp_sec;
    if (meas.source == ModalitySource::kVisionBody) {
      trk.hri_body_id = meas.hri_id;
    } else if (meas.source == ModalitySource::kVisionFace) {
      trk.hri_face_id = meas.hri_id;
    } else if (meas.source == ModalitySource::kHriPerson) {
      trk.hri_person_id = meas.hri_id;
    }
  }

  if (meas.observed_yaw_rad.has_value() && std::isfinite(*meas.observed_yaw_rad)) {
    trk.heading_yaw = normalizeAngle(*meas.observed_yaw_rad);
    trk.has_heading = true;
  }

  // Only confirm on hit 1 if vision-backed (non-vision-guided) AND hits_to_confirm <= 1
  if (trk.seen_vision && !meas.is_vision_guided_cluster && config_.hits_to_confirm <= 1) {
    trk.status = TrackStatus::kConfirmed;
    trk.is_hard_confirmed = true;
  } else {
    trk.status = TrackStatus::kTentative;
    trk.is_hard_confirmed = false;
  }
  return trk;
}

void MultiModalMhtTracker::updateTrackWithMeasurement(
  TrackHypothesisState & trk,
  const MultiModalMeasurement & meas,
  double timestamp_sec) const
{
  if (meas.is_polar) {
    trk.filter.updatePolar(
      meas.bearing_rad, meas.range_m, meas.sensor_origin,
      meas.bearing_std, meas.range_std, config_.max_pedestrian_speed);
  } else {
    trk.filter.updateCartesian(meas.position, meas.covariance, config_.max_pedestrian_speed);
  }

  trk.last_update_time_sec = timestamp_sec;
  ++trk.total_hits;
  trk.consecutive_misses = 0;
  trk.visibility = VisibilityState::kVisible;

  if (meas.source == ModalitySource::kLidar) {
    trk.seen_lidar = true;
    if (meas.is_vision_guided_cluster) {
      trk.seen_vision = true;
      trk.last_vision_time_sec = timestamp_sec;
      if (!meas.hri_id.empty()) {
        trk.hri_body_id = meas.hri_id;
      }
    }
  } else {
    trk.seen_vision = true;
    trk.last_vision_time_sec = timestamp_sec;
    if (meas.source == ModalitySource::kVisionBody && !meas.hri_id.empty()) {
      trk.hri_body_id = meas.hri_id;
    } else if (meas.source == ModalitySource::kVisionFace && !meas.hri_id.empty()) {
      trk.hri_face_id = meas.hri_id;
    } else if (meas.source == ModalitySource::kHriPerson && !meas.hri_id.empty()) {
      trk.hri_person_id = meas.hri_id;
    }
  }

  const Eigen::Vector2d pos = trk.filter.position();
  const Eigen::Vector2d vel = trk.filter.velocity();
  const double speed = vel.norm();
  const Eigen::Vector2d disp_vec = pos - trk.birth_position;
  const double net_disp = disp_vec.norm();

  if (speed >= config_.stationary_speed_threshold) {
    const double motion_yaw = std::atan2(vel.y(), vel.x());
    trk.heading_yaw = trk.has_heading
      ? normalizeAngle(trk.heading_yaw + 0.45 * shortestAngularDistance(trk.heading_yaw, motion_yaw))
      : motion_yaw;
    trk.has_heading = true;
  } else if (meas.observed_yaw_rad.has_value() && std::isfinite(*meas.observed_yaw_rad)) {
    trk.heading_yaw = normalizeAngle(*meas.observed_yaw_rad);
    trk.has_heading = true;
  }

  const double vision_hard_req_disp =
    config_.vision_hard_min_displacement_m +
    config_.turn_displacement_penalty_gain * robot_angular_speed_;
  const bool vision_hard_moved =
    (net_disp >= vision_hard_req_disp) && (speed >= config_.vision_hard_min_speed_m_s);

  // Track Lifecycle: Once Confirmed (or recovering from Occluded), keep Confirmed even if person stops!
  if (trk.status == TrackStatus::kConfirmed || trk.status == TrackStatus::kOccluded) {
    trk.status = TrackStatus::kConfirmed;
    if (!trk.is_hard_confirmed) {
      if (vision_hard_moved ||
          (meas.source == ModalitySource::kLidar && meas.is_paired_legs) ||
          meas.source == ModalitySource::kHriPerson)
      {
        trk.is_hard_confirmed = true;
      }
    }
  } else if (trk.status == TrackStatus::kTentative) {
    if (trk.seen_vision && meas.is_vision_guided_cluster) {
      // Vision-guided long-range LiDAR cluster: Soft-confirm stationary, Hard-confirm once moving!
      if (trk.total_hits >= config_.vision_soft_confirm_hits) {
        trk.status = TrackStatus::kConfirmed;
        trk.is_hard_confirmed = vision_hard_moved;
      }
    } else if (trk.seen_vision) {
      // Vision-validated candidate (LiDAR PAIR + vision or libhri face/person): Hard confirm!
      const bool multimodal_fast =
        trk.seen_lidar && (trk.total_hits >= config_.confirm_Immediately_if_multimodal);
      if (multimodal_fast || trk.total_hits >= config_.hits_to_confirm) {
        trk.status = TrackStatus::kConfirmed;
        trk.is_hard_confirmed = true;
      }
    } else {
      // LiDAR-only candidate: require true coherent net displacement + velocity to block static table legs/corners!
      const double req_disp =
        config_.min_lidar_displacement_to_confirm +
        config_.turn_displacement_penalty_gain * robot_angular_speed_;

      bool coherent_direction = false;
      if (net_disp > 1e-3 && speed >= config_.min_lidar_speed_to_confirm) {
        const double disp_yaw = std::atan2(disp_vec.y(), disp_vec.x());
        const double vel_yaw = std::atan2(vel.y(), vel.x());
        coherent_direction =
          (std::abs(shortestAngularDistance(disp_yaw, vel_yaw)) <=
           config_.max_confirm_heading_mismatch_rad);
      }

      if (trk.total_hits >= config_.lidar_only_hits_to_confirm &&
          net_disp >= req_disp &&
          coherent_direction)
      {
        trk.status = TrackStatus::kConfirmed;
        trk.is_hard_confirmed = true;
      } else {
        // Recycle immobile LiDAR-only tentative candidates so static furniture never accumulates
        const double age = std::max(0.0, timestamp_sec - trk.creation_time_sec);
        if (age > config_.max_tentative_stationary_age_sec && net_disp < req_disp * 0.6) {
          trk.status = TrackStatus::kDeleted;
        }
      }
    }
  }

  const double boost = (trk.seen_lidar && trk.seen_vision) ? 0.16 : 0.10;
  const double max_rel = (trk.status == TrackStatus::kConfirmed && !trk.is_hard_confirmed) ? 0.65 : 0.99;
  trk.reliability = std::clamp(trk.reliability + boost * meas.confidence, 0.2, max_rel);
}

void MultiModalMhtTracker::applyMissedDetection(
  TrackHypothesisState & trk,
  VisibilityState vis,
  double timestamp_sec) const
{
  ++trk.consecutive_misses;
  trk.visibility = vis;

  const double dt_miss = std::max(0.0, timestamp_sec - trk.last_update_time_sec);
  if (trk.status == TrackStatus::kTentative) {
    if (trk.consecutive_misses >= 2 || dt_miss > 0.35) {
      trk.status = TrackStatus::kDeleted;
    }
    return;
  }

  if (trk.status == TrackStatus::kConfirmed && !trk.is_hard_confirmed) {
    // Soft-confirmed tracks do not coast under long [OCC] and expire promptly without RGB support
    if ((timestamp_sec - trk.last_vision_time_sec) > config_.vision_soft_timeout_sec ||
        dt_miss > config_.max_visible_miss_time_sec)
    {
      trk.status = TrackStatus::kDeleted;
    }
    return;
  }

  if (vis == VisibilityState::kOccluded) {
    // Only mature confirmed tracks are granted long occlusion coasting
    if (trk.total_hits < config_.min_confirmed_hits_for_occlusion) {
      if (dt_miss > config_.max_visible_miss_time_sec) {
        trk.status = TrackStatus::kDeleted;
      }
      return;
    }
    trk.status = TrackStatus::kOccluded;
    trk.reliability = std::max(0.25, trk.reliability * 0.96);
    if (dt_miss > config_.max_occluded_Hold_time_sec) {
      trk.status = TrackStatus::kDeleted;
    }
  } else if (vis == VisibilityState::kOutOfFov) {
    // Left sensor max range or FOV: expire cleanly without becoming a long-lived [OCC] ghost
    trk.reliability = std::max(0.15, trk.reliability * 0.85);
    if (dt_miss > config_.max_out_of_fov_time_sec) {
      trk.status = TrackStatus::kDeleted;
    }
  } else {
    // Expected visible in clear line-of-sight, yet missed
    trk.reliability = std::max(0.15, trk.reliability * 0.82);
    if (dt_miss > config_.max_visible_miss_time_sec) {
      trk.status = TrackStatus::kDeleted;
    }
  }
}

bool MultiModalMhtTracker::isPositionInsideStaticWall(
  const Eigen::Vector2d & pos,
  const std::vector<OccupancyMapView> & static_maps) const noexcept
{
  if (static_maps.empty() || !pos.allFinite()) {
    return false;
  }
  for (const auto & m : static_maps) {
    if (LidarDetectionPipeline::isNearStaticObstacle(pos, m, config_.static_wall_clearance_m)) {
      return true;
    }
  }
  return false;
}

void MultiModalMhtTracker::pruneStaticWallCollisions(
  const std::vector<OccupancyMapView> & static_maps)
{
  if (static_maps.empty()) {
    return;
  }
  for (auto & w : worlds_) {
    w.tracks.erase(
      std::remove_if(
        w.tracks.begin(), w.tracks.end(),
        [this, &static_maps](const TrackHypothesisState & trk) {
          if (trk.status == TrackStatus::kOccluded || trk.status == TrackStatus::kTentative) {
            return isPositionInsideStaticWall(trk.filter.position(), static_maps);
          }
          return false;
        }),
      w.tracks.end());
  }
}

void MultiModalMhtTracker::processMeasurements(
  double timestamp_sec,
  const std::vector<MultiModalMeasurement> & measurements,
  const LaserOcclusionModel * occlusion_model,
  const std::vector<OccupancyMapView> & static_maps,
  const std::unordered_set<uint64_t> * externally_handled_track_ids)
{
  if (!std::isfinite(timestamp_sec)) {
    return;
  }
  predict(timestamp_sec);

  const bool is_lidar_batch =
    measurements.empty() || (measurements.front().source == ModalitySource::kLidar);

  const int k_per_world =
    (config_.association_method == AssociationMethod::kMht)
      ? std::max(1, config_.max_global_hypotheses)
      : 1;

  std::vector<HypothesisWorld> next_worlds;
  next_worlds.reserve(worlds_.size() * static_cast<size_t>(k_per_world));

  for (const auto & world : worlds_) {
    const int T = static_cast<int>(world.tracks.size());
    const int M = static_cast<int>(measurements.size());

    if (T == 0 && M == 0) {
      next_worlds.push_back(world);
      continue;
    }

    std::vector<VisibilityState> vis_states(static_cast<size_t>(T), VisibilityState::kVisible);
    for (int i = 0; i < T; ++i) {
      if (occlusion_model && occlusion_model->hasScan()) {
        vis_states[static_cast<size_t>(i)] =
          occlusion_model->checkVisibility(world.tracks[static_cast<size_t>(i)].filter.position());
      }
    }

    Eigen::MatrixXd cost_mat = Eigen::MatrixXd::Constant(T, M + T, kForbiddenCost);

    for (int i = 0; i < T; ++i) {
      const auto & trk = world.tracks[static_cast<size_t>(i)];
      const bool ext_handled =
        (externally_handled_track_ids != nullptr) &&
        (externally_handled_track_ids->find(trk.track_id) != externally_handled_track_ids->end());

      if (ext_handled) {
        cost_mat(i, M + i) = 0.0;
        continue;
      }

      double miss_nll = 0.25;
      if (is_lidar_batch) {
        const double pd = (vis_states[static_cast<size_t>(i)] == VisibilityState::kVisible)
                            ? config_.prob_detection_visible
                            : config_.prob_detection_occluded;
        miss_nll = -std::log(std::clamp(1.0 - pd, 0.02, 0.98));
      } else {
        miss_nll = 0.35;
      }
      cost_mat(i, M + i) = miss_nll;

      for (int j = 0; j < M; ++j) {
        const auto & meas = measurements[static_cast<size_t>(j)];
        Eigen::Matrix2d S_innov = Eigen::Matrix2d::Identity();
        double d2 = std::numeric_limits<double>::infinity();

        if (meas.is_polar) {
          d2 = trk.filter.computePolarGateSquared(
            meas.bearing_rad, meas.range_m, meas.sensor_origin,
            meas.bearing_std, meas.range_std, &S_innov);
        } else {
          d2 = trk.filter.computeCartesianGateSquared(
            meas.position, meas.covariance, &S_innov);
        }

        bool hri_id_match = false;
        if (!meas.hri_id.empty()) {
          if ((meas.source == ModalitySource::kVisionBody && meas.hri_id == trk.hri_body_id) ||
              (meas.source == ModalitySource::kVisionFace && meas.hri_id == trk.hri_face_id) ||
              (meas.source == ModalitySource::kHriPerson && meas.hri_id == trk.hri_person_id))
          {
            hri_id_match = true;
          }
        }

        const double gate = hri_id_match ? (config_.gating_chi2_2dof * 1.8) : config_.gating_chi2_2dof;
        if (d2 <= gate) {
          const double pd = std::clamp(config_.prob_detection_visible, 0.1, 0.99);
          const double beta = std::max(1e-4, config_.clutter_spatial_density);
          double nll = 0.5 * d2 + 0.5 * safeLogDet2D(S_innov) +
                       std::log(2.0 * M_PI * beta / pd);
          if (hri_id_match) {
            nll -= 2.0;
          }
          cost_mat(i, j) = nll;
        }
      }
    }

    std::vector<LinearAssignmentSolution> assignments;
    if (T > 0) {
      assignments = AssignmentSolver::solveKBest(cost_mat, k_per_world);
    } else {
      LinearAssignmentSolution empty_sol;
      empty_sol.feasible = true;
      empty_sol.total_cost = 0.0;
      assignments.push_back(empty_sol);
    }

    for (const auto & sol : assignments) {
      if (!sol.feasible) {
        continue;
      }

      HypothesisWorld child;
      child.log_likelihood = world.log_likelihood - sol.total_cost;
      child.tracks.reserve(static_cast<size_t>(T + M));

      std::vector<bool> meas_used(static_cast<size_t>(M), false);

      for (int i = 0; i < T; ++i) {
        TrackHypothesisState trk_copy = world.tracks[static_cast<size_t>(i)];
        const bool ext_handled =
          (externally_handled_track_ids != nullptr) &&
          (externally_handled_track_ids->find(trk_copy.track_id) !=
           externally_handled_track_ids->end());
        const int col = sol.row_to_col[static_cast<size_t>(i)];
        int hist_token = -1;

        if (ext_handled) {
          // Already updated/handled by PointClusterLocker in this scan
        } else if (col >= 0 && col < M) {
          meas_used[static_cast<size_t>(col)] = true;
          hist_token = col;
          updateTrackWithMeasurement(
            trk_copy, measurements[static_cast<size_t>(col)], timestamp_sec);
        } else if (is_lidar_batch) {
          applyMissedDetection(trk_copy, vis_states[static_cast<size_t>(i)], timestamp_sec);
        } else {
          const double dt_miss = std::max(0.0, timestamp_sec - trk_copy.last_update_time_sec);
          if (dt_miss > config_.max_occluded_Hold_time_sec) {
            trk_copy.status = TrackStatus::kDeleted;
          }
        }

        // Immediate culling if an occluded or tentative track coasts into a static map wall!
        if ((trk_copy.status == TrackStatus::kOccluded ||
             trk_copy.status == TrackStatus::kTentative) &&
            isPositionInsideStaticWall(trk_copy.filter.position(), static_maps))
        {
          trk_copy.status = TrackStatus::kDeleted;
        }

        trk_copy.assoc_history.push_back(hist_token);
        while (static_cast<int>(trk_copy.assoc_history.size()) >
               std::max(1, config_.n_scan_pruning))
        {
          trk_copy.assoc_history.pop_front();
        }

        if (trk_copy.status != TrackStatus::kDeleted) {
          child.tracks.push_back(std::move(trk_copy));
        }
      }

      for (int j = 0; j < M; ++j) {
        if (meas_used[static_cast<size_t>(j)]) {
          continue;
        }
        const auto & meas = measurements[static_cast<size_t>(j)];
        if (meas.confidence < 0.35) {
          continue;
        }
        if (meas.source == ModalitySource::kVisionBody && !config_.allow_monocular_track_birth) {
          continue;
        }

        Eigen::Vector2d cand_pos = meas.position;
        if (meas.is_polar) {
          if (meas.range_std > 0.90) {
            continue;
          }
          cand_pos = meas.sensor_origin + Eigen::Vector2d(
            meas.range_m * std::cos(meas.bearing_rad),
            meas.range_m * std::sin(meas.bearing_rad));
        }

        if (isPositionInsideStaticWall(cand_pos, static_maps)) {
          continue;
        }

        bool too_close = false;
        for (const auto & existing : child.tracks) {
          if ((existing.filter.position() - cand_pos).norm() < config_.min_birth_separation_m) {
            too_close = true;
            break;
          }
        }
        if (!too_close) {
          TrackHypothesisState born = createNewTrack(meas, timestamp_sec);
          born.assoc_history.push_back(j);
          child.tracks.push_back(std::move(born));
          child.log_likelihood -= config_.new_track_cost * (1.0 - 0.5 * meas.confidence);
        }
      }

      next_worlds.push_back(std::move(child));
    }
  }

  if (!next_worlds.empty()) {
    worlds_ = std::move(next_worlds);
    pruneAndNormalizeWorlds();
  }
}

void MultiModalMhtTracker::pruneAndNormalizeWorlds()
{
  if (worlds_.empty()) {
    worlds_.push_back(HypothesisWorld{0.0, {}});
    return;
  }

  std::sort(worlds_.begin(), worlds_.end(), [](const HypothesisWorld & a, const HypothesisWorld & b) {
    return a.log_likelihood > b.log_likelihood;
  });

  const double best_ll = worlds_.front().log_likelihood;
  for (auto & w : worlds_) {
    w.log_likelihood = std::isfinite(w.log_likelihood - best_ll) ? (w.log_likelihood - best_ll) : -100.0;
  }

  if (config_.association_method == AssociationMethod::kGnn || config_.max_global_hypotheses <= 1) {
    worlds_.resize(1);
    return;
  }

  const auto & best_world = worlds_.front();
  std::unordered_map<uint64_t, int> committed_oldest_decision;
  for (const auto & trk : best_world.tracks) {
    if (static_cast<int>(trk.assoc_history.size()) >= config_.n_scan_pruning) {
      committed_oldest_decision[trk.track_id] = trk.assoc_history.front();
    }
  }

  std::vector<HypothesisWorld> kept;
  kept.reserve(static_cast<size_t>(config_.max_global_hypotheses));
  kept.push_back(best_world);

  for (size_t idx = 1; idx < worlds_.size(); ++idx) {
    if (static_cast<int>(kept.size()) >= config_.max_global_hypotheses) {
      break;
    }
    const auto & cand = worlds_[idx];
    if (cand.log_likelihood < -12.0) {
      continue;
    }

    bool agrees_at_root = true;
    for (const auto & trk : cand.tracks) {
      auto it = committed_oldest_decision.find(trk.track_id);
      if (it != committed_oldest_decision.end() &&
          static_cast<int>(trk.assoc_history.size()) >= config_.n_scan_pruning)
      {
        if (trk.assoc_history.front() != it->second) {
          agrees_at_root = false;
          break;
        }
      }
    }
    if (agrees_at_root) {
      kept.push_back(cand);
    }
  }

  worlds_ = std::move(kept);
}

std::vector<TrackedPedestrian> MultiModalMhtTracker::getActiveTracks() const
{
  std::vector<TrackedPedestrian> out;
  if (worlds_.empty()) {
    return out;
  }

  const auto & best_world = worlds_.front();
  const double ref_time = last_predict_time_sec_.value_or(0.0);

  for (const auto & t : best_world.tracks) {
    if (t.status != TrackStatus::kConfirmed && t.status != TrackStatus::kOccluded) {
      continue;
    }
    TrackedPedestrian ped;
    ped.track_id = t.track_id;
    ped.name = !t.hri_person_id.empty() ? t.hri_person_id : t.name;
    ped.hri_person_id = t.hri_person_id;
    ped.hri_body_id = t.hri_body_id;
    ped.hri_face_id = t.hri_face_id;
    ped.status = t.status;
    ped.visibility = t.visibility;
    ped.is_hard_confirmed = t.is_hard_confirmed;
    ped.position = t.filter.position();
    ped.velocity = t.filter.velocity();
    ped.covariance = t.filter.covariance();
    ped.is_stationary = (ped.velocity.norm() < config_.stationary_speed_threshold);
    ped.yaw = t.heading_yaw;
    ped.has_valid_orientation = t.has_heading;
    ped.reliability = t.reliability;
    ped.age_sec = std::max(0.0, ref_time - t.creation_time_sec);
    ped.time_since_update_sec = std::max(0.0, ref_time - t.last_update_time_sec);
    out.push_back(std::move(ped));
  }

  return out;
}

std::vector<VisionBearingCone> MultiModalMhtTracker::applyBearingOnlyVisionCues(
  double timestamp_sec,
  const std::vector<VisionBearingCone> & cones)
{
  std::vector<VisionBearingCone> unmatched_for_lidar_discovery;
  if (!std::isfinite(timestamp_sec) || cones.empty()) {
    return unmatched_for_lidar_discovery;
  }
  predict(timestamp_sec);

  std::vector<bool> matched_hard_in_best(cones.size(), false);

  for (size_t wi = 0; wi < worlds_.size(); ++wi) {
    auto & world = worlds_[wi];
    for (size_t ci = 0; ci < cones.size(); ++ci) {
      const auto & cone = cones[ci];
      if (!cone.sensor_origin.allFinite() || !std::isfinite(cone.bearing_rad)) {
        continue;
      }
      const double gate = std::clamp(
        cone.half_angle_rad + config_.vision_bearing_gate_margin_rad, 0.06, 0.65);

      int best_idx = -1;
      double best_score = std::numeric_limits<double>::infinity();

      for (size_t ti = 0; ti < world.tracks.size(); ++ti) {
        const auto & trk = world.tracks[ti];
        if (trk.status == TrackStatus::kDeleted) {
          continue;
        }
        const Eigen::Vector2d rel = trk.filter.position() - cone.sensor_origin;
        const double r = rel.norm();
        if (r < 0.20 || r > 12.0) {
          continue;
        }
        const double trk_bearing = std::atan2(rel.y(), rel.x());
        const double ang_err = std::abs(shortestAngularDistance(cone.bearing_rad, trk_bearing));
        if (ang_err > gate) {
          continue;
        }

        double score = ang_err;
        if (!cone.hri_body_id.empty() && trk.hri_body_id == cone.hri_body_id) {
          score -= 0.05;
        }
        if (trk.is_hard_confirmed) {
          score -= 0.02;
        }
        if (score < best_score) {
          best_score = score;
          best_idx = static_cast<int>(ti);
        }
      }

      if (best_idx >= 0) {
        auto & trk = world.tracks[static_cast<size_t>(best_idx)];
        trk.seen_vision = true;
        trk.last_vision_time_sec = timestamp_sec;
        if (!cone.hri_body_id.empty()) {
          trk.hri_body_id = cone.hri_body_id;
        }
        if (wi == 0 && trk.is_hard_confirmed &&
            (trk.status == TrackStatus::kConfirmed || trk.status == TrackStatus::kOccluded))
        {
          matched_hard_in_best[ci] = true;
        }
      }
    }
  }

  for (size_t ci = 0; ci < cones.size(); ++ci) {
    if (!matched_hard_in_best[ci]) {
      unmatched_for_lidar_discovery.push_back(cones[ci]);
    }
  }
  return unmatched_for_lidar_discovery;
}

std::vector<LockTrackTarget> MultiModalMhtTracker::getLockedTrackTargets() const
{
  std::vector<LockTrackTarget> targets;
  if (worlds_.empty()) {
    return targets;
  }

  const auto & best_world = worlds_.front();
  targets.reserve(best_world.tracks.size());
  for (const auto & t : best_world.tracks) {
    if ((t.status != TrackStatus::kConfirmed && t.status != TrackStatus::kOccluded) ||
        !t.is_hard_confirmed)
    {
      continue;
    }
    const Eigen::Matrix4d cov = t.filter.covariance();
    const double pos_var = std::max(1e-4, 0.5 * (cov(0, 0) + cov(1, 1)));
    LockTrackTarget tgt;
    tgt.track_id = t.track_id;
    tgt.name = !t.hri_person_id.empty() ? t.hri_person_id : t.name;
    tgt.predicted_pos = t.filter.position();
    tgt.pos_std = std::sqrt(pos_var);
    targets.push_back(std::move(tgt));
  }
  return targets;
}

std::unordered_set<uint64_t> MultiModalMhtTracker::applyPointClusterLockResults(
  double timestamp_sec,
  const std::vector<LockClusterResult> & results,
  int invalid_scans_to_discard,
  bool only_for_missed_tracks,
  const LaserOcclusionModel * occlusion_model,
  const std::vector<OccupancyMapView> & static_maps)
{
  std::unordered_set<uint64_t> handled_ids;
  if (!std::isfinite(timestamp_sec) || results.empty()) {
    return handled_ids;
  }

  const int discard_thresh = std::max(1, invalid_scans_to_discard);
  std::unordered_map<uint64_t, const LockClusterResult *> by_id;
  by_id.reserve(results.size());
  for (const auto & r : results) {
    by_id[r.track_id] = &r;
  }

  for (auto & w : worlds_) {
    for (auto & trk : w.tracks) {
      if (trk.status != TrackStatus::kConfirmed && trk.status != TrackStatus::kOccluded) {
        continue;
      }
      auto it = by_id.find(trk.track_id);
      if (it == by_id.end()) {
        continue;
      }
      if (only_for_missed_tracks && trk.consecutive_misses == 0) {
        // Fallback mode: track already matched a primary lidar_detection in this scan
        trk.consecutive_invalid_lock_scans = 0;
        continue;
      }

      const LockClusterResult & res = *(it->second);
      handled_ids.insert(trk.track_id);

      if (res.status == LockClusterStatus::kValid) {
        MultiModalMeasurement meas;
        meas.source = ModalitySource::kLidar;
        meas.is_polar = false;
        meas.position = res.centroid;
        meas.covariance = res.covariance;
        meas.confidence = 0.85;
        meas.is_paired_legs = true;
        updateTrackWithMeasurement(trk, meas, timestamp_sec);
        trk.consecutive_invalid_lock_scans = 0;
      } else if (res.status == LockClusterStatus::kTooManyPointsOrWide) {
        ++trk.consecutive_invalid_lock_scans;
        if (trk.consecutive_invalid_lock_scans >= discard_thresh) {
          trk.status = TrackStatus::kDeleted;
        } else if (!only_for_missed_tracks) {
          applyMissedDetection(trk, VisibilityState::kVisible, timestamp_sec);
        }
      } else {  // kTooFewPoints
        VisibilityState vis = VisibilityState::kVisible;
        if (occlusion_model && occlusion_model->hasScan()) {
          vis = occlusion_model->checkVisibility(trk.filter.position());
        }
        if (vis == VisibilityState::kOccluded) {
          trk.consecutive_invalid_lock_scans = 0;
          if (!only_for_missed_tracks) {
            applyMissedDetection(trk, VisibilityState::kOccluded, timestamp_sec);
          }
        } else {
          ++trk.consecutive_invalid_lock_scans;
          if (trk.consecutive_invalid_lock_scans >= discard_thresh) {
            trk.status = TrackStatus::kDeleted;
          } else if (!only_for_missed_tracks) {
            applyMissedDetection(trk, vis, timestamp_sec);
          }
        }
      }

      if ((trk.status == TrackStatus::kOccluded || trk.status == TrackStatus::kTentative) &&
          isPositionInsideStaticWall(trk.filter.position(), static_maps))
      {
        trk.status = TrackStatus::kDeleted;
      }
    }

    w.tracks.erase(
      std::remove_if(
        w.tracks.begin(), w.tracks.end(),
        [](const TrackHypothesisState & t) { return t.status == TrackStatus::kDeleted; }),
      w.tracks.end());
  }

  return handled_ids;
}

}  // namespace social_perception
