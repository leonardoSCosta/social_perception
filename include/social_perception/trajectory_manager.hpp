#ifndef SOCIAL_PERCEPTION__TRAJECTORY_MANAGER_HPP_
#define SOCIAL_PERCEPTION__TRAJECTORY_MANAGER_HPP_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "social_perception/mht_tracker.hpp"

namespace social_perception
{

struct TrajectorySample
{
  double timestamp_sec = 0.0;
  Eigen::Vector2d position = Eigen::Vector2d::Zero();
  Eigen::Matrix2d covariance = Eigen::Matrix2d::Identity() * 0.04;
  double reliability = 0.5;
};

struct LostPedestrianRecord
{
  TrackedPedestrian last_state;
  double lost_since_sec = 0.0;
};

struct TrajectoryManagerConfig
{
  double history_duration_sec = 60.0;   // Rolling window of stored trajectory poses (s)
  double sample_period_sec = 0.20;      // Minimum interval between consecutive stored samples (s)
  double lost_grace_period_sec = 3.0;   // Duration to publish detected="false" after discard (s)
};

/**
 * @brief Maintains rolling per-pedestrian trajectory histories and lost-track grace periods
 * so downstream interaction nodes receive detected="false" for lost_grace_period_sec after
 * a confirmed pedestrian is discarded (while keeping occluded tracks as detected="true").
 */
class PedestrianTrajectoryManager
{
public:
  explicit PedestrianTrajectoryManager(
    const TrajectoryManagerConfig & config = TrajectoryManagerConfig{})
  : config_(config) {}

  void setConfig(const TrajectoryManagerConfig & config) noexcept
  {
    config_.history_duration_sec = std::max(0.5, config.history_duration_sec);
    config_.sample_period_sec = std::max(0.01, config.sample_period_sec);
    config_.lost_grace_period_sec = std::max(0.0, config.lost_grace_period_sec);
  }

  const TrajectoryManagerConfig & getConfig() const noexcept { return config_; }

  void reset()
  {
    last_active_.clear();
    lost_tracks_.clear();
    histories_.clear();
    has_last_update_ = false;
    last_update_sec_ = 0.0;
  }

  void update(double now_sec, const std::vector<TrackedPedestrian> & active_tracks)
  {
    if (!std::isfinite(now_sec)) {
      return;
    }

    // Handle rosbag --loop time jump cleanly
    if (has_last_update_ && (now_sec + 0.5 < last_update_sec_)) {
      reset();
    }
    has_last_update_ = true;
    last_update_sec_ = now_sec;

    std::unordered_set<std::string> active_names;
    active_names.reserve(active_tracks.size());

    for (const auto & trk : active_tracks) {
      if (trk.name.empty() || !trk.position.allFinite()) {
        continue;
      }
      active_names.insert(trk.name);

      // If a previously lost ID reappears, clear its lost state
      lost_tracks_.erase(trk.name);
      last_active_[trk.name] = trk;

      auto & hist = histories_[trk.name];
      if (hist.empty() || (now_sec - hist.back().timestamp_sec) >= config_.sample_period_sec - 1e-6) {
        TrajectorySample s;
        s.timestamp_sec = now_sec;
        s.position = trk.position;
        s.covariance = ensureBoundedSPD2x2(trk.covariance.topLeftCorner<2, 2>(), 1e-4, 4.0);
        s.reliability = std::clamp(trk.reliability, 0.0, 1.0);
        hist.push_back(std::move(s));
      }

      while (!hist.empty() && (now_sec - hist.front().timestamp_sec) > config_.history_duration_sec) {
        hist.pop_front();
      }
    }

    // Transition tracks that were previously active/published and are now discarded into lost_tracks_
    for (auto it = last_active_.begin(); it != last_active_.end(); ) {
      if (active_names.find(it->first) == active_names.end()) {
        if (config_.lost_grace_period_sec > 1e-6) {
          LostPedestrianRecord rec;
          rec.last_state = it->second;
          rec.last_state.velocity = Eigen::Vector2d::Zero();
          rec.last_state.is_stationary = true;
          rec.last_state.status = TrackStatus::kDeleted;
          rec.lost_since_sec = now_sec;
          lost_tracks_[it->first] = std::move(rec);
        } else {
          histories_.erase(it->first);
        }
        it = last_active_.erase(it);
      } else {
        ++it;
      }
    }

    // Expire lost tracks past the grace period and prune their trajectory histories
    for (auto it = lost_tracks_.begin(); it != lost_tracks_.end(); ) {
      if ((now_sec - it->second.lost_since_sec) > config_.lost_grace_period_sec + 1e-6) {
        histories_.erase(it->first);
        it = lost_tracks_.erase(it);
      } else {
        auto hit = histories_.find(it->first);
        if (hit != histories_.end()) {
          while (!hit->second.empty() &&
                 (now_sec - hit->second.front().timestamp_sec) > config_.history_duration_sec)
          {
            hit->second.pop_front();
          }
        }
        ++it;
      }
    }
  }

  const std::map<std::string, LostPedestrianRecord> & getLostTracks() const noexcept
  {
    return lost_tracks_;
  }

  const std::map<std::string, std::deque<TrajectorySample>> & getHistories() const noexcept
  {
    return histories_;
  }

  bool isLost(const std::string & name) const noexcept
  {
    return lost_tracks_.find(name) != lost_tracks_.end();
  }

private:
  TrajectoryManagerConfig config_;
  std::unordered_map<std::string, TrackedPedestrian> last_active_;
  std::map<std::string, LostPedestrianRecord> lost_tracks_;
  std::map<std::string, std::deque<TrajectorySample>> histories_;
  bool has_last_update_ = false;
  double last_update_sec_ = 0.0;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__TRAJECTORY_MANAGER_HPP_

