#ifndef SOCIAL_PERCEPTION__SEMANTIC_MAP_HPP_
#define SOCIAL_PERCEPTION__SEMANTIC_MAP_HPP_

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace social_perception
{

struct SemanticMapReference
{
  std::string map_name;
  std::string map_yaml{"map.yaml"};
  std::string image{"map.pgm"};
  double resolution{0.05};
  Eigen::Vector3d origin{0.0, 0.0, 0.0};
  int width{0};
  int height{0};
};

struct SemanticZone
{
  std::string id;
  std::string label;
  std::string zone_type{"corridor_wide"};
  double corridor_width_m{2.0};
  std::vector<Eigen::Vector2d> polygon;
  bool has_flow_arrow{false};
  Eigen::Vector2d flow_start{0.0, 0.0};
  Eigen::Vector2d flow_end{0.0, 0.0};

  // Precomputed geometry
  Eigen::Vector2d min_pt{0.0, 0.0};
  Eigen::Vector2d max_pt{0.0, 0.0};
  Eigen::Vector2d centroid{0.0, 0.0};
  double area_m2{0.0};
};

struct SemanticPortal
{
  std::string id;
  std::string label;
  std::string portal_type{"free"};  // "free" | "restricted"
  Eigen::Vector2d p1{0.0, 0.0};
  Eigen::Vector2d p2{0.0, 0.0};
  double trigger_radius_m{1.5};
  std::vector<std::string> connects_zones;
};

struct SemanticBlindCorner
{
  std::string id;
  std::string label;
  Eigen::Vector2d vertex{0.0, 0.0};
  Eigen::Vector2d arm1_end{0.0, 0.0};
  Eigen::Vector2d arm2_end{0.0, 0.0};
  double alert_radius_m{2.5};
};

struct SemanticInteractiveElement
{
  std::string id;
  std::string label;
  Eigen::Vector2d position{0.0, 0.0};
  std::string interaction_mode{"R/U"};  // "R/U" | "U"
  bool critical{false};
  double interaction_radius_m{0.8};
};

struct SemanticAffordance
{
  std::string id;
  std::string label;
  std::string category{"chairs"};
  std::string linked_element_id;
  std::vector<Eigen::Vector2d> polygon;

  // Precomputed geometry
  Eigen::Vector2d min_pt{0.0, 0.0};
  Eigen::Vector2d max_pt{0.0, 0.0};
  Eigen::Vector2d centroid{0.0, 0.0};
  double area_m2{0.0};
};

struct SemanticIcon
{
  std::string id;
  std::string label;
  std::string icon_file;
  Eigen::Vector2d position{0.0, 0.0};
  double width_m{0.8};
  double height_m{0.8};
  double yaw_rad{0.0};
  double opacity{1.0};
};

struct SemanticMapData
{
  int schema_version{1};
  std::string frame_id{"map"};
  SemanticMapReference map_reference;
  std::vector<SemanticZone> zones;
  std::vector<SemanticPortal> portals;
  std::vector<SemanticBlindCorner> blind_corners;
  std::vector<SemanticInteractiveElement> interactive_elements;
  std::vector<SemanticAffordance> affordances;
  std::vector<SemanticIcon> icons;

  bool loadFromYamlFile(const std::string & path, std::string * error_out = nullptr);
  bool loadFromYamlString(const std::string & yaml_content, std::string * error_out = nullptr);
  void clear();
};

// Pure geometry utilities (numerically safe)
double polygonSignedArea(const std::vector<Eigen::Vector2d> & poly);
bool pointInPolygon(const Eigen::Vector2d & pt, const std::vector<Eigen::Vector2d> & poly);
double distancePointToSegment(
  const Eigen::Vector2d & pt,
  const Eigen::Vector2d & a,
  const Eigen::Vector2d & b,
  Eigen::Vector2d * closest_out = nullptr);
double distanceToPolygon(const Eigen::Vector2d & pt, const std::vector<Eigen::Vector2d> & poly);
std::vector<Eigen::Vector2d> triangulatePolygonEarClipping(
  const std::vector<Eigen::Vector2d> & poly);
bool writeTexturedQuadColladaDae(
  const std::string & dae_output_path,
  const std::string & png_abs_path,
  std::string * error_out = nullptr);

struct SemanticAnalyzerConfig
{
  double blind_corner_approach_half_angle_rad{1.2217};  // ~70 deg
  double blind_corner_min_speed_for_vel_heading_mps{0.05};
  double blind_corner_hysteresis_scale{1.15};
  double blind_corner_wall_clearance_m{0.15};
  double portal_approach_half_angle_rad{1.309};  // ~75 deg

  bool affordance_require_dwell_or_low_speed{true};
  double affordance_max_active_speed_mps{0.35};
  double affordance_min_dwell_sec{0.50};
  double affordance_polygon_margin_m{0.10};

  double zone_transition_boundary_gate_m{2.00};
  double zone_transition_min_speed_mps{0.15};
  double zone_transition_hold_sec{3.00};
  double track_memory_timeout_sec{6.00};
};

struct RobotSemanticInput
{
  Eigen::Vector2d pos_map{0.0, 0.0};
  Eigen::Vector2d vel_map{0.0, 0.0};
  double yaw_map{0.0};
  bool valid{true};
};

struct PedestrianSemanticInput
{
  std::string id;
  Eigen::Vector2d pos_map{0.0, 0.0};
  Eigen::Vector2d vel_map{0.0, 0.0};
  bool detected{true};
  bool is_stationary{false};
  std::string occlusion_state{"visible"};
};

struct ZoneTransitionEvent
{
  std::string pedestrian_id;
  std::string from_zone_id;
  std::string to_zone_id;
  std::string reason;  // "direct_cross" | "occluded_at_corner" | "lost_into_zone"
  Eigen::Vector2d from_pos{0.0, 0.0};
  Eigen::Vector2d to_pos{0.0, 0.0};
  double event_time_sec{0.0};
};

struct SemanticEvaluationResult
{
  std::string robot_zone_id;
  std::string robot_zone_type{"open"};
  std::string local_predicate{"open"};
  double corridor_width_m{2.5};

  bool blind_corner_approaching{false};
  std::string active_blind_corner_id;
  double blind_corner_distance_m{99.0};

  bool portal_approaching{false};
  bool portal_restricted{false};
  std::string active_portal_id;
  double portal_distance_m{99.0};

  bool affordance_active{false};
  std::vector<std::string> active_affordance_ids;
  std::vector<std::string> active_affordance_categories;
  double nearest_active_affordance_distance_m{99.0};
  bool critical_interaction_active{false};

  bool pedestrian_changed_zone{false};
  std::vector<ZoneTransitionEvent> zone_transitions;
};

class SemanticAnalyzer
{
public:
  explicit SemanticAnalyzer(const SemanticAnalyzerConfig & config = SemanticAnalyzerConfig{});

  void setConfig(const SemanticAnalyzerConfig & config);
  const SemanticAnalyzerConfig & getConfig() const {return config_;}
  void reset();

  SemanticEvaluationResult evaluate(
    double now_sec,
    const SemanticMapData & map,
    const RobotSemanticInput & robot,
    const std::vector<PedestrianSemanticInput> & people);

private:
  struct TrackZoneMemory
  {
    std::string last_zone_id;
    Eigen::Vector2d last_visible_pos{0.0, 0.0};
    Eigen::Vector2d last_nonzero_vel{0.0, 0.0};
    double last_seen_sec{0.0};
    bool was_visible{false};
    bool emitted_for_current_loss{false};
  };

  std::string findZoneId(
    const SemanticMapData & map,
    const Eigen::Vector2d & pt,
    std::string * zone_type_out = nullptr,
    double * width_out = nullptr) const;

  static std::string mapZoneTypeToLocal(const std::string & zone_type);

  SemanticAnalyzerConfig config_;
  double last_eval_sec_{-1.0};
  std::string last_active_blind_corner_id_;
  std::unordered_map<std::string, double> affordance_dwell_start_sec_;
  std::unordered_map<std::string, TrackZoneMemory> track_memory_;
  std::vector<ZoneTransitionEvent> active_transitions_;
};

struct SemanticDecisionDiff
{
  bool changed{false};
  bool has_alert{false};
  std::vector<std::string> triggers;
  std::string summary_message;
};

/**
 * @brief Tracks transitions between consecutive SemanticEvaluationResult snapshots
 *        to drive hybrid event-driven + heartbeat publishing on /diagnostics.
 */
class SemanticDecisionTracker
{
public:
  SemanticDecisionDiff update(const SemanticEvaluationResult & eval);
  void reset();

private:
  bool has_prev_{false};
  std::string prev_robot_zone_id_;
  std::string prev_local_;
  bool prev_bc_active_{false};
  std::string prev_bc_id_;
  bool prev_portal_active_{false};
  bool prev_portal_restricted_{false};
  std::string prev_portal_id_;
  std::string prev_aff_key_;
  bool prev_critical_{false};
  std::string prev_trans_key_;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__SEMANTIC_MAP_HPP_

