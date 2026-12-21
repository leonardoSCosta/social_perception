#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "social_perception/semantic_map.hpp"

using namespace social_perception;

namespace
{
double triangleArea(
  const Eigen::Vector2d & a,
  const Eigen::Vector2d & b,
  const Eigen::Vector2d & c)
{
  const Eigen::Vector2d ab = b - a;
  const Eigen::Vector2d ac = c - a;
  return 0.5 * std::abs(ab.x() * ac.y() - ab.y() * ac.x());
}
}  // namespace

TEST(SemanticMapTest, ParsesFullSemanticsYamlSchema)
{
  const std::string yaml = R"(
schema_version: 1
frame_id: "map"
map_reference:
  map_name: "test_floor"
  map_yaml: "map.yaml"
  image: "map.pgm"
  resolution: 0.05
  origin: [-10.0, -5.0, 0.0]
  width: 400
  height: 200
zones:
  - id: "zone_west"
    label: "Corredor Oeste"
    zone_type: "corridor_narrow"
    corridor_width_m: 1.4
    polygon: [[-6.0, 0.0], [0.0, 0.0], [0.0, 2.0], [-6.0, 2.0]]
    has_flow_arrow: true
    flow_start: [-5.0, 1.0]
    flow_end: [-2.0, 1.0]
  - id: "zone_north"
    label: "Corredor Norte"
    zone_type: "corridor_wide"
    corridor_width_m: 2.8
    polygon: [[0.0, 0.0], [2.8, 0.0], [2.8, 6.0], [0.0, 6.0]]
portals:
  - id: "portal_free_1"
    label: "Porta Livre"
    portal_type: "free"
    p1: [-2.0, 2.0]
    p2: [-1.0, 2.0]
    trigger_radius_m: 1.5
    connects_zones: ["zone_west", "zone_room"]
  - id: "portal_rest_1"
    label: "Porta Restrita"
    portal_type: "restricted"
    p1: [2.8, 2.0]
    p2: [2.8, 3.0]
    trigger_radius_m: 1.8
    connects_zones: ["zone_north", "zone_lab"]
blind_corners:
  - id: "bc_nw"
    label: "Esquina NO"
    vertex: [0.0, 2.0]
    arm1_end: [-2.0, 2.0]
    arm2_end: [0.0, 4.0]
    alert_radius_m: 2.5
interactive_elements:
  - id: "elem_1"
    label: "Elevador"
    position: [1.5, 4.0]
    interaction_mode: "R/U"
    critical: false
    interaction_radius_m: 1.0
  - id: "elem_crit"
    label: "Saida Emergencia"
    position: [-3.0, 2.0]
    interaction_mode: "U"
    critical: true
    interaction_radius_m: 0.9
affordances:
  - id: "aff_chairs"
    label: "Espera Cadeiras"
    category: "chairs"
    linked_element_id: "elem_1"
    polygon: [[1.0, 3.0], [2.5, 3.0], [2.5, 4.5], [1.0, 4.5]]
icons:
  - id: "ic_chair"
    label: "Cadeira"
    icon_file: "chair.png"
    position: [1.5, 3.5]
    width_m: 0.6
    height_m: 0.6
    yaw_rad: 1.5708
    opacity: 0.9
)";

  SemanticMapData data;
  std::string err;
  ASSERT_TRUE(data.loadFromYamlString(yaml, &err)) << err;
  EXPECT_EQ(data.map_reference.map_name, "test_floor");
  EXPECT_EQ(data.zones.size(), 2u);
  EXPECT_TRUE(data.zones[0].has_flow_arrow);
  EXPECT_EQ(data.portals.size(), 2u);
  EXPECT_EQ(data.portals[1].portal_type, "restricted");
  EXPECT_EQ(data.blind_corners.size(), 1u);
  EXPECT_EQ(data.interactive_elements.size(), 2u);
  EXPECT_TRUE(data.interactive_elements[1].critical);
  EXPECT_EQ(data.affordances.size(), 1u);
  EXPECT_EQ(data.icons.size(), 1u);
  EXPECT_NEAR(data.icons[0].yaw_rad, 1.5708, 1e-4);
}

TEST(SemanticMapTest, EarClippingTriangulatesConcaveLPolygon)
{
  // Concave L-shape: 4x4 square minus top-right 2x2 quadrant -> area = 16 - 4 = 12
  const std::vector<Eigen::Vector2d> l_poly = {
    {0.0, 0.0},
    {4.0, 0.0},
    {4.0, 2.0},
    {2.0, 2.0},
    {2.0, 4.0},
    {0.0, 4.0},
  };
  const auto tris = triangulatePolygonEarClipping(l_poly);
  ASSERT_EQ(tris.size(), (l_poly.size() - 2) * 3);

  double total_area = 0.0;
  for (size_t i = 0; i < tris.size(); i += 3) {
    total_area += triangleArea(tris[i], tris[i + 1], tris[i + 2]);
  }
  EXPECT_NEAR(total_area, 12.0, 1e-6);
  EXPECT_TRUE(pointInPolygon({1.0, 3.0}, l_poly));
  EXPECT_FALSE(pointInPolygon({3.0, 3.0}, l_poly));
}

TEST(SemanticMapTest, BlindCornerDirectionalAndOcclusionGate)
{
  SemanticMapData map;
  SemanticBlindCorner bc;
  bc.id = "bc_1";
  bc.vertex = {0.0, 2.0};
  bc.arm1_end = {-2.0, 2.0};  // Horizontal wall going west
  bc.arm2_end = {0.0, 4.0};   // Vertical wall going north
  bc.alert_radius_m = 2.5;
  map.blind_corners.push_back(bc);

  SemanticAnalyzer analyzer;

  // 1. Robot approaching along west corridor facing east (+x) -> one arm occluded -> ACTIVE
  RobotSemanticInput rob_approach;
  rob_approach.pos_map = {-1.8, 1.2};
  rob_approach.vel_map = {0.4, 0.0};
  rob_approach.yaw_map = 0.0;
  auto r1 = analyzer.evaluate(1.0, map, rob_approach, {});
  EXPECT_TRUE(r1.blind_corner_approaching);
  EXPECT_EQ(r1.active_blind_corner_id, "bc_1");

  // 2. Robot moving AWAY from corner facing west (-x) -> INACTIVE
  RobotSemanticInput rob_away = rob_approach;
  rob_away.vel_map = {-0.4, 0.0};
  rob_away.yaw_map = M_PI;
  auto r2 = analyzer.evaluate(1.2, map, rob_away, {});
  EXPECT_FALSE(r2.blind_corner_approaching);

  // 3. Robot out in open intersection seeing both outer faces -> s1 > 0.15 && s2 > 0.15 -> INACTIVE
  RobotSemanticInput rob_open;
  rob_open.pos_map = {1.2, 1.0};
  rob_open.vel_map = {-0.2, 0.2};
  rob_open.yaw_map = 2.35;
  auto r3 = analyzer.evaluate(1.4, map, rob_open, {});
  EXPECT_FALSE(r3.blind_corner_approaching);
}

TEST(SemanticMapTest, AffordanceSupportsKinematicDwellAndPureSpatialModes)
{
  SemanticMapData map;
  SemanticAffordance aff;
  aff.id = "aff_vending";
  aff.category = "vending_machine";
  aff.polygon = {{2.0, 0.0}, {4.0, 0.0}, {4.0, 2.0}, {2.0, 2.0}};
  aff.min_pt = {2.0, 0.0};
  aff.max_pt = {4.0, 2.0};
  aff.centroid = {3.0, 1.0};
  aff.area_m2 = 4.0;
  map.affordances.push_back(aff);

  RobotSemanticInput rob;
  rob.pos_map = {0.0, 1.0};

  PedestrianSemanticInput fast_ped;
  fast_ped.id = "p0001";
  fast_ped.pos_map = {3.0, 1.0};
  fast_ped.vel_map = {1.2, 0.0};
  fast_ped.detected = true;

  // Mode A: Kinematic / dwell required (default true)
  SemanticAnalyzerConfig cfg_kin;
  cfg_kin.affordance_require_dwell_or_low_speed = true;
  cfg_kin.affordance_max_active_speed_mps = 0.35;
  cfg_kin.affordance_min_dwell_sec = 0.50;
  SemanticAnalyzer analyzer_kin(cfg_kin);

  // Brief pass by fast pedestrian -> NOT active yet
  auto r_fast_t0 = analyzer_kin.evaluate(10.0, map, rob, {fast_ped});
  EXPECT_FALSE(r_fast_t0.affordance_active);

  // Still fast after >= 0.5s dwell -> NOW active via dwell threshold
  auto r_fast_t1 = analyzer_kin.evaluate(10.6, map, rob, {fast_ped});
  EXPECT_TRUE(r_fast_t1.affordance_active);
  ASSERT_EQ(r_fast_t1.active_affordance_ids.size(), 1u);
  EXPECT_EQ(r_fast_t1.active_affordance_ids[0], "aff_vending");

  // Stationary pedestrian triggers immediately
  PedestrianSemanticInput slow_ped = fast_ped;
  slow_ped.id = "p0002";
  slow_ped.vel_map = {0.05, 0.0};
  slow_ped.is_stationary = true;
  analyzer_kin.reset();
  auto r_slow = analyzer_kin.evaluate(12.0, map, rob, {slow_ped});
  EXPECT_TRUE(r_slow.affordance_active);

  // Mode B: Pure spatial mode (false) -> fast pedestrian activates immediately
  SemanticAnalyzerConfig cfg_spatial;
  cfg_spatial.affordance_require_dwell_or_low_speed = false;
  SemanticAnalyzer analyzer_spatial(cfg_spatial);
  auto r_spatial = analyzer_spatial.evaluate(20.0, map, rob, {fast_ped});
  EXPECT_TRUE(r_spatial.affordance_active);
}

TEST(SemanticMapTest, DetectsZoneTransitionOnCorridorDisappearanceVsMidCorridorLoss)
{
  SemanticMapData map;
  SemanticZone west;
  west.id = "zone_west";
  west.zone_type = "corridor_narrow";
  west.polygon = {{-8.0, 0.0}, {0.0, 0.0}, {0.0, 2.0}, {-8.0, 2.0}};
  west.min_pt = {-8.0, 0.0};
  west.max_pt = {0.0, 2.0};
  west.centroid = {-4.0, 1.0};
  west.area_m2 = 16.0;

  SemanticZone north;
  north.id = "zone_north";
  north.zone_type = "corridor_wide";
  north.polygon = {{0.0, 0.0}, {2.5, 0.0}, {2.5, 8.0}, {0.0, 8.0}};
  north.min_pt = {0.0, 0.0};
  north.max_pt = {2.5, 8.0};
  north.centroid = {1.25, 4.0};
  north.area_m2 = 20.0;

  map.zones.push_back(west);
  map.zones.push_back(north);

  SemanticAnalyzerConfig cfg;
  cfg.zone_transition_boundary_gate_m = 2.0;
  cfg.zone_transition_min_speed_mps = 0.15;
  cfg.zone_transition_hold_sec = 3.0;
  SemanticAnalyzer analyzer(cfg);

  RobotSemanticInput rob;
  rob.pos_map = {-5.0, 1.0};

  // Case 1: Pedestrian walking east toward zone_north near boundary, then lost/occluded
  PedestrianSemanticInput ped_turn;
  ped_turn.id = "p0010";
  ped_turn.pos_map = {-0.5, 1.2};
  ped_turn.vel_map = {0.9, 0.2};
  ped_turn.detected = true;
  ped_turn.occlusion_state = "visible";

  auto r0 = analyzer.evaluate(1.0, map, rob, {ped_turn});
  EXPECT_FALSE(r0.pedestrian_changed_zone);

  ped_turn.detected = false;
  ped_turn.occlusion_state = "lost";
  auto r1 = analyzer.evaluate(1.2, map, rob, {ped_turn});
  ASSERT_TRUE(r1.pedestrian_changed_zone);
  ASSERT_EQ(r1.zone_transitions.size(), 1u);
  EXPECT_EQ(r1.zone_transitions[0].from_zone_id, "zone_west");
  EXPECT_EQ(r1.zone_transitions[0].to_zone_id, "zone_north");
  EXPECT_EQ(r1.zone_transitions[0].reason, "lost_into_zone");

  // Still held within 3.0s
  auto r_hold = analyzer.evaluate(3.5, map, rob, {});
  EXPECT_TRUE(r_hold.pedestrian_changed_zone);

  // Expired after > 3.0s
  auto r_exp = analyzer.evaluate(4.5, map, rob, {});
  EXPECT_FALSE(r_exp.pedestrian_changed_zone);

  // Case 2: Stationary pedestrian lost mid-corridor (far from boundary) -> NO zone transition
  PedestrianSemanticInput ped_mid;
  ped_mid.id = "p0020";
  ped_mid.pos_map = {-5.0, 1.0};
  ped_mid.vel_map = {0.0, 0.0};
  ped_mid.is_stationary = true;
  ped_mid.detected = true;
  analyzer.evaluate(5.0, map, rob, {ped_mid});

  ped_mid.detected = false;
  ped_mid.occlusion_state = "lost";
  auto r_mid = analyzer.evaluate(5.2, map, rob, {ped_mid});
  EXPECT_FALSE(r_mid.pedestrian_changed_zone);
}

TEST(SemanticMapTest, GeneratesValidColladaDaeIconWrapper)
{
  const auto scratch_dir = std::filesystem::path(
    "/home/leonardo/.gemini/antigravity/brain/12952b9b-48f6-4afc-a40c-efad03148929/scratch");
  std::filesystem::create_directories(scratch_dir);
  const auto dae_path = scratch_dir / "test_icon_quad.dae";
  const std::string png_path = "/tmp/sample_chair.png";

  std::string err;
  ASSERT_TRUE(writeTexturedQuadColladaDae(dae_path.string(), png_path, &err)) << err;

  std::ifstream ifs(dae_path);
  ASSERT_TRUE(ifs.is_open());
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string xml = oss.str();

  EXPECT_NE(xml.find("<COLLADA"), std::string::npos);
  EXPECT_NE(xml.find("file:///tmp/sample_chair.png"), std::string::npos);
  EXPECT_NE(xml.find("<triangles"), std::string::npos);

  std::error_code ec;
  std::filesystem::remove(dae_path, ec);
}

TEST(SemanticMapTest, TracksSemanticDecisionTransitionsForDiagnostics)
{
  SemanticDecisionTracker tracker;

  SemanticEvaluationResult base;
  base.robot_zone_id = "zone_west";
  base.robot_zone_type = "corridor_narrow";
  base.local_predicate = "corridor";

  // First update establishes baseline
  auto d0 = tracker.update(base);
  EXPECT_TRUE(d0.changed);
  EXPECT_FALSE(d0.has_alert);
  EXPECT_NE(d0.summary_message.find("NOMINAL"), std::string::npos);

  // Identical state -> no change event
  auto d1 = tracker.update(base);
  EXPECT_FALSE(d1.changed);
  EXPECT_TRUE(d1.triggers.empty());

  // Enter blind corner -> alert WARN & trigger blind_corner_entered
  auto bc_state = base;
  bc_state.blind_corner_approaching = true;
  bc_state.active_blind_corner_id = "bc_1";
  bc_state.blind_corner_distance_m = 1.40;
  auto d2 = tracker.update(bc_state);
  EXPECT_TRUE(d2.changed);
  EXPECT_TRUE(d2.has_alert);
  EXPECT_NE(
    std::find(d2.triggers.begin(), d2.triggers.end(), "blind_corner_entered"),
    d2.triggers.end());
  EXPECT_NE(d2.summary_message.find("BLIND_CORNER"), std::string::npos);

  // Activate affordance + pedestrian zone change
  auto multi_state = bc_state;
  multi_state.affordance_active = true;
  multi_state.active_affordance_ids = {"aff_chairs"};
  multi_state.active_affordance_categories = {"chairs"};
  multi_state.pedestrian_changed_zone = true;
  ZoneTransitionEvent ev;
  ev.pedestrian_id = "p0001";
  ev.from_zone_id = "zone_west";
  ev.to_zone_id = "zone_north";
  ev.reason = "lost_into_zone";
  multi_state.zone_transitions.push_back(ev);
  auto d3 = tracker.update(multi_state);
  EXPECT_TRUE(d3.changed);
  EXPECT_TRUE(d3.has_alert);
  EXPECT_NE(
    std::find(d3.triggers.begin(), d3.triggers.end(), "affordance_activated"),
    d3.triggers.end());
  EXPECT_NE(
    std::find(d3.triggers.begin(), d3.triggers.end(), "pedestrian_zone_changed"),
    d3.triggers.end());

  // Clear back to base -> triggers *_cleared / *_deactivated and clears alert
  auto d4 = tracker.update(base);
  EXPECT_TRUE(d4.changed);
  EXPECT_FALSE(d4.has_alert);
  EXPECT_NE(
    std::find(d4.triggers.begin(), d4.triggers.end(), "blind_corner_cleared"),
    d4.triggers.end());
  EXPECT_NE(
    std::find(d4.triggers.begin(), d4.triggers.end(), "affordance_deactivated"),
    d4.triggers.end());
  EXPECT_NE(
    std::find(d4.triggers.begin(), d4.triggers.end(), "pedestrian_zone_change_cleared"),
    d4.triggers.end());
}

