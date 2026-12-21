#include "social_perception/semantic_map.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_set>

namespace social_perception
{
namespace
{

bool parseVec2(const YAML::Node & node, Eigen::Vector2d & out)
{
  if (!node || !node.IsSequence() || node.size() < 2) {
    return false;
  }
  const double x = node[0].as<double>();
  const double y = node[1].as<double>();
  if (!std::isfinite(x) || !std::isfinite(y)) {
    return false;
  }
  out.x() = x;
  out.y() = y;
  return true;
}

void computePolygonStats(
  const std::vector<Eigen::Vector2d> & poly,
  Eigen::Vector2d & min_pt,
  Eigen::Vector2d & max_pt,
  Eigen::Vector2d & centroid,
  double & area)
{
  if (poly.empty()) {
    min_pt.setZero();
    max_pt.setZero();
    centroid.setZero();
    area = 0.0;
    return;
  }
  min_pt = poly[0];
  max_pt = poly[0];
  Eigen::Vector2d sum = Eigen::Vector2d::Zero();
  for (const auto & p : poly) {
    min_pt.x() = std::min(min_pt.x(), p.x());
    min_pt.y() = std::min(min_pt.y(), p.y());
    max_pt.x() = std::max(max_pt.x(), p.x());
    max_pt.y() = std::max(max_pt.y(), p.y());
    sum += p;
  }
  centroid = sum / static_cast<double>(poly.size());
  area = std::abs(polygonSignedArea(poly));
}

bool pointInTriangle(
  const Eigen::Vector2d & p,
  const Eigen::Vector2d & a,
  const Eigen::Vector2d & b,
  const Eigen::Vector2d & c)
{
  auto cross2 = [](const Eigen::Vector2d & u, const Eigen::Vector2d & v) {
      return u.x() * v.y() - u.y() * v.x();
    };
  const double c1 = cross2(b - a, p - a);
  const double c2 = cross2(c - b, p - b);
  const double c3 = cross2(a - c, p - c);
  constexpr double kEps = -1e-10;
  return (c1 >= kEps && c2 >= kEps && c3 >= kEps);
}

std::string xmlEscape(const std::string & s)
{
  std::string out;
  out.reserve(s.size() + 8);
  for (char ch : s) {
    switch (ch) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&apos;"; break;
      default: out += ch; break;
    }
  }
  return out;
}

std::string encodeFileUri(const std::string & abs_path)
{
  std::string out = "file://";
  for (unsigned char c : abs_path) {
    if (std::isalnum(c) || c == '/' || c == '-' || c == '_' || c == '.' || c == '~') {
      out.push_back(static_cast<char>(c));
    } else {
      static constexpr char kHex[] = "0123456789ABCDEF";
      out.push_back('%');
      out.push_back(kHex[(c >> 4) & 0x0F]);
      out.push_back(kHex[c & 0x0F]);
    }
  }
  return out;
}

bool parseFromYamlNode(const YAML::Node & root, SemanticMapData & map, std::string * error_out)
{
  if (!root || !root.IsMap()) {
    if (error_out) {
      *error_out = "Semantic YAML root must be a mapping.";
    }
    return false;
  }

  map.clear();
  if (root["schema_version"]) {
    map.schema_version = root["schema_version"].as<int>(1);
  }
  if (root["frame_id"]) {
    map.frame_id = root["frame_id"].as<std::string>("map");
  }
  if (const auto ref = root["map_reference"]; ref && ref.IsMap()) {
    map.map_reference.map_name = ref["map_name"].as<std::string>("");
    map.map_reference.map_yaml = ref["map_yaml"].as<std::string>("map.yaml");
    map.map_reference.image = ref["image"].as<std::string>("map.pgm");
    map.map_reference.resolution = ref["resolution"].as<double>(0.05);
    map.map_reference.width = ref["width"].as<int>(0);
    map.map_reference.height = ref["height"].as<int>(0);
    if (const auto o = ref["origin"]; o && o.IsSequence() && o.size() >= 2) {
      map.map_reference.origin.x() = o[0].as<double>(0.0);
      map.map_reference.origin.y() = o[1].as<double>(0.0);
      map.map_reference.origin.z() = (o.size() >= 3) ? o[2].as<double>(0.0) : 0.0;
    }
  }

  if (const auto zones = root["zones"]; zones && zones.IsSequence()) {
    for (const auto & zn : zones) {
      if (!zn.IsMap()) {
        continue;
      }
      SemanticZone z;
      z.id = zn["id"].as<std::string>("");
      z.label = zn["label"].as<std::string>(z.id);
      z.zone_type = zn["zone_type"].as<std::string>("corridor_wide");
      z.corridor_width_m = std::max(0.1, zn["corridor_width_m"].as<double>(2.0));
      if (const auto poly = zn["polygon"]; poly && poly.IsSequence()) {
        for (const auto & pn : poly) {
          Eigen::Vector2d pt;
          if (parseVec2(pn, pt)) {
            z.polygon.push_back(pt);
          }
        }
      }
      if (z.id.empty() || z.polygon.size() < 3) {
        if (error_out) {
          *error_out = "Invalid zone entry (requires non-empty id and >= 3 finite polygon points).";
        }
        return false;
      }
      z.has_flow_arrow = zn["has_flow_arrow"].as<bool>(false);
      if (z.has_flow_arrow) {
        if (!parseVec2(zn["flow_start"], z.flow_start) ||
          !parseVec2(zn["flow_end"], z.flow_end))
        {
          z.has_flow_arrow = false;
        }
      }
      computePolygonStats(z.polygon, z.min_pt, z.max_pt, z.centroid, z.area_m2);
      map.zones.push_back(std::move(z));
    }
  }

  if (const auto portals = root["portals"]; portals && portals.IsSequence()) {
    for (const auto & pn : portals) {
      if (!pn.IsMap()) {
        continue;
      }
      SemanticPortal p;
      p.id = pn["id"].as<std::string>("");
      p.label = pn["label"].as<std::string>(p.id);
      p.portal_type = pn["portal_type"].as<std::string>("free");
      if (p.id.empty() || !parseVec2(pn["p1"], p.p1) || !parseVec2(pn["p2"], p.p2)) {
        if (error_out) {
          *error_out = "Invalid portal entry (requires id, finite p1 and p2).";
        }
        return false;
      }
      p.trigger_radius_m = std::max(0.1, pn["trigger_radius_m"].as<double>(1.5));
      if (const auto cz = pn["connects_zones"]; cz && cz.IsSequence()) {
        for (const auto & zn : cz) {
          p.connects_zones.push_back(zn.as<std::string>(""));
        }
      }
      map.portals.push_back(std::move(p));
    }
  }

  if (const auto bcs = root["blind_corners"]; bcs && bcs.IsSequence()) {
    for (const auto & bn : bcs) {
      if (!bn.IsMap()) {
        continue;
      }
      SemanticBlindCorner bc;
      bc.id = bn["id"].as<std::string>("");
      bc.label = bn["label"].as<std::string>(bc.id);
      if (bc.id.empty() ||
        !parseVec2(bn["vertex"], bc.vertex) ||
        !parseVec2(bn["arm1_end"], bc.arm1_end) ||
        !parseVec2(bn["arm2_end"], bc.arm2_end))
      {
        if (error_out) {
          *error_out = "Invalid blind_corner entry (requires id, vertex, arm1_end, arm2_end).";
        }
        return false;
      }
      bc.alert_radius_m = std::max(0.2, bn["alert_radius_m"].as<double>(2.5));
      map.blind_corners.push_back(std::move(bc));
    }
  }

  if (const auto elems = root["interactive_elements"]; elems && elems.IsSequence()) {
    for (const auto & en : elems) {
      if (!en.IsMap()) {
        continue;
      }
      SemanticInteractiveElement el;
      el.id = en["id"].as<std::string>("");
      el.label = en["label"].as<std::string>(el.id);
      if (el.id.empty() || !parseVec2(en["position"], el.position)) {
        if (error_out) {
          *error_out = "Invalid interactive_element entry (requires id and position).";
        }
        return false;
      }
      el.interaction_mode = en["interaction_mode"].as<std::string>("R/U");
      el.critical = en["critical"].as<bool>(false);
      el.interaction_radius_m = std::max(0.1, en["interaction_radius_m"].as<double>(0.8));
      map.interactive_elements.push_back(std::move(el));
    }
  }

  if (const auto affs = root["affordances"]; affs && affs.IsSequence()) {
    for (const auto & an : affs) {
      if (!an.IsMap()) {
        continue;
      }
      SemanticAffordance aff;
      aff.id = an["id"].as<std::string>("");
      aff.label = an["label"].as<std::string>(aff.id);
      aff.category = an["category"].as<std::string>("chairs");
      aff.linked_element_id = an["linked_element_id"].as<std::string>("");
      if (const auto poly = an["polygon"]; poly && poly.IsSequence()) {
        for (const auto & pn : poly) {
          Eigen::Vector2d pt;
          if (parseVec2(pn, pt)) {
            aff.polygon.push_back(pt);
          }
        }
      }
      if (aff.id.empty() || aff.polygon.size() < 3) {
        if (error_out) {
          *error_out = "Invalid affordance entry (requires id and >= 3 polygon points).";
        }
        return false;
      }
      computePolygonStats(aff.polygon, aff.min_pt, aff.max_pt, aff.centroid, aff.area_m2);
      map.affordances.push_back(std::move(aff));
    }
  }

  if (const auto icons = root["icons"]; icons && icons.IsSequence()) {
    for (const auto & in : icons) {
      if (!in.IsMap()) {
        continue;
      }
      SemanticIcon ic;
      ic.id = in["id"].as<std::string>("");
      ic.label = in["label"].as<std::string>(ic.id);
      ic.icon_file = in["icon_file"].as<std::string>("");
      if (ic.id.empty() || ic.icon_file.empty() || !parseVec2(in["position"], ic.position)) {
        if (error_out) {
          *error_out = "Invalid icon entry (requires id, icon_file and position).";
        }
        return false;
      }
      ic.width_m = std::max(0.05, in["width_m"].as<double>(0.8));
      ic.height_m = std::max(0.05, in["height_m"].as<double>(0.8));
      ic.yaw_rad = in["yaw_rad"].as<double>(0.0);
      ic.opacity = std::clamp(in["opacity"].as<double>(1.0), 0.1, 1.0);
      map.icons.push_back(std::move(ic));
    }
  }

  return true;
}

}  // namespace

void SemanticMapData::clear()
{
  schema_version = 1;
  frame_id = "map";
  map_reference = SemanticMapReference{};
  zones.clear();
  portals.clear();
  blind_corners.clear();
  interactive_elements.clear();
  affordances.clear();
  icons.clear();
}

bool SemanticMapData::loadFromYamlFile(const std::string & path, std::string * error_out)
{
  try {
    YAML::Node root = YAML::LoadFile(path);
    return parseFromYamlNode(root, *this, error_out);
  } catch (const std::exception & exc) {
    if (error_out) {
      *error_out = std::string("Failed to load YAML file '") + path + "': " + exc.what();
    }
    return false;
  }
}

bool SemanticMapData::loadFromYamlString(const std::string & yaml_content, std::string * error_out)
{
  try {
    YAML::Node root = YAML::Load(yaml_content);
    return parseFromYamlNode(root, *this, error_out);
  } catch (const std::exception & exc) {
    if (error_out) {
      *error_out = std::string("Failed to parse semantic YAML: ") + exc.what();
    }
    return false;
  }
}

double polygonSignedArea(const std::vector<Eigen::Vector2d> & poly)
{
  if (poly.size() < 3) {
    return 0.0;
  }
  double s = 0.0;
  for (size_t i = 0; i < poly.size(); ++i) {
    const auto & a = poly[i];
    const auto & b = poly[(i + 1) % poly.size()];
    s += a.x() * b.y() - b.x() * a.y();
  }
  return 0.5 * s;
}

bool pointInPolygon(const Eigen::Vector2d & pt, const std::vector<Eigen::Vector2d> & poly)
{
  if (poly.size() < 3 || !pt.allFinite()) {
    return false;
  }
  bool inside = false;
  for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
    const auto & pi = poly[i];
    const auto & pj = poly[j];
    const bool crosses_y = (pi.y() > pt.y()) != (pj.y() > pt.y());
    if (crosses_y) {
      const double denom = pj.y() - pi.y();
      if (std::abs(denom) > 1e-12) {
        const double x_int = (pj.x() - pi.x()) * (pt.y() - pi.y()) / denom + pi.x();
        if (pt.x() < x_int) {
          inside = !inside;
        }
      }
    }
  }
  return inside;
}

double distancePointToSegment(
  const Eigen::Vector2d & pt,
  const Eigen::Vector2d & a,
  const Eigen::Vector2d & b,
  Eigen::Vector2d * closest_out)
{
  const Eigen::Vector2d ab = b - a;
  const double len2 = ab.squaredNorm();
  double t = 0.0;
  if (len2 > 1e-12) {
    t = std::clamp((pt - a).dot(ab) / len2, 0.0, 1.0);
  }
  const Eigen::Vector2d closest = a + t * ab;
  if (closest_out) {
    *closest_out = closest;
  }
  return (pt - closest).norm();
}

double distanceToPolygon(const Eigen::Vector2d & pt, const std::vector<Eigen::Vector2d> & poly)
{
  if (poly.size() < 3) {
    return std::numeric_limits<double>::infinity();
  }
  if (pointInPolygon(pt, poly)) {
    return 0.0;
  }
  double best = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < poly.size(); ++i) {
    const double d = distancePointToSegment(pt, poly[i], poly[(i + 1) % poly.size()]);
    if (d < best) {
      best = d;
    }
  }
  return best;
}

std::vector<Eigen::Vector2d> triangulatePolygonEarClipping(
  const std::vector<Eigen::Vector2d> & poly)
{
  std::vector<Eigen::Vector2d> triangles;
  if (poly.size() < 3) {
    return triangles;
  }

  // Deduplicate consecutive near-identical vertices
  std::vector<Eigen::Vector2d> verts;
  verts.reserve(poly.size());
  for (const auto & p : poly) {
    if (!p.allFinite()) {
      continue;
    }
    if (verts.empty() || (p - verts.back()).norm() > 1e-7) {
      verts.push_back(p);
    }
  }
  if (verts.size() > 2 && (verts.front() - verts.back()).norm() <= 1e-7) {
    verts.pop_back();
  }
  if (verts.size() < 3) {
    return triangles;
  }

  // Ensure CCW winding
  if (polygonSignedArea(verts) < 0.0) {
    std::reverse(verts.begin(), verts.end());
  }

  std::vector<size_t> indices(verts.size());
  for (size_t i = 0; i < verts.size(); ++i) {
    indices[i] = i;
  }

  triangles.reserve((verts.size() - 2) * 3);
  int guard = static_cast<int>(verts.size() * verts.size()) + 10;

  while (indices.size() > 3 && guard-- > 0) {
    bool clipped = false;
    const size_t m = indices.size();
    for (size_t i = 0; i < m; ++i) {
      const size_t i_prev = indices[(i + m - 1) % m];
      const size_t i_curr = indices[i];
      const size_t i_next = indices[(i + 1) % m];

      const Eigen::Vector2d & a = verts[i_prev];
      const Eigen::Vector2d & b = verts[i_curr];
      const Eigen::Vector2d & c = verts[i_next];

      const Eigen::Vector2d ab = b - a;
      const Eigen::Vector2d bc = c - b;
      const double cross = ab.x() * bc.y() - ab.y() * bc.x();
      if (cross <= 1e-10) {
        continue;  // Reflex or collinear
      }

      bool contains_other = false;
      for (size_t k = 0; k < m; ++k) {
        const size_t idx = indices[k];
        if (idx == i_prev || idx == i_curr || idx == i_next) {
          continue;
        }
        if (pointInTriangle(verts[idx], a, b, c)) {
          contains_other = true;
          break;
        }
      }
      if (contains_other) {
        continue;
      }

      triangles.push_back(a);
      triangles.push_back(b);
      triangles.push_back(c);
      indices.erase(indices.begin() + static_cast<std::ptrdiff_t>(i));
      clipped = true;
      break;
    }
    if (!clipped) {
      break;  // Self-intersecting or degenerate polygon
    }
  }

  if (indices.size() == 3) {
    triangles.push_back(verts[indices[0]]);
    triangles.push_back(verts[indices[1]]);
    triangles.push_back(verts[indices[2]]);
  }
  return triangles;
}

bool writeTexturedQuadColladaDae(
  const std::string & dae_output_path,
  const std::string & png_abs_path,
  std::string * error_out)
{
  try {
    const std::filesystem::path out_path(dae_output_path);
    if (out_path.has_parent_path()) {
      std::filesystem::create_directories(out_path.parent_path());
    }
    const std::string uri = xmlEscape(encodeFileUri(png_abs_path));

    std::ostringstream oss;
    oss << R"(<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset>
    <up_axis>Z_UP</up_axis>
  </asset>
  <library_images>
    <image id="icon_img" name="icon_img">
      <init_from>)" << uri << R"(</init_from>
    </image>
  </library_images>
  <library_effects>
    <effect id="icon_effect">
      <profile_COMMON>
        <newparam sid="icon_surface">
          <surface type="2D">
            <init_from>icon_img</init_from>
          </surface>
        </newparam>
        <newparam sid="icon_sampler">
          <sampler2D>
            <source>icon_surface</source>
          </sampler2D>
        </newparam>
        <technique sid="common">
          <lambert>
            <emission>
              <texture texture="icon_sampler" texcoord="UVMap"/>
            </emission>
            <diffuse>
              <texture texture="icon_sampler" texcoord="UVMap"/>
            </diffuse>
            <transparency>
              <float>1.0</float>
            </transparency>
          </lambert>
        </technique>
      </profile_COMMON>
    </effect>
  </library_effects>
  <library_materials>
    <material id="icon_mat" name="icon_mat">
      <instance_effect url="#icon_effect"/>
    </material>
  </library_materials>
  <library_geometries>
    <geometry id="quad_geom" name="quad_geom">
      <mesh>
        <source id="quad_pos">
          <float_array id="quad_pos_arr" count="12">-0.5 -0.5 0 0.5 -0.5 0 0.5 0.5 0 -0.5 0.5 0</float_array>
          <technique_common>
            <accessor source="#quad_pos_arr" count="4" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="quad_norm">
          <float_array id="quad_norm_arr" count="3">0 0 1</float_array>
          <technique_common>
            <accessor source="#quad_norm_arr" count="1" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="quad_uv">
          <float_array id="quad_uv_arr" count="8">0 0 1 0 1 1 0 1</float_array>
          <technique_common>
            <accessor source="#quad_uv_arr" count="4" stride="2">
              <param name="S" type="float"/>
              <param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="quad_verts">
          <input semantic="POSITION" source="#quad_pos"/>
        </vertices>
        <triangles material="icon_mat_sym" count="2">
          <input semantic="VERTEX" source="#quad_verts" offset="0"/>
          <input semantic="NORMAL" source="#quad_norm" offset="1"/>
          <input semantic="TEXCOORD" source="#quad_uv" offset="2" set="0"/>
          <p>0 0 0 1 0 1 2 0 2 0 0 0 2 0 2 3 0 3</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
  <library_visual_scenes>
    <visual_scene id="Scene" name="Scene">
      <node id="Quad" name="Quad" type="NODE">
        <instance_geometry url="#quad_geom">
          <bind_material>
            <technique_common>
              <instance_material symbol="icon_mat_sym" target="#icon_mat">
                <bind_vertex_input semantic="UVMap" input_semantic="TEXCOORD" input_set="0"/>
              </instance_material>
            </technique_common>
          </bind_material>
        </instance_geometry>
      </node>
    </visual_scene>
  </library_visual_scenes>
  <scene>
    <instance_visual_scene url="#Scene"/>
  </scene>
</COLLADA>
)";

    std::ofstream ofs(dae_output_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
      if (error_out) {
        *error_out = "Unable to open DAE output path: " + dae_output_path;
      }
      return false;
    }
    ofs << oss.str();
    return ofs.good();
  } catch (const std::exception & exc) {
    if (error_out) {
      *error_out = exc.what();
    }
    return false;
  }
}

SemanticAnalyzer::SemanticAnalyzer(const SemanticAnalyzerConfig & config)
: config_(config)
{}

void SemanticAnalyzer::setConfig(const SemanticAnalyzerConfig & config)
{
  config_ = config;
}

void SemanticAnalyzer::reset()
{
  last_eval_sec_ = -1.0;
  last_active_blind_corner_id_.clear();
  affordance_dwell_start_sec_.clear();
  track_memory_.clear();
  active_transitions_.clear();
}

std::string SemanticAnalyzer::mapZoneTypeToLocal(const std::string & zone_type)
{
  if (zone_type == "corridor_wide" || zone_type == "corridor_narrow") {
    return "corridor";
  }
  if (zone_type == "room") {
    return "room";
  }
  if (zone_type == "hall" || zone_type == "elevator_hall") {
    return "hall";
  }
  return "open";
}

std::string SemanticAnalyzer::findZoneId(
  const SemanticMapData & map,
  const Eigen::Vector2d & pt,
  std::string * zone_type_out,
  double * width_out) const
{
  std::string best_id;
  std::string best_type = "open";
  double best_width = 2.5;
  double best_area = std::numeric_limits<double>::infinity();

  for (const auto & z : map.zones) {
    if (pt.x() < z.min_pt.x() || pt.x() > z.max_pt.x() ||
      pt.y() < z.min_pt.y() || pt.y() > z.max_pt.y())
    {
      continue;
    }
    if (pointInPolygon(pt, z.polygon) && z.area_m2 < best_area) {
      best_area = z.area_m2;
      best_id = z.id;
      best_type = z.zone_type;
      best_width = z.corridor_width_m;
    }
  }
  if (zone_type_out) {
    *zone_type_out = best_type;
  }
  if (width_out) {
    *width_out = best_width;
  }
  return best_id;
}

SemanticEvaluationResult SemanticAnalyzer::evaluate(
  double now_sec,
  const SemanticMapData & map,
  const RobotSemanticInput & robot,
  const std::vector<PedestrianSemanticInput> & people)
{
  // Auto-reset on backwards clock jump (ros2 bag play --loop)
  if (last_eval_sec_ >= 0.0 && now_sec < last_eval_sec_ - 0.5) {
    reset();
  }
  last_eval_sec_ = now_sec;

  SemanticEvaluationResult res;

  // 1. Robot zone & heading direction
  Eigen::Vector2d d_hat(std::cos(robot.yaw_map), std::sin(robot.yaw_map));
  if (robot.valid && robot.pos_map.allFinite()) {
    res.robot_zone_id = findZoneId(map, robot.pos_map, &res.robot_zone_type, &res.corridor_width_m);
    res.local_predicate = mapZoneTypeToLocal(res.robot_zone_type);
    if (robot.vel_map.allFinite() &&
      robot.vel_map.norm() >= config_.blind_corner_min_speed_for_vel_heading_mps)
    {
      d_hat = robot.vel_map.normalized();
    }

    // 2. Portals
    const double cos_portal = std::cos(config_.portal_approach_half_angle_rad);
    double best_portal_d = std::numeric_limits<double>::infinity();
    for (const auto & p : map.portals) {
      Eigen::Vector2d closest;
      const double d = distancePointToSegment(robot.pos_map, p.p1, p.p2, &closest);
      if (d > p.trigger_radius_m) {
        continue;
      }
      const Eigen::Vector2d to_portal = closest - robot.pos_map;
      const double norm = to_portal.norm();
      const bool heading_ok = (norm <= 0.35) || ((to_portal / norm).dot(d_hat) >= cos_portal);
      if (heading_ok && d < best_portal_d) {
        best_portal_d = d;
        res.portal_approaching = true;
        res.portal_restricted = (p.portal_type == "restricted");
        res.active_portal_id = p.id;
        res.portal_distance_m = d;
      }
    }

    // 3. Blind corners (distance + heading toward vertex + one wall arm still occluded)
    const double cos_bc = std::cos(config_.blind_corner_approach_half_angle_rad);
    double best_bc_d = std::numeric_limits<double>::infinity();
    for (const auto & bc : map.blind_corners) {
      const Eigen::Vector2d w1 = bc.arm1_end - bc.vertex;
      const Eigen::Vector2d w2 = bc.arm2_end - bc.vertex;
      if (w1.norm() < 1e-4 || w2.norm() < 1e-4) {
        continue;
      }
      const Eigen::Vector2d w1_hat = w1.normalized();
      const Eigen::Vector2d w2_hat = w2.normalized();
      const Eigen::Vector2d bisector = w1_hat + w2_hat;
      if (bisector.norm() < 1e-4) {
        continue;
      }
      const Eigen::Vector2d b_hat = bisector.normalized();

      auto outwardNormal = [&b_hat](const Eigen::Vector2d & wh) {
          Eigen::Vector2d n(-wh.y(), wh.x());
          if (n.dot(b_hat) > 0.0) {
            n = -n;
          }
          return n;
        };
      const Eigen::Vector2d n1_hat = outwardNormal(w1_hat);
      const Eigen::Vector2d n2_hat = outwardNormal(w2_hat);

      const Eigen::Vector2d rel = robot.pos_map - bc.vertex;
      const double dist = rel.norm();
      const bool was_active = (bc.id == last_active_blind_corner_id_);
      const double r_eff = was_active
        ? (bc.alert_radius_m * config_.blind_corner_hysteresis_scale)
        : bc.alert_radius_m;
      if (dist > r_eff) {
        continue;
      }

      // Check robot is not deep inside the solid wall wedge behind the corner
      const double s1 = rel.dot(n1_hat);
      const double s2 = rel.dot(n2_hat);
      if (s1 < -0.25 && s2 < -0.25) {
        continue;
      }

      // At least one arm must still be occluded from robot's viewpoint.
      // Once both s1 > clearance and s2 > clearance, robot sees both wall faces cleanly.
      const bool arm_occluded = (std::min(s1, s2) <= config_.blind_corner_wall_clearance_m);
      if (!arm_occluded) {
        continue;
      }

      const bool heading_ok = (dist <= 0.20) || ((-rel / dist).dot(d_hat) >= cos_bc);
      if (!heading_ok) {
        continue;
      }

      if (dist < best_bc_d) {
        best_bc_d = dist;
        res.blind_corner_approaching = true;
        res.active_blind_corner_id = bc.id;
        res.blind_corner_distance_m = dist;
      }
    }
    last_active_blind_corner_id_ = res.active_blind_corner_id;
  }

  // 4. Affordances (Activity Spaces) & Critical Interactive Elements
  std::unordered_set<std::string> present_dwell_keys;
  std::unordered_set<std::string> active_aff_set;
  double best_aff_dist = std::numeric_limits<double>::infinity();

  for (const auto & p : people) {
    if (!p.detected || !p.pos_map.allFinite() || p.occlusion_state == "lost") {
      continue;
    }

    // Critical interactive element proximity check
    for (const auto & elem : map.interactive_elements) {
      if (!elem.critical) {
        continue;
      }
      if ((p.pos_map - elem.position).norm() <= elem.interaction_radius_m) {
        res.critical_interaction_active = true;
      }
    }

    const double speed = p.vel_map.allFinite() ? p.vel_map.norm() : 0.0;
    for (const auto & aff : map.affordances) {
      if (p.pos_map.x() < aff.min_pt.x() - config_.affordance_polygon_margin_m ||
        p.pos_map.x() > aff.max_pt.x() + config_.affordance_polygon_margin_m ||
        p.pos_map.y() < aff.min_pt.y() - config_.affordance_polygon_margin_m ||
        p.pos_map.y() > aff.max_pt.y() + config_.affordance_polygon_margin_m)
      {
        continue;
      }
      const double poly_d = distanceToPolygon(p.pos_map, aff.polygon);
      if (poly_d > config_.affordance_polygon_margin_m) {
        continue;
      }

      const std::string dwell_key = p.id + "|" + aff.id;
      present_dwell_keys.insert(dwell_key);
      auto [it, inserted] = affordance_dwell_start_sec_.emplace(dwell_key, now_sec);
      const double dwell_sec = inserted ? 0.0 : std::max(0.0, now_sec - it->second);

      const bool is_active = !config_.affordance_require_dwell_or_low_speed ||
        p.is_stationary ||
        (speed <= config_.affordance_max_active_speed_mps) ||
        (dwell_sec >= config_.affordance_min_dwell_sec);

      if (is_active && active_aff_set.insert(aff.id).second) {
        res.affordance_active = true;
        res.active_affordance_ids.push_back(aff.id);
        res.active_affordance_categories.push_back(aff.category);
        if (robot.valid) {
          const double d_rob = (aff.centroid - robot.pos_map).norm();
          if (d_rob < best_aff_dist) {
            best_aff_dist = d_rob;
          }
        }
      }
    }
  }
  if (res.affordance_active && std::isfinite(best_aff_dist)) {
    res.nearest_active_affordance_distance_m = best_aff_dist;
  }

  for (auto it = affordance_dwell_start_sec_.begin(); it != affordance_dwell_start_sec_.end(); ) {
    if (present_dwell_keys.find(it->first) == present_dwell_keys.end()) {
      it = affordance_dwell_start_sec_.erase(it);
    } else {
      ++it;
    }
  }

  // 5. Pedestrian Zone Transitions (direct cross OR disappearance near boundary/portal/blind corner)
  const auto findZoneById = [&map](const std::string & zid) -> const SemanticZone * {
      for (const auto & z : map.zones) {
        if (z.id == zid) {
          return &z;
        }
      }
      return nullptr;
    };

  auto nearBoundaryPortalOrCorner = [&](const Eigen::Vector2d & pos, const std::string & zid) {
      const SemanticZone * z = findZoneById(zid);
      if (z && z->polygon.size() >= 3) {
        for (size_t i = 0; i < z->polygon.size(); ++i) {
          if (distancePointToSegment(pos, z->polygon[i], z->polygon[(i + 1) % z->polygon.size()]) <=
            config_.zone_transition_boundary_gate_m)
          {
            return true;
          }
        }
      }
      for (const auto & portal : map.portals) {
        if (distancePointToSegment(pos, portal.p1, portal.p2) <=
          config_.zone_transition_boundary_gate_m)
        {
          return true;
        }
      }
      for (const auto & bc : map.blind_corners) {
        if ((pos - bc.vertex).norm() <= config_.zone_transition_boundary_gate_m) {
          return true;
        }
      }
      return false;
    };

  for (const auto & p : people) {
    if (!p.pos_map.allFinite() || p.id.empty()) {
      continue;
    }
    auto & mem = track_memory_[p.id];
    const std::string curr_zone = findZoneId(map, p.pos_map);
    const bool is_visible = p.detected &&
      p.occlusion_state != "occluded" &&
      p.occlusion_state != "lost";

    if (is_visible) {
      if (mem.was_visible && !mem.last_zone_id.empty() && !curr_zone.empty() &&
        curr_zone != mem.last_zone_id)
      {
        ZoneTransitionEvent ev;
        ev.pedestrian_id = p.id;
        ev.from_zone_id = mem.last_zone_id;
        ev.to_zone_id = curr_zone;
        ev.reason = "direct_cross";
        ev.from_pos = mem.last_visible_pos;
        ev.to_pos = p.pos_map;
        ev.event_time_sec = now_sec;
        active_transitions_.push_back(std::move(ev));
      }
      mem.last_visible_pos = p.pos_map;
      if (!curr_zone.empty()) {
        mem.last_zone_id = curr_zone;
      }
      if (p.vel_map.allFinite()) {
        if (!p.is_stationary && p.vel_map.norm() >= 0.05) {
          mem.last_nonzero_vel = p.vel_map;
        } else if (p.is_stationary) {
          mem.last_nonzero_vel.setZero();
        }
      }
      mem.last_seen_sec = now_sec;
      mem.was_visible = true;
      mem.emitted_for_current_loss = false;
    } else if (mem.was_visible && !mem.emitted_for_current_loss && !mem.last_zone_id.empty()) {
      const double last_speed = mem.last_nonzero_vel.norm();
      if (last_speed >= config_.zone_transition_min_speed_mps &&
        nearBoundaryPortalOrCorner(mem.last_visible_pos, mem.last_zone_id))
      {
        static constexpr std::array<double, 5> kHorizons = {0.4, 0.8, 1.2, 1.6, 2.0};
        std::string target_zone;
        Eigen::Vector2d target_pos = mem.last_visible_pos;

        for (double tau : kHorizons) {
          const Eigen::Vector2d p_ext = mem.last_visible_pos + mem.last_nonzero_vel * tau;
          const std::string ext_zone = findZoneId(map, p_ext);
          if (!ext_zone.empty() && ext_zone != mem.last_zone_id) {
            target_zone = ext_zone;
            target_pos = p_ext;
            break;
          }
        }

        // Fallback: check portal connectivity if extrapolated ray crosses a portal
        if (target_zone.empty()) {
          const Eigen::Vector2d p_end = mem.last_visible_pos + mem.last_nonzero_vel * 1.6;
          for (const auto & portal : map.portals) {
            if (distancePointToSegment(p_end, portal.p1, portal.p2) <= 1.2 ||
              distancePointToSegment(mem.last_visible_pos, portal.p1, portal.p2) <= 1.0)
            {
              for (const auto & cz : portal.connects_zones) {
                if (!cz.empty() && cz != mem.last_zone_id) {
                  target_zone = cz;
                  target_pos = 0.5 * (portal.p1 + portal.p2);
                  break;
                }
              }
            }
            if (!target_zone.empty()) {
              break;
            }
          }
        }

        // Fallback: turning around a blind corner vertex out of the zone
        if (target_zone.empty()) {
          const Eigen::Vector2d p_ext = mem.last_visible_pos + mem.last_nonzero_vel * 1.2;
          for (const auto & bc : map.blind_corners) {
            if (distancePointToSegment(bc.vertex, mem.last_visible_pos, p_ext) <= 1.2 &&
              findZoneId(map, p_ext) != mem.last_zone_id)
            {
              target_zone = "adjacent_corridor";
              target_pos = p_ext;
              break;
            }
          }
        }

        if (!target_zone.empty()) {
          ZoneTransitionEvent ev;
          ev.pedestrian_id = p.id;
          ev.from_zone_id = mem.last_zone_id;
          ev.to_zone_id = target_zone;
          ev.reason = (!p.detected || p.occlusion_state == "lost")
            ? "lost_into_zone"
            : "occluded_at_corner";
          ev.from_pos = mem.last_visible_pos;
          ev.to_pos = target_pos;
          ev.event_time_sec = now_sec;
          active_transitions_.push_back(std::move(ev));
          mem.emitted_for_current_loss = true;
        }
      }
      mem.last_seen_sec = now_sec;
    }
  }

  // Prune stale transitions & track memory
  active_transitions_.erase(
    std::remove_if(
      active_transitions_.begin(), active_transitions_.end(),
      [now_sec, this](const ZoneTransitionEvent & ev) {
        return (now_sec - ev.event_time_sec) > config_.zone_transition_hold_sec;
      }),
    active_transitions_.end());

  for (auto it = track_memory_.begin(); it != track_memory_.end(); ) {
    if ((now_sec - it->second.last_seen_sec) > config_.track_memory_timeout_sec) {
      it = track_memory_.erase(it);
    } else {
      ++it;
    }
  }

  res.zone_transitions = active_transitions_;
  res.pedestrian_changed_zone = !active_transitions_.empty();
  return res;
}

void SemanticDecisionTracker::reset()
{
  has_prev_ = false;
  prev_robot_zone_id_.clear();
  prev_local_.clear();
  prev_bc_active_ = false;
  prev_bc_id_.clear();
  prev_portal_active_ = false;
  prev_portal_restricted_ = false;
  prev_portal_id_.clear();
  prev_aff_key_.clear();
  prev_critical_ = false;
  prev_trans_key_.clear();
}

SemanticDecisionDiff SemanticDecisionTracker::update(const SemanticEvaluationResult & eval)
{
  SemanticDecisionDiff diff;

  auto fmtDist = [](double d) {
      std::ostringstream oss;
      oss.precision(2);
      oss << std::fixed << d;
      return oss.str();
    };

  // Canonical deterministic keys for active affordances and zone transitions
  std::vector<std::string> aff_pairs;
  aff_pairs.reserve(eval.active_affordance_ids.size());
  for (size_t i = 0; i < eval.active_affordance_ids.size(); ++i) {
    const std::string cat = (i < eval.active_affordance_categories.size())
      ? eval.active_affordance_categories[i]
      : "unknown";
    aff_pairs.push_back(eval.active_affordance_ids[i] + ":" + cat);
  }
  std::sort(aff_pairs.begin(), aff_pairs.end());
  std::string aff_key;
  for (size_t i = 0; i < aff_pairs.size(); ++i) {
    if (i > 0) {
      aff_key += ",";
    }
    aff_key += aff_pairs[i];
  }

  std::vector<std::string> trans_entries;
  trans_entries.reserve(eval.zone_transitions.size());
  for (const auto & ev : eval.zone_transitions) {
    trans_entries.push_back(
      ev.pedestrian_id + ":" + ev.from_zone_id + "->" + ev.to_zone_id +
      "[" + ev.reason + "]");
  }
  std::sort(trans_entries.begin(), trans_entries.end());
  std::string trans_key;
  for (size_t i = 0; i < trans_entries.size(); ++i) {
    if (i > 0) {
      trans_key += ",";
    }
    trans_key += trans_entries[i];
  }

  if (!has_prev_) {
    has_prev_ = true;
    diff.changed = true;
    diff.triggers.push_back("initial_state");
  } else {
    if (eval.robot_zone_id != prev_robot_zone_id_ || eval.local_predicate != prev_local_) {
      diff.triggers.push_back("robot_zone_changed");
    }
    if (eval.blind_corner_approaching && !prev_bc_active_) {
      diff.triggers.push_back("blind_corner_entered");
    } else if (!eval.blind_corner_approaching && prev_bc_active_) {
      diff.triggers.push_back("blind_corner_cleared");
    } else if (eval.blind_corner_approaching && eval.active_blind_corner_id != prev_bc_id_) {
      diff.triggers.push_back("blind_corner_entered");
    }

    if (eval.portal_approaching && !prev_portal_active_) {
      diff.triggers.push_back("portal_entered");
    } else if (!eval.portal_approaching && prev_portal_active_) {
      diff.triggers.push_back("portal_cleared");
    } else if (eval.portal_approaching &&
      (eval.active_portal_id != prev_portal_id_ ||
      eval.portal_restricted != prev_portal_restricted_))
    {
      diff.triggers.push_back("portal_entered");
    }

    if (!aff_key.empty() && prev_aff_key_.empty()) {
      diff.triggers.push_back("affordance_activated");
    } else if (aff_key.empty() && !prev_aff_key_.empty()) {
      diff.triggers.push_back("affordance_deactivated");
    } else if (aff_key != prev_aff_key_) {
      diff.triggers.push_back("affordance_activated");
    }

    if (eval.critical_interaction_active && !prev_critical_) {
      diff.triggers.push_back("critical_interaction_started");
    } else if (!eval.critical_interaction_active && prev_critical_) {
      diff.triggers.push_back("critical_interaction_ended");
    }

    if (!trans_key.empty() && prev_trans_key_.empty()) {
      diff.triggers.push_back("pedestrian_zone_changed");
    } else if (trans_key.empty() && !prev_trans_key_.empty()) {
      diff.triggers.push_back("pedestrian_zone_change_cleared");
    } else if (trans_key != prev_trans_key_) {
      diff.triggers.push_back("pedestrian_zone_changed");
    }

    diff.changed = !diff.triggers.empty();
  }

  prev_robot_zone_id_ = eval.robot_zone_id;
  prev_local_ = eval.local_predicate;
  prev_bc_active_ = eval.blind_corner_approaching;
  prev_bc_id_ = eval.active_blind_corner_id;
  prev_portal_active_ = eval.portal_approaching;
  prev_portal_restricted_ = eval.portal_restricted;
  prev_portal_id_ = eval.active_portal_id;
  prev_aff_key_ = aff_key;
  prev_critical_ = eval.critical_interaction_active;
  prev_trans_key_ = trans_key;

  diff.has_alert = eval.blind_corner_approaching ||
    (eval.portal_approaching && eval.portal_restricted) ||
    eval.critical_interaction_active;

  std::vector<std::string> parts;
  if (eval.blind_corner_approaching) {
    parts.push_back(
      "BLIND_CORNER(" + eval.active_blind_corner_id + "@" +
      fmtDist(eval.blind_corner_distance_m) + "m)");
  }
  if (eval.portal_approaching) {
    parts.push_back(
      std::string("PORTAL(") + eval.active_portal_id + ":" +
      (eval.portal_restricted ? "restricted" : "free") + "@" +
      fmtDist(eval.portal_distance_m) + "m)");
  }
  if (eval.critical_interaction_active) {
    parts.push_back("CRITICAL_INTERACTION");
  }
  if (!aff_key.empty()) {
    parts.push_back("AFFORDANCE(" + aff_key + ")");
  }
  if (!trans_key.empty()) {
    parts.push_back("ZONE_CHANGE(" + trans_key + ")");
  }

  if (parts.empty()) {
    diff.summary_message = "NOMINAL (zone=" +
      (eval.robot_zone_id.empty() ? "none" : eval.robot_zone_id) +
      ", local=" + eval.local_predicate + ")";
  } else {
    for (size_t i = 0; i < parts.size(); ++i) {
      if (i > 0) {
        diff.summary_message += " | ";
      }
      diff.summary_message += parts[i];
    }
  }

  return diff;
}

}  // namespace social_perception

