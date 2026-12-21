#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "ament_index_cpp/get_package_share_directory.hpp"
#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "diagnostic_msgs/msg/key_value.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "people_msgs/msg/people.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "social_perception/param_utils.hpp"
#include "social_perception/semantic_map.hpp"
#include "social_signs_msgs/msg/semantic_context.hpp"
#include "social_signs_msgs/msg/social_predicate.hpp"
#include "social_signs_msgs/msg/social_predicate_array.hpp"
#include "std_msgs/msg/color_rgba.hpp"
#include "tf2/utils.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

namespace social_perception
{
namespace
{

std_msgs::msg::ColorRGBA makeColor(float r, float g, float b, float a)
{
  std_msgs::msg::ColorRGBA c;
  c.r = r;
  c.g = g;
  c.b = b;
  c.a = a;
  return c;
}

std_msgs::msg::ColorRGBA zoneColor(const std::string & zone_type, float alpha)
{
  if (zone_type == "corridor_wide") {
    return makeColor(0.58f, 0.20f, 0.92f, alpha);
  }
  if (zone_type == "corridor_narrow") {
    return makeColor(0.86f, 0.15f, 0.15f, alpha);
  }
  if (zone_type == "elevator_hall") {
    return makeColor(0.01f, 0.52f, 0.78f, alpha);
  }
  if (zone_type == "hall") {
    return makeColor(0.15f, 0.39f, 0.92f, alpha);
  }
  if (zone_type == "room") {
    return makeColor(0.09f, 0.64f, 0.29f, alpha);
  }
  return makeColor(0.39f, 0.45f, 0.55f, alpha);
}

std_msgs::msg::ColorRGBA affordanceColor(const std::string & cat, float alpha)
{
  if (cat == "chairs") {
    return makeColor(0.08f, 0.72f, 0.65f, alpha);
  }
  if (cat == "tables") {
    return makeColor(0.85f, 0.53f, 0.27f, alpha);
  }
  if (cat == "vending_machine") {
    return makeColor(0.96f, 0.62f, 0.04f, alpha);
  }
  if (cat == "elevator") {
    return makeColor(0.22f, 0.74f, 0.97f, alpha);
  }
  if (cat == "reception") {
    return makeColor(0.96f, 0.45f, 0.71f, alpha);
  }
  if (cat == "coffee") {
    return makeColor(0.63f, 0.38f, 0.03f, alpha);
  }
  return makeColor(0.51f, 0.55f, 0.97f, alpha);
}

geometry_msgs::msg::Point makePoint(double x, double y, double z)
{
  geometry_msgs::msg::Point p;
  p.x = x;
  p.y = y;
  p.z = z;
  return p;
}

std::string formatDouble(double val, int prec = 3)
{
  std::ostringstream oss;
  oss.precision(prec);
  oss << std::fixed << val;
  return oss.str();
}

std::string findTag(const people_msgs::msg::Person & p, const std::string & key)
{
  const size_t n = std::min(p.tagnames.size(), p.tags.size());
  for (size_t i = 0; i < n; ++i) {
    if (p.tagnames[i] == key) {
      return p.tags[i];
    }
  }
  return "";
}

void appendDashedSegment(
  std::vector<geometry_msgs::msg::Point> & pts,
  const Eigen::Vector2d & a,
  const Eigen::Vector2d & b,
  double z,
  double dash_len = 0.14,
  double gap_len = 0.09)
{
  const Eigen::Vector2d d = b - a;
  const double len = d.norm();
  if (len < 1e-4) {
    return;
  }
  const Eigen::Vector2d dir = d / len;
  double s = 0.0;
  while (s < len) {
    const double e = std::min(len, s + dash_len);
    const Eigen::Vector2d p0 = a + dir * s;
    const Eigen::Vector2d p1 = a + dir * e;
    pts.push_back(makePoint(p0.x(), p0.y(), z));
    pts.push_back(makePoint(p1.x(), p1.y(), z));
    s += dash_len + gap_len;
  }
}

std::string sanitizeForFilename(const std::string & s)
{
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out;
}

}  // namespace

class SemanticMapNode : public rclcpp::Node
{
public:
  SemanticMapNode()
  : Node("semantic_map_node")
  {
    map_frame_ = declareStringParam(
      this, "map_frame", "map",
      "Frame global de referencia do mapa semantico e das anotacoes YAML.");
    base_frame_ = declareStringParam(
      this, "base_frame", "base_footprint",
      "Frame base do robo utilizado para consultar sua pose em map_frame.");
    people_topic_ = declareStringParam(
      this, "people_topic", "/people",
      "Topico people_msgs/People publicado pelo pedestrian_tracker_node.");
    odom_topic_ = declareStringParam(
      this, "odom_topic", "/odometry/filtered",
      "Topico de odometria utilizado para estimar a direcao de movimento do robo.");
    predicates_topic_ = declareStringParam(
      this, "predicates_topic", "/social_interfaces/sim/predicates",
      "Topico SocialPredicateArray consumido pela Behavior Tree em social_interfaces.");
    semantic_context_topic_ = declareStringParam(
      this, "semantic_context_topic", "/social_perception/semantic_context",
      "Topico estruturado SemanticContext com o resumo semantico instantaneo.");
    publish_rate_hz_ = declareDoubleParam(
      this, "publish_rate_hz", 10.0,
      "Frequencia de avaliacao e publicacao de predicados semanticos (Hz).", 1.0, 30.0);
    map_name_ = declareStringParam(
      this, "map_name", "",
      "Nome do mapa ativo para resolucao automatica de config/semantics/<map_name>/semantics.yaml.");
    semantics_file_ = declareStringParam(
      this, "semantics_file", "",
      "Caminho explicito para semantics.yaml (sobrepoe resolucao automatica por map_name).");
    publish_debug_markers_ = declareBoolParam(
      this, "publish_debug_markers", true,
      "Publica marcadores estaticos e dinamicos no RViz para debug do mapa semantico.");
    render_icons_ = declareBoolParam(
      this, "render_icons", false,
      "Quando true, gera wrappers COLLADA (.dae) e renderiza icones .png no RViz. "
      "Quando false, desenha apenas retangulo orientado + label para economia de CPU.");
    dae_cache_dir_ = declareStringParam(
      this, "dae_cache_dir", "",
      "Diretorio de cache para arquivos .dae gerados (vazio = ~/.cache/social_perception/dae_icons).");
    publish_diagnostics_ = declareBoolParam(
      this, "publish_diagnostics", true,
      "Publica decisoes e transicoes semanticas em /diagnostics (OK/WARN, nunca ERROR/STALE).");
    diagnostics_topic_ = declareStringParam(
      this, "diagnostics_topic", "/diagnostics",
      "Topico diagnostic_msgs/DiagnosticArray para registro das decisoes do parser.");
    diagnostics_heartbeat_hz_ = declareDoubleParam(
      this, "diagnostics_heartbeat_hz", 1.0,
      "Frequencia maxima (Hz) de heartbeat periodico em /diagnostics quando nao ha mudanca de decisao.",
      0.1, 10.0);

    SemanticAnalyzerConfig cfg;
    cfg.blind_corner_approach_half_angle_rad = declareDoubleParam(
      this, "blind_corner_approach_half_angle_rad", 1.2217,
      "Meio-angulo maximo (rad) entre direcao do robo e vetor ate o blind corner.", 0.2, 1.57);
    cfg.blind_corner_min_speed_for_vel_heading_mps = declareDoubleParam(
      this, "blind_corner_min_speed_for_vel_heading_mps", 0.05,
      "Velocidade linear minima (m/s) para usar vetor velocidade em vez do heading.", 0.0, 0.5);
    cfg.blind_corner_hysteresis_scale = declareDoubleParam(
      this, "blind_corner_hysteresis_scale", 1.15,
      "Fator de histerese no raio de alerta do blind corner ja ativo.", 1.0, 1.8);
    cfg.blind_corner_wall_clearance_m = declareDoubleParam(
      this, "blind_corner_wall_clearance_m", 0.15,
      "Folga normal (m) para considerar os dois bracos do canto cego visiveis/desobstruidos.",
      0.0, 1.5);
    cfg.portal_approach_half_angle_rad = declareDoubleParam(
      this, "portal_approach_half_angle_rad", 1.309,
      "Meio-angulo maximo (rad) para detectar aproximacao de portal.", 0.2, 1.57);
    cfg.affordance_require_dwell_or_low_speed = declareBoolParam(
      this, "affordance_require_dwell_or_low_speed", true,
      "Se true, activity space exige baixa velocidade ou dwell_time minimo. "
      "Se false, ativa imediatamente ao entrar no poligono (puramente espacial).");
    cfg.affordance_max_active_speed_mps = declareDoubleParam(
      this, "affordance_max_active_speed_mps", 0.35,
      "Velocidade maxima (m/s) para considerar pedestre utilizando area de affordance.", 0.0, 2.0);
    cfg.affordance_min_dwell_sec = declareDoubleParam(
      this, "affordance_min_dwell_sec", 0.50,
      "Tempo minimo de permanencia (s) na area de affordance para ativa-la.", 0.0, 10.0);
    cfg.affordance_polygon_margin_m = declareDoubleParam(
      this, "affordance_polygon_margin_m", 0.10,
      "Margem externa (m) aplicada aos poligonos de affordance.", 0.0, 1.0);
    cfg.zone_transition_boundary_gate_m = declareDoubleParam(
      this, "zone_transition_boundary_gate_m", 2.00,
      "Distancia maxima (m) ate fronteira/portal/blind corner para inferir mudanca de corredor.",
      0.2, 6.0);
    cfg.zone_transition_min_speed_mps = declareDoubleParam(
      this, "zone_transition_min_speed_mps", 0.15,
      "Velocidade minima (m/s) antes da perda/oclusao para inferir mudanca de zona.", 0.0, 1.5);
    cfg.zone_transition_hold_sec = declareDoubleParam(
      this, "zone_transition_hold_sec", 3.00,
      "Tempo (s) que o evento pedestrian_changed_zone permanece publicado apos deteccao.",
      0.5, 15.0);
    analyzer_.setConfig(cfg);

    if (dae_cache_dir_.empty()) {
      const char * home = std::getenv("HOME");
      if (home && home[0] != '\0') {
        dae_cache_dir_ = (std::filesystem::path(home) / ".cache" / "social_perception" /
          "dae_icons").string();
      } else {
        dae_cache_dir_ = (std::filesystem::temp_directory_path() /
          "social_perception_dae_icons").string();
      }
    }

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    auto reliable_qos = rclcpp::QoS(10).reliable();
    auto static_marker_qos = rclcpp::QoS(1).transient_local().reliable();
    auto sensor_qos = rclcpp::SensorDataQoS();

    predicates_pub_ = this->create_publisher<social_signs_msgs::msg::SocialPredicateArray>(
      predicates_topic_, reliable_qos);
    context_pub_ = this->create_publisher<social_signs_msgs::msg::SemanticContext>(
      semantic_context_topic_, reliable_qos);
    static_markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
      "/social_perception/semantic_markers_static", static_marker_qos);
    dynamic_markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
      "/social_perception/semantic_markers", rclcpp::QoS(5));
    diagnostics_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
      diagnostics_topic_, rclcpp::QoS(10));

    people_sub_ = this->create_subscription<people_msgs::msg::People>(
      people_topic_, sensor_qos,
      std::bind(&SemanticMapNode::onPeople, this, std::placeholders::_1));
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, sensor_qos,
      std::bind(&SemanticMapNode::onOdom, this, std::placeholders::_1));

    param_cb_handle_ = this->add_on_set_parameters_callback(
      std::bind(&SemanticMapNode::onParamsSet, this, std::placeholders::_1));

    resolveAndLoadSemantics(true);

    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, publish_rate_hz_));
    timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&SemanticMapNode::onTick, this));
  }

private:
  std::string resolveSemanticsFilePath() const
  {
    std::string share_dir;
    try {
      share_dir = ament_index_cpp::get_package_share_directory("social_perception");
    } catch (const std::exception &) {
      share_dir.clear();
    }

    const char * ws_env = std::getenv("WORKSPACE_ROOT");
    const std::string ws_root = (ws_env && ws_env[0] != '\0') ? std::string(ws_env) : "";

    auto tryExists = [](const std::filesystem::path & p) -> std::string {
        std::error_code ec;
        if (!p.empty() && std::filesystem::is_regular_file(p, ec)) {
          return p.string();
        }
        return "";
      };

    if (!semantics_file_.empty()) {
      const std::filesystem::path given(semantics_file_);
      if (given.is_absolute()) {
        return tryExists(given);
      }
      if (!ws_root.empty()) {
        auto found = tryExists(
          std::filesystem::path(ws_root) / "src/phd/social_perception/config/semantics" / given);
        if (!found.empty()) {
          return found;
        }
      }
      if (!share_dir.empty()) {
        auto found = tryExists(std::filesystem::path(share_dir) / "config/semantics" / given);
        if (!found.empty()) {
          return found;
        }
      }
      return tryExists(given);
    }

    if (!map_name_.empty()) {
      if (!ws_root.empty()) {
        auto found = tryExists(
          std::filesystem::path(ws_root) / "src/phd/social_perception/config/semantics" /
          map_name_ / "semantics.yaml");
        if (!found.empty()) {
          return found;
        }
      }
      if (!share_dir.empty()) {
        auto found = tryExists(
          std::filesystem::path(share_dir) / "config/semantics" /
          map_name_ / "semantics.yaml");
        if (!found.empty()) {
          return found;
        }
      }
    }
    return "";
  }

  std::string resolveIconPngPath(const std::string & rel_icon_file) const
  {
    const char * ws_env = std::getenv("WORKSPACE_ROOT");
    if (ws_env && ws_env[0] != '\0') {
      const auto src_cand = std::filesystem::path(ws_env) /
        "src/phd/social_perception/assets/icons" / rel_icon_file;
      std::error_code ec;
      if (std::filesystem::is_regular_file(src_cand, ec)) {
        return src_cand.string();
      }
    }
    try {
      const auto share_dir = ament_index_cpp::get_package_share_directory("social_perception");
      const auto share_cand = std::filesystem::path(share_dir) / "assets/icons" / rel_icon_file;
      std::error_code ec;
      if (std::filesystem::is_regular_file(share_cand, ec)) {
        return share_cand.string();
      }
    } catch (const std::exception &) {
    }
    return "";
  }

  void resolveAndLoadSemantics(bool force_reload)
  {
    const std::string path = resolveSemanticsFilePath();
    if (path.empty()) {
      if (!warned_missing_file_) {
        RCLCPP_INFO(
          this->get_logger(),
          "SemanticMapNode running in pass-through mode (no semantics.yaml found for map_name='%s', semantics_file='%s').",
          map_name_.c_str(), semantics_file_.c_str());
        warned_missing_file_ = true;
      }
      if (force_reload && has_map_) {
        has_map_ = false;
        map_data_.clear();
        publishStaticMarkers();
      }
      return;
    }

    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(path, ec);
    if (!force_reload && has_map_ && path == resolved_file_path_ && !ec && mtime == last_mtime_) {
      return;
    }

    SemanticMapData loaded;
    std::string err;
    if (!loaded.loadFromYamlFile(path, &err)) {
      RCLCPP_ERROR(this->get_logger(), "Failed to parse '%s': %s", path.c_str(), err.c_str());
      return;
    }

    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      map_data_ = std::move(loaded);
      resolved_file_path_ = path;
      last_mtime_ = mtime;
      has_map_ = true;
      warned_missing_file_ = false;
      analyzer_.reset();
      decision_tracker_.reset();
      last_diag_pub_sec_ = -1.0;
    }

    RCLCPP_INFO(
      this->get_logger(),
      "Loaded semantic map '%s' (%zu zones, %zu portals, %zu blind_corners, %zu interactive, %zu affordances, %zu icons) from %s [render_icons=%s]",
      map_data_.map_reference.map_name.c_str(),
      map_data_.zones.size(),
      map_data_.portals.size(),
      map_data_.blind_corners.size(),
      map_data_.interactive_elements.size(),
      map_data_.affordances.size(),
      map_data_.icons.size(),
      path.c_str(),
      render_icons_ ? "true" : "false");

    publishStaticMarkers();
  }

  rcl_interfaces::msg::SetParametersResult onParamsSet(
    const std::vector<rclcpp::Parameter> & params)
  {
    bool reload_map = false;
    bool refresh_static = false;
    SemanticAnalyzerConfig cfg = analyzer_.getConfig();

    for (const auto & p : params) {
      const auto & n = p.get_name();
      if (n == "map_name") {
        map_name_ = p.as_string();
        reload_map = true;
      } else if (n == "semantics_file") {
        semantics_file_ = p.as_string();
        reload_map = true;
      } else if (n == "publish_debug_markers") {
        publish_debug_markers_ = p.as_bool();
        refresh_static = true;
      } else if (n == "render_icons") {
        render_icons_ = p.as_bool();
        refresh_static = true;
      } else if (n == "publish_diagnostics") {
        publish_diagnostics_ = p.as_bool();
      } else if (n == "diagnostics_heartbeat_hz") {
        diagnostics_heartbeat_hz_ = std::clamp(p.as_double(), 0.1, 10.0);
      } else if (n == "affordance_require_dwell_or_low_speed") {
        cfg.affordance_require_dwell_or_low_speed = p.as_bool();
      } else if (n == "affordance_max_active_speed_mps") {
        cfg.affordance_max_active_speed_mps = p.as_double();
      } else if (n == "affordance_min_dwell_sec") {
        cfg.affordance_min_dwell_sec = p.as_double();
      } else if (n == "affordance_polygon_margin_m") {
        cfg.affordance_polygon_margin_m = p.as_double();
      } else if (n == "blind_corner_approach_half_angle_rad") {
        cfg.blind_corner_approach_half_angle_rad = p.as_double();
      } else if (n == "blind_corner_min_speed_for_vel_heading_mps") {
        cfg.blind_corner_min_speed_for_vel_heading_mps = p.as_double();
      } else if (n == "blind_corner_hysteresis_scale") {
        cfg.blind_corner_hysteresis_scale = p.as_double();
      } else if (n == "blind_corner_wall_clearance_m") {
        cfg.blind_corner_wall_clearance_m = p.as_double();
      } else if (n == "portal_approach_half_angle_rad") {
        cfg.portal_approach_half_angle_rad = p.as_double();
      } else if (n == "zone_transition_boundary_gate_m") {
        cfg.zone_transition_boundary_gate_m = p.as_double();
      } else if (n == "zone_transition_min_speed_mps") {
        cfg.zone_transition_min_speed_mps = p.as_double();
      } else if (n == "zone_transition_hold_sec") {
        cfg.zone_transition_hold_sec = p.as_double();
      }
    }

    analyzer_.setConfig(cfg);
    if (reload_map) {
      warned_missing_file_ = false;
      resolveAndLoadSemantics(true);
    } else if (refresh_static) {
      publishStaticMarkers();
    }

    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;
    return res;
  }

  void onOdom(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    latest_odom_vel_body_ = Eigen::Vector2d(
      msg->twist.twist.linear.x, msg->twist.twist.linear.y);
    has_odom_ = true;
  }

  void onPeople(const people_msgs::msg::People::SharedPtr msg)
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    latest_people_msg_ = msg;
  }

  void publishStaticMarkers()
  {
    visualization_msgs::msg::MarkerArray arr;
    visualization_msgs::msg::Marker del;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    del.header.frame_id = map_frame_;
    del.header.stamp = this->now();
    arr.markers.push_back(del);

    if (!publish_debug_markers_ || !has_map_) {
      static_markers_pub_->publish(arr);
      return;
    }

    std_msgs::msg::Header header;
    header.frame_id = map_data_.frame_id.empty() ? map_frame_ : map_data_.frame_id;
    header.stamp = this->now();
    int id_counter = 0;

    // 1. Zones
    for (const auto & z : map_data_.zones) {
      const auto fill_col = zoneColor(z.zone_type, 0.16f);
      const auto line_col = zoneColor(z.zone_type, 0.85f);

      const auto tris = triangulatePolygonEarClipping(z.polygon);
      if (tris.size() >= 3) {
        visualization_msgs::msg::Marker m;
        m.header = header;
        m.ns = "semantic_zones_fill";
        m.id = id_counter++;
        m.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.scale.x = m.scale.y = m.scale.z = 1.0;
        m.color = fill_col;
        m.pose.orientation.w = 1.0;
        m.points.reserve(tris.size());
        for (const auto & v : tris) {
          m.points.push_back(makePoint(v.x(), v.y(), 0.005));
        }
        arr.markers.push_back(std::move(m));
      }

      visualization_msgs::msg::Marker outline;
      outline.header = header;
      outline.ns = "semantic_zones_outline";
      outline.id = id_counter++;
      outline.type = visualization_msgs::msg::Marker::LINE_STRIP;
      outline.action = visualization_msgs::msg::Marker::ADD;
      outline.scale.x = 0.04;
      outline.color = line_col;
      outline.pose.orientation.w = 1.0;
      for (const auto & v : z.polygon) {
        outline.points.push_back(makePoint(v.x(), v.y(), 0.02));
      }
      outline.points.push_back(makePoint(z.polygon.front().x(), z.polygon.front().y(), 0.02));
      arr.markers.push_back(std::move(outline));

      if (z.has_flow_arrow) {
        const Eigen::Vector2d mid = 0.5 * (z.flow_start + z.flow_end);
        auto makeHalfArrow = [&](const Eigen::Vector2d & to) {
            visualization_msgs::msg::Marker arrow;
            arrow.header = header;
            arrow.ns = "semantic_zones_flow";
            arrow.id = id_counter++;
            arrow.type = visualization_msgs::msg::Marker::ARROW;
            arrow.action = visualization_msgs::msg::Marker::ADD;
            arrow.scale.x = 0.06;
            arrow.scale.y = 0.14;
            arrow.scale.z = 0.18;
            arrow.color = line_col;
            arrow.points.push_back(makePoint(mid.x(), mid.y(), 0.05));
            arrow.points.push_back(makePoint(to.x(), to.y(), 0.05));
            return arrow;
          };
        arr.markers.push_back(makeHalfArrow(z.flow_end));
        arr.markers.push_back(makeHalfArrow(z.flow_start));
      }

      visualization_msgs::msg::Marker lbl;
      lbl.header = header;
      lbl.ns = "semantic_zones_labels";
      lbl.id = id_counter++;
      lbl.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      lbl.action = visualization_msgs::msg::Marker::ADD;
      lbl.pose.position = makePoint(z.centroid.x(), z.centroid.y(), 0.25);
      lbl.pose.orientation.w = 1.0;
      lbl.scale.z = 0.26;
      lbl.color = makeColor(1.0f, 1.0f, 1.0f, 0.92f);
      lbl.text = z.label + " [" + z.zone_type + "]";
      arr.markers.push_back(std::move(lbl));
    }

    // 2. Portals
    for (const auto & p : map_data_.portals) {
      const bool restricted = (p.portal_type == "restricted");
      const auto col = restricted ? makeColor(0.94f, 0.24f, 0.24f, 0.95f)
                                  : makeColor(0.13f, 0.77f, 0.37f, 0.95f);

      visualization_msgs::msg::Marker line;
      line.header = header;
      line.ns = "semantic_portals_line";
      line.id = id_counter++;
      line.type = visualization_msgs::msg::Marker::LINE_LIST;
      line.action = visualization_msgs::msg::Marker::ADD;
      line.scale.x = 0.07;
      line.color = col;
      line.pose.orientation.w = 1.0;
      line.points.push_back(makePoint(p.p1.x(), p.p1.y(), 0.04));
      line.points.push_back(makePoint(p.p2.x(), p.p2.y(), 0.04));
      arr.markers.push_back(std::move(line));

      visualization_msgs::msg::Marker caps;
      caps.header = header;
      caps.ns = "semantic_portals_caps";
      caps.id = id_counter++;
      caps.type = visualization_msgs::msg::Marker::CUBE_LIST;
      caps.action = visualization_msgs::msg::Marker::ADD;
      caps.scale.x = caps.scale.y = 0.12;
      caps.scale.z = 0.08;
      caps.color = col;
      caps.pose.orientation.w = 1.0;
      caps.points.push_back(makePoint(p.p1.x(), p.p1.y(), 0.04));
      caps.points.push_back(makePoint(p.p2.x(), p.p2.y(), 0.04));
      arr.markers.push_back(std::move(caps));

      const Eigen::Vector2d mid = 0.5 * (p.p1 + p.p2);
      visualization_msgs::msg::Marker lbl;
      lbl.header = header;
      lbl.ns = "semantic_portals_labels";
      lbl.id = id_counter++;
      lbl.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      lbl.action = visualization_msgs::msg::Marker::ADD;
      lbl.pose.position = makePoint(mid.x(), mid.y(), 0.30);
      lbl.pose.orientation.w = 1.0;
      lbl.scale.z = 0.20;
      lbl.color = col;
      lbl.text = p.label + (restricted ? " [RESTRITO]" : " [LIVRE]");
      arr.markers.push_back(std::move(lbl));
    }

    // 3. Blind Corners (dashed orange "L")
    for (const auto & bc : map_data_.blind_corners) {
      visualization_msgs::msg::Marker lines;
      lines.header = header;
      lines.ns = "semantic_blind_corners";
      lines.id = id_counter++;
      lines.type = visualization_msgs::msg::Marker::LINE_LIST;
      lines.action = visualization_msgs::msg::Marker::ADD;
      lines.scale.x = 0.06;
      lines.color = makeColor(0.98f, 0.45f, 0.09f, 0.95f);
      lines.pose.orientation.w = 1.0;
      appendDashedSegment(lines.points, bc.arm1_end, bc.vertex, 0.06);
      appendDashedSegment(lines.points, bc.vertex, bc.arm2_end, 0.06);
      arr.markers.push_back(std::move(lines));

      visualization_msgs::msg::Marker lbl;
      lbl.header = header;
      lbl.ns = "semantic_blind_corners_labels";
      lbl.id = id_counter++;
      lbl.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      lbl.action = visualization_msgs::msg::Marker::ADD;
      lbl.pose.position = makePoint(bc.vertex.x(), bc.vertex.y(), 0.32);
      lbl.pose.orientation.w = 1.0;
      lbl.scale.z = 0.18;
      lbl.color = makeColor(1.0f, 0.65f, 0.28f, 0.95f);
      lbl.text = bc.label;
      arr.markers.push_back(std::move(lbl));
    }

    // 4. Interactive Elements
    for (const auto & ie : map_data_.interactive_elements) {
      const bool is_ru = (ie.interaction_mode == "R/U");
      const auto col = is_ru ? makeColor(0.13f, 0.77f, 0.37f, 0.95f)
                             : makeColor(0.92f, 0.70f, 0.03f, 0.95f);

      visualization_msgs::msg::Marker cyl;
      cyl.header = header;
      cyl.ns = "semantic_interactive_elements";
      cyl.id = id_counter++;
      cyl.type = visualization_msgs::msg::Marker::CYLINDER;
      cyl.action = visualization_msgs::msg::Marker::ADD;
      cyl.pose.position = makePoint(ie.position.x(), ie.position.y(), 0.08);
      cyl.pose.orientation.w = 1.0;
      cyl.scale.x = cyl.scale.y = 0.24;
      cyl.scale.z = 0.16;
      cyl.color = col;
      arr.markers.push_back(std::move(cyl));

      if (ie.critical) {
        visualization_msgs::msg::Marker star;
        star.header = header;
        star.ns = "semantic_interactive_elements";
        star.id = id_counter++;
        star.type = visualization_msgs::msg::Marker::LINE_LIST;
        star.action = visualization_msgs::msg::Marker::ADD;
        star.scale.x = 0.035;
        star.color = makeColor(0.95f, 0.15f, 0.15f, 1.0f);
        star.pose.orientation.w = 1.0;
        constexpr double r = 0.20;
        for (int k = 0; k < 3; ++k) {
          const double a = static_cast<double>(k) * M_PI / 3.0;
          star.points.push_back(makePoint(
            ie.position.x() - r * std::cos(a), ie.position.y() - r * std::sin(a), 0.19));
          star.points.push_back(makePoint(
            ie.position.x() + r * std::cos(a), ie.position.y() + r * std::sin(a), 0.19));
        }
        arr.markers.push_back(std::move(star));
      }

      visualization_msgs::msg::Marker lbl;
      lbl.header = header;
      lbl.ns = "semantic_interactive_labels";
      lbl.id = id_counter++;
      lbl.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      lbl.action = visualization_msgs::msg::Marker::ADD;
      lbl.pose.position = makePoint(ie.position.x(), ie.position.y(), 0.36);
      lbl.pose.orientation.w = 1.0;
      lbl.scale.z = 0.17;
      lbl.color = col;
      lbl.text = ie.label + " (" + ie.interaction_mode + (ie.critical ? "*" : "") + ")";
      arr.markers.push_back(std::move(lbl));
    }

    // 5. Affordances
    for (const auto & aff : map_data_.affordances) {
      const auto fill_col = affordanceColor(aff.category, 0.26f);
      const auto line_col = affordanceColor(aff.category, 0.90f);

      const auto tris = triangulatePolygonEarClipping(aff.polygon);
      if (tris.size() >= 3) {
        visualization_msgs::msg::Marker m;
        m.header = header;
        m.ns = "semantic_affordances_fill";
        m.id = id_counter++;
        m.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
        m.action = visualization_msgs::msg::Marker::ADD;
        m.scale.x = m.scale.y = m.scale.z = 1.0;
        m.color = fill_col;
        m.pose.orientation.w = 1.0;
        for (const auto & v : tris) {
          m.points.push_back(makePoint(v.x(), v.y(), 0.010));
        }
        arr.markers.push_back(std::move(m));
      }

      visualization_msgs::msg::Marker outline;
      outline.header = header;
      outline.ns = "semantic_affordances_outline";
      outline.id = id_counter++;
      outline.type = visualization_msgs::msg::Marker::LINE_STRIP;
      outline.action = visualization_msgs::msg::Marker::ADD;
      outline.scale.x = 0.035;
      outline.color = line_col;
      outline.pose.orientation.w = 1.0;
      for (const auto & v : aff.polygon) {
        outline.points.push_back(makePoint(v.x(), v.y(), 0.025));
      }
      outline.points.push_back(makePoint(aff.polygon.front().x(), aff.polygon.front().y(), 0.025));
      arr.markers.push_back(std::move(outline));

      visualization_msgs::msg::Marker lbl;
      lbl.header = header;
      lbl.ns = "semantic_affordances_labels";
      lbl.id = id_counter++;
      lbl.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      lbl.action = visualization_msgs::msg::Marker::ADD;
      lbl.pose.position = makePoint(aff.centroid.x(), aff.centroid.y(), 0.22);
      lbl.pose.orientation.w = 1.0;
      lbl.scale.z = 0.16;
      lbl.color = line_col;
      lbl.text = aff.label;
      arr.markers.push_back(std::move(lbl));
    }

    // 6. Icons (textured COLLADA .dae when render_icons=true, lightweight rectangle otherwise)
    for (const auto & ic : map_data_.icons) {
      tf2::Quaternion q;
      q.setRPY(0.0, 0.0, ic.yaw_rad);
      bool emitted_mesh = false;

      if (render_icons_) {
        const std::string png_path = resolveIconPngPath(ic.icon_file);
        if (!png_path.empty()) {
          const std::string dae_path = (std::filesystem::path(dae_cache_dir_) /
            (sanitizeForFilename(ic.icon_file) + ".dae")).string();
          std::string dae_err;
          if (writeTexturedQuadColladaDae(dae_path, png_path, &dae_err)) {
            visualization_msgs::msg::Marker mesh;
            mesh.header = header;
            mesh.ns = "semantic_icons";
            mesh.id = id_counter++;
            mesh.type = visualization_msgs::msg::Marker::MESH_RESOURCE;
            mesh.action = visualization_msgs::msg::Marker::ADD;
            mesh.mesh_resource = "file://" + dae_path;
            mesh.mesh_use_embedded_materials = true;
            mesh.pose.position = makePoint(ic.position.x(), ic.position.y(), 0.015);
            mesh.pose.orientation = tf2::toMsg(q);
            mesh.scale.x = ic.width_m;
            mesh.scale.y = ic.height_m;
            mesh.scale.z = 1.0;
            mesh.color.a = static_cast<float>(ic.opacity);
            arr.markers.push_back(std::move(mesh));
            emitted_mesh = true;
          } else {
            RCLCPP_WARN_THROTTLE(
              this->get_logger(), *this->get_clock(), 5000,
              "Failed to write DAE wrapper for icon '%s': %s",
              ic.icon_file.c_str(), dae_err.c_str());
          }
        }
      }

      if (!emitted_mesh) {
        const double hw = 0.5 * ic.width_m;
        const double hh = 0.5 * ic.height_m;
        const double c = std::cos(ic.yaw_rad);
        const double s = std::sin(ic.yaw_rad);
        auto rot = [&](double lx, double ly) {
            return makePoint(
              ic.position.x() + c * lx - s * ly,
              ic.position.y() + s * lx + c * ly,
              0.018);
          };
        visualization_msgs::msg::Marker box;
        box.header = header;
        box.ns = "semantic_icons";
        box.id = id_counter++;
        box.type = visualization_msgs::msg::Marker::LINE_STRIP;
        box.action = visualization_msgs::msg::Marker::ADD;
        box.scale.x = 0.025;
        box.color = makeColor(0.38f, 0.65f, 0.98f, static_cast<float>(ic.opacity));
        box.pose.orientation.w = 1.0;
        box.points = {rot(-hw, -hh), rot(hw, -hh), rot(hw, hh), rot(-hw, hh), rot(-hw, -hh)};
        arr.markers.push_back(std::move(box));

        visualization_msgs::msg::Marker lbl;
        lbl.header = header;
        lbl.ns = "semantic_icons_labels";
        lbl.id = id_counter++;
        lbl.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        lbl.action = visualization_msgs::msg::Marker::ADD;
        lbl.pose.position = makePoint(ic.position.x(), ic.position.y(), 0.20);
        lbl.pose.orientation.w = 1.0;
        lbl.scale.z = 0.14;
        lbl.color = makeColor(0.75f, 0.88f, 1.0f, 0.90f);
        lbl.text = ic.label;
        arr.markers.push_back(std::move(lbl));
      }
    }

    static_markers_pub_->publish(arr);
  }

  void publishDynamicMarkers(
    const std_msgs::msg::Header & header,
    const SemanticMapData & map,
    const SemanticEvaluationResult & eval)
  {
    visualization_msgs::msg::MarkerArray arr;
    visualization_msgs::msg::Marker del;
    del.header = header;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    arr.markers.push_back(del);

    if (!publish_debug_markers_) {
      dynamic_markers_pub_->publish(arr);
      return;
    }

    int id_counter = 0;

    // Highlight active blind corner
    if (eval.blind_corner_approaching) {
      for (const auto & bc : map.blind_corners) {
        if (bc.id != eval.active_blind_corner_id) {
          continue;
        }
        visualization_msgs::msg::Marker ring;
        ring.header = header;
        ring.ns = "semantic_active_blind_corner";
        ring.id = id_counter++;
        ring.type = visualization_msgs::msg::Marker::LINE_STRIP;
        ring.action = visualization_msgs::msg::Marker::ADD;
        ring.scale.x = 0.08;
        ring.color = makeColor(1.0f, 0.35f, 0.05f, 0.95f);
        ring.pose.orientation.w = 1.0;
        constexpr int kSegs = 28;
        for (int i = 0; i <= kSegs; ++i) {
          const double a = (2.0 * M_PI * i) / kSegs;
          ring.points.push_back(makePoint(
            bc.vertex.x() + bc.alert_radius_m * std::cos(a),
            bc.vertex.y() + bc.alert_radius_m * std::sin(a),
            0.08));
        }
        arr.markers.push_back(std::move(ring));

        visualization_msgs::msg::Marker txt;
        txt.header = header;
        txt.ns = "semantic_active_blind_corner";
        txt.id = id_counter++;
        txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        txt.action = visualization_msgs::msg::Marker::ADD;
        txt.pose.position = makePoint(bc.vertex.x(), bc.vertex.y(), 0.70);
        txt.pose.orientation.w = 1.0;
        txt.scale.z = 0.28;
        txt.color = makeColor(1.0f, 0.45f, 0.1f, 1.0f);
        txt.text = "[BLIND CORNER " + formatDouble(eval.blind_corner_distance_m, 1) + "m]";
        arr.markers.push_back(std::move(txt));
        break;
      }
    }

    // Highlight active affordance spaces
    for (const auto & aid : eval.active_affordance_ids) {
      for (const auto & aff : map.affordances) {
        if (aff.id != aid) {
          continue;
        }
        visualization_msgs::msg::Marker glow;
        glow.header = header;
        glow.ns = "semantic_active_affordances";
        glow.id = id_counter++;
        glow.type = visualization_msgs::msg::Marker::LINE_STRIP;
        glow.action = visualization_msgs::msg::Marker::ADD;
        glow.scale.x = 0.08;
        glow.color = makeColor(0.0f, 1.0f, 0.85f, 1.0f);
        glow.pose.orientation.w = 1.0;
        for (const auto & v : aff.polygon) {
          glow.points.push_back(makePoint(v.x(), v.y(), 0.09));
        }
        glow.points.push_back(makePoint(aff.polygon.front().x(), aff.polygon.front().y(), 0.09));
        arr.markers.push_back(std::move(glow));

        visualization_msgs::msg::Marker txt;
        txt.header = header;
        txt.ns = "semantic_active_affordances";
        txt.id = id_counter++;
        txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
        txt.action = visualization_msgs::msg::Marker::ADD;
        txt.pose.position = makePoint(aff.centroid.x(), aff.centroid.y(), 0.60);
        txt.pose.orientation.w = 1.0;
        txt.scale.z = 0.24;
        txt.color = makeColor(0.2f, 1.0f, 0.85f, 1.0f);
        txt.text = "[ACTIVE SPACE: " + aff.category + "]";
        arr.markers.push_back(std::move(txt));
        break;
      }
    }

    // Highlight zone transitions
    for (const auto & ev : eval.zone_transitions) {
      visualization_msgs::msg::Marker arrow;
      arrow.header = header;
      arrow.ns = "semantic_zone_transitions";
      arrow.id = id_counter++;
      arrow.type = visualization_msgs::msg::Marker::ARROW;
      arrow.action = visualization_msgs::msg::Marker::ADD;
      arrow.scale.x = 0.07;
      arrow.scale.y = 0.16;
      arrow.scale.z = 0.20;
      arrow.color = makeColor(1.0f, 0.25f, 0.85f, 0.95f);
      arrow.points.push_back(makePoint(ev.from_pos.x(), ev.from_pos.y(), 0.20));
      arrow.points.push_back(makePoint(ev.to_pos.x(), ev.to_pos.y(), 0.20));
      arr.markers.push_back(std::move(arrow));

      const Eigen::Vector2d mid = 0.5 * (ev.from_pos + ev.to_pos);
      visualization_msgs::msg::Marker txt;
      txt.header = header;
      txt.ns = "semantic_zone_transitions";
      txt.id = id_counter++;
      txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      txt.action = visualization_msgs::msg::Marker::ADD;
      txt.pose.position = makePoint(mid.x(), mid.y(), 0.75);
      txt.pose.orientation.w = 1.0;
      txt.scale.z = 0.22;
      txt.color = makeColor(1.0f, 0.5f, 0.9f, 1.0f);
      txt.text = "[" + ev.pedestrian_id + ": " + ev.from_zone_id + " -> " + ev.to_zone_id + "]";
      arr.markers.push_back(std::move(txt));
    }

    dynamic_markers_pub_->publish(arr);
  }

  static std::string joinStrings(const std::vector<std::string> & items, const std::string & sep)
  {
    if (items.empty()) {
      return "none";
    }
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
      if (i > 0) {
        out += sep;
      }
      out += items[i];
    }
    return out;
  }

  static void addDiagKv(
    diagnostic_msgs::msg::DiagnosticStatus & st,
    const std::string & key,
    const std::string & value)
  {
    diagnostic_msgs::msg::KeyValue kv;
    kv.key = key;
    kv.value = value;
    st.values.push_back(std::move(kv));
  }

  void publishPassThroughDiagnostics(double now_sec)
  {
    if (!publish_diagnostics_) {
      return;
    }
    const double hb_period = 1.0 / std::max(0.1, diagnostics_heartbeat_hz_);
    if (last_diag_pub_sec_ >= 0.0 && (now_sec - last_diag_pub_sec_) < hb_period) {
      return;
    }
    last_diag_pub_sec_ = now_sec;

    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = this->now();
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = "social_perception: semantic_map";
    st.hardware_id = map_name_;
    // Never emit ERROR/STALE here: WorldStateBridge treats those as P1 sensor rupture.
    st.level = diagnostic_msgs::msg::DiagnosticStatus::OK;
    st.message = "PASS_THROUGH (no semantics.yaml loaded)";
    addDiagKv(st, "trigger", "heartbeat");
    addDiagKv(st, "map_name", map_name_.empty() ? "none" : map_name_);
    arr.status.push_back(std::move(st));
    diagnostics_pub_->publish(arr);
  }

  void publishDecisionDiagnostics(
    double now_sec,
    double cycle_ms,
    const std::string & map_name,
    bool robot_valid,
    const SemanticEvaluationResult & eval,
    const SemanticDecisionDiff & diff)
  {
    if (!publish_diagnostics_) {
      return;
    }
    const double hb_period = 1.0 / std::max(0.1, diagnostics_heartbeat_hz_);
    const bool heartbeat_due = (last_diag_pub_sec_ < 0.0) ||
      ((now_sec - last_diag_pub_sec_) >= hb_period);
    if (!diff.changed && !heartbeat_due) {
      return;
    }
    last_diag_pub_sec_ = now_sec;

    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = this->now();
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = "social_perception: semantic_map";
    st.hardware_id = map_name;
    // IMPORTANT: only OK or WARN (never ERROR/STALE) to avoid triggering P1 sensor rupture.
    st.level = (diff.has_alert || cycle_ms > 25.0)
      ? diagnostic_msgs::msg::DiagnosticStatus::WARN
      : diagnostic_msgs::msg::DiagnosticStatus::OK;
    st.message = diff.summary_message;

    addDiagKv(st, "trigger", diff.changed ? "decision_change" : "heartbeat");
    addDiagKv(st, "event_triggers", joinStrings(diff.triggers, ","));
    addDiagKv(st, "map_name", map_name.empty() ? "none" : map_name);
    addDiagKv(st, "robot_valid", robot_valid ? "true" : "false");
    addDiagKv(st, "robot_zone_id", eval.robot_zone_id.empty() ? "none" : eval.robot_zone_id);
    addDiagKv(st, "robot_zone_type", eval.robot_zone_type);
    addDiagKv(st, "local", eval.local_predicate);
    addDiagKv(st, "corridor_width_m", formatDouble(eval.corridor_width_m, 2));
    addDiagKv(st, "blind_corner_approaching", eval.blind_corner_approaching ? "true" : "false");
    addDiagKv(
      st, "blind_corner_id",
      eval.active_blind_corner_id.empty() ? "none" : eval.active_blind_corner_id);
    addDiagKv(st, "blind_corner_dist_m", formatDouble(eval.blind_corner_distance_m, 2));
    addDiagKv(st, "portal_approaching", eval.portal_approaching ? "true" : "false");
    addDiagKv(st, "portal_restricted", eval.portal_restricted ? "true" : "false");
    addDiagKv(st, "portal_id", eval.active_portal_id.empty() ? "none" : eval.active_portal_id);
    addDiagKv(st, "portal_dist_m", formatDouble(eval.portal_distance_m, 2));
    addDiagKv(st, "affordance_active", eval.affordance_active ? "true" : "false");
    addDiagKv(st, "active_affordance_ids", joinStrings(eval.active_affordance_ids, ","));
    addDiagKv(
      st, "active_affordance_categories",
      joinStrings(eval.active_affordance_categories, ","));
    addDiagKv(
      st, "active_affordance_dist_m",
      formatDouble(eval.nearest_active_affordance_distance_m, 2));
    addDiagKv(
      st, "critical_interaction_active",
      eval.critical_interaction_active ? "true" : "false");
    addDiagKv(st, "pedestrian_changed_zone", eval.pedestrian_changed_zone ? "true" : "false");

    std::vector<std::string> trans_strs;
    trans_strs.reserve(eval.zone_transitions.size());
    for (const auto & ev : eval.zone_transitions) {
      trans_strs.push_back(
        ev.pedestrian_id + ":" + ev.from_zone_id + "->" + ev.to_zone_id +
        "[" + ev.reason + "]");
    }
    addDiagKv(st, "zone_transitions", joinStrings(trans_strs, ";"));
    addDiagKv(st, "cycle_time_ms", formatDouble(cycle_ms, 2));

    arr.status.push_back(std::move(st));
    diagnostics_pub_->publish(arr);
  }

  void onTick()
  {
    const auto t0 = std::chrono::steady_clock::now();
    const double now_sec = this->now().seconds();
    if (last_diag_pub_sec_ >= 0.0 && now_sec < last_diag_pub_sec_ - 0.5) {
      last_diag_pub_sec_ = -1.0;
      decision_tracker_.reset();
    }
    if (now_sec - last_reload_check_sec_ >= 2.0) {
      last_reload_check_sec_ = now_sec;
      resolveAndLoadSemantics(false);
    }

    SemanticMapData map_copy;
    people_msgs::msg::People::SharedPtr people_msg;
    Eigen::Vector2d odom_vel_body = Eigen::Vector2d::Zero();
    bool have_odom = false;
    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      if (!has_map_) {
        publishPassThroughDiagnostics(now_sec);
        return;
      }
      map_copy = map_data_;
      people_msg = latest_people_msg_;
      odom_vel_body = latest_odom_vel_body_;
      have_odom = has_odom_;
    }

    RobotSemanticInput robot;
    try {
      const auto tf = tf_buffer_->lookupTransform(
        map_frame_, base_frame_, tf2::TimePointZero);
      robot.pos_map = Eigen::Vector2d(tf.transform.translation.x, tf.transform.translation.y);
      robot.yaw_map = tf2::getYaw(tf.transform.rotation);
      if (have_odom) {
        const double c = std::cos(robot.yaw_map);
        const double s = std::sin(robot.yaw_map);
        robot.vel_map = Eigen::Vector2d(
          c * odom_vel_body.x() - s * odom_vel_body.y(),
          s * odom_vel_body.x() + c * odom_vel_body.y());
      }
      robot.valid = true;
    } catch (const tf2::TransformException &) {
      robot.valid = false;
    }

    std::vector<PedestrianSemanticInput> people_in;
    if (people_msg) {
      const std::string p_frame = people_msg->header.frame_id.empty()
        ? map_frame_
        : people_msg->header.frame_id;
      double tx = 0.0;
      double ty = 0.0;
      double yaw = 0.0;
      bool tf_ok = (p_frame == map_frame_);
      if (!tf_ok) {
        try {
          const auto tf_p = tf_buffer_->lookupTransform(
            map_frame_, p_frame, tf2::TimePointZero);
          tx = tf_p.transform.translation.x;
          ty = tf_p.transform.translation.y;
          yaw = tf2::getYaw(tf_p.transform.rotation);
          tf_ok = true;
        } catch (const tf2::TransformException &) {
          tf_ok = false;
        }
      }

      if (tf_ok) {
        const double c = std::cos(yaw);
        const double s = std::sin(yaw);
        people_in.reserve(people_msg->people.size());
        for (const auto & p : people_msg->people) {
          PedestrianSemanticInput pi;
          pi.id = p.name;
          pi.pos_map = Eigen::Vector2d(
            tx + c * p.position.x - s * p.position.y,
            ty + s * p.position.x + c * p.position.y);
          pi.vel_map = Eigen::Vector2d(
            c * p.velocity.x - s * p.velocity.y,
            s * p.velocity.x + c * p.velocity.y);
          const std::string det_tag = findTag(p, "detected");
          pi.detected = !(det_tag == "false" || det_tag == "0");
          const std::string stat_tag = findTag(p, "is_stationary");
          pi.is_stationary = (stat_tag == "1" || stat_tag == "true");
          const std::string occ_tag = findTag(p, "occlusion_state");
          pi.occlusion_state = occ_tag.empty() ? "visible" : occ_tag;
          people_in.push_back(std::move(pi));
        }
      }
    }

    const SemanticEvaluationResult eval = analyzer_.evaluate(now_sec, map_copy, robot, people_in);

    std_msgs::msg::Header header;
    header.stamp = this->now();
    header.frame_id = map_copy.frame_id.empty() ? map_frame_ : map_copy.frame_id;

    // Publish structured SemanticContext
    social_signs_msgs::msg::SemanticContext ctx;
    ctx.header = header;
    ctx.map_name = map_copy.map_reference.map_name;
    ctx.robot_zone_id = eval.robot_zone_id;
    ctx.robot_zone_type = eval.robot_zone_type;
    ctx.corridor_width_m = static_cast<float>(eval.corridor_width_m);
    ctx.blind_corner_approaching = eval.blind_corner_approaching;
    ctx.active_blind_corner_id = eval.active_blind_corner_id;
    ctx.blind_corner_distance_m = static_cast<float>(eval.blind_corner_distance_m);
    ctx.portal_approaching = eval.portal_approaching;
    ctx.portal_restricted = eval.portal_restricted;
    ctx.active_portal_id = eval.active_portal_id;
    ctx.portal_distance_m = static_cast<float>(eval.portal_distance_m);
    ctx.affordance_active = eval.affordance_active;
    ctx.active_affordance_ids = eval.active_affordance_ids;
    ctx.active_affordance_categories = eval.active_affordance_categories;
    ctx.nearest_active_affordance_distance_m =
      static_cast<float>(eval.nearest_active_affordance_distance_m);
    ctx.critical_interaction_active = eval.critical_interaction_active;
    ctx.pedestrian_changed_zone = eval.pedestrian_changed_zone;
    for (const auto & ev : eval.zone_transitions) {
      ctx.changed_zone_pedestrian_ids.push_back(ev.pedestrian_id);
      ctx.changed_zone_from_ids.push_back(ev.from_zone_id);
      ctx.changed_zone_to_ids.push_back(ev.to_zone_id);
      ctx.changed_zone_reasons.push_back(ev.reason);
    }
    context_pub_->publish(ctx);

    // Publish flat SocialPredicateArray for social_interfaces WorldStateBridge
    social_signs_msgs::msg::SocialPredicateArray preds;
    preds.header = header;
    auto pushPred = [&preds](const std::string & k, const std::string & v) {
        social_signs_msgs::msg::SocialPredicate sp;
        sp.key = k;
        sp.value = v;
        preds.predicates.push_back(std::move(sp));
      };
    pushPred("local", eval.local_predicate);
    pushPred("robot_zone_id", eval.robot_zone_id.empty() ? "none" : eval.robot_zone_id);
    pushPred("robot_zone_type", eval.robot_zone_type);
    pushPred("corridor_width_m", formatDouble(eval.corridor_width_m, 2));
    pushPred("blind_corner_approaching", eval.blind_corner_approaching ? "true" : "false");
    pushPred(
      "blind_corner_id",
      eval.active_blind_corner_id.empty() ? "none" : eval.active_blind_corner_id);
    pushPred("blind_corner_dist_m", formatDouble(eval.blind_corner_distance_m, 2));
    pushPred("portal_approaching", eval.portal_approaching ? "true" : "false");
    pushPred("portal_restricted", eval.portal_restricted ? "true" : "false");
    pushPred("portal_id", eval.active_portal_id.empty() ? "none" : eval.active_portal_id);
    pushPred("portal_dist_m", formatDouble(eval.portal_distance_m, 2));
    pushPred("affordance_active", eval.affordance_active ? "true" : "false");
    pushPred(
      "active_affordance_id",
      eval.active_affordance_ids.empty() ? "none" : eval.active_affordance_ids.front());
    pushPred(
      "active_affordance_category",
      eval.active_affordance_categories.empty()
      ? "none"
      : eval.active_affordance_categories.front());
    pushPred("active_affordance_dist_m", formatDouble(eval.nearest_active_affordance_distance_m, 2));
    pushPred("critical_interaction_active", eval.critical_interaction_active ? "true" : "false");
    pushPred("pedestrian_changed_zone", eval.pedestrian_changed_zone ? "true" : "false");
    if (!eval.zone_transitions.empty()) {
      const auto & last = eval.zone_transitions.back();
      pushPred("changed_zone_pedestrian_id", last.pedestrian_id);
      pushPred("changed_zone_from", last.from_zone_id);
      pushPred("changed_zone_to", last.to_zone_id);
      pushPred("changed_zone_reason", last.reason);
    } else {
      pushPred("changed_zone_pedestrian_id", "none");
      pushPred("changed_zone_from", "none");
      pushPred("changed_zone_to", "none");
      pushPred("changed_zone_reason", "none");
    }
    predicates_pub_->publish(preds);

    publishDynamicMarkers(header, map_copy, eval);

    const auto t1 = std::chrono::steady_clock::now();
    const double cycle_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const auto diff = decision_tracker_.update(eval);
    publishDecisionDiagnostics(
      now_sec, cycle_ms, map_copy.map_reference.map_name, robot.valid, eval, diff);
  }

  std::string map_frame_;
  std::string base_frame_;
  std::string people_topic_;
  std::string odom_topic_;
  std::string predicates_topic_;
  std::string semantic_context_topic_;
  double publish_rate_hz_{10.0};
  std::string map_name_;
  std::string semantics_file_;
  bool publish_debug_markers_{true};
  bool render_icons_{false};
  std::string dae_cache_dir_;
  bool publish_diagnostics_{true};
  std::string diagnostics_topic_{"/diagnostics"};
  double diagnostics_heartbeat_hz_{1.0};

  SemanticAnalyzer analyzer_;
  SemanticDecisionTracker decision_tracker_;
  SemanticMapData map_data_;
  std::string resolved_file_path_;
  std::filesystem::file_time_type last_mtime_{};
  bool has_map_{false};
  bool warned_missing_file_{false};
  double last_reload_check_sec_{-10.0};
  double last_diag_pub_sec_{-1.0};

  std::mutex data_mutex_;
  Eigen::Vector2d latest_odom_vel_body_{0.0, 0.0};
  bool has_odom_{false};
  people_msgs::msg::People::SharedPtr latest_people_msg_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Publisher<social_signs_msgs::msg::SocialPredicateArray>::SharedPtr predicates_pub_;
  rclcpp::Publisher<social_signs_msgs::msg::SemanticContext>::SharedPtr context_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr static_markers_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr dynamic_markers_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_pub_;

  rclcpp::Subscription<people_msgs::msg::People>::SharedPtr people_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace social_perception

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<social_perception::SemanticMapNode>());
  rclcpp::shutdown();
  return 0;
}

