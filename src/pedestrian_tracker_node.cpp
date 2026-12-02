#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "diagnostic_msgs/msg/key_value.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "hri/hri.hpp"
#include "hri_msgs/msg/group.hpp"
#include "hri_msgs/msg/ids_list.hpp"
#include "hri_msgs/msg/ids_match.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "people_msgs/msg/people.hpp"
#include "people_msgs/msg/person.hpp"
#include "people_msgs/msg/position_measurement_array.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/image_encodings.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "social_perception/group_detector.hpp"
#include "social_perception/lidar_pipeline.hpp"
#include "social_perception/math_utils.hpp"
#include "social_perception/mht_tracker.hpp"
#include "social_perception/occlusion_model.hpp"
#include "social_perception/param_utils.hpp"
#include "social_perception/yolo_body_detector.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_msgs/msg/string.hpp"
#include "tf2/LinearMath/Quaternion.h"
#include "tf2_eigen/tf2_eigen.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2/utils.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker_array.hpp"

namespace social_perception
{

class PedestrianTrackerNode : public rclcpp::Node
{
public:
  PedestrianTrackerNode()
  : Node("pedestrian_tracker_node")
  {
    target_frame_ = declareStringParam(
      this, "target_frame", "odom",
      "Frame fixo continuo no qual os estados [px, py, vx, vy] do SR-EKF sao estimados e publicados.",
      "", true);
    lidar_detections_topic_ = declareStringParam(
      this, "lidar_detections_topic", "/social_perception/lidar_detections",
      "Topico people_msgs/PositionMeasurementArray proveniente do lidar_leg_detector_node.",
      "", true);
    scan_topic_ = declareStringParam(
      this, "scan_topic", "/base_scan_front_filtered",
      "Topico LaserScan 2D usado para raycasting polar O(1) do modelo de oclusao.",
      "", true);
    odom_topic_ = declareStringParam(
      this, "odom_topic", "/odometry/filtered",
      "Topico nav_msgs/Odometry para monitorar |omega_robo| na confirmacao cinematica adaptativa.",
      "", true);
    map_topic_ = declareStringParam(
      this, "map_topic", "/map",
      "Mapa estatico nav_msgs/OccupancyGrid para eliminar imediatamente tracks ocluidos que entrem em paredes.",
      "", true);
    keepout_topic_ = declareStringParam(
      this, "keepout_topic", "/keepout_filter_mask",
      "Mascara keepout opcional usada na poda espacial de tracks ocluidos.", "", true);
    people_topic_ = declareStringParam(
      this, "people_topic", "/people",
      "Topico de saida people_msgs/People consumido pela ProxemicLayer e controladores sociais.",
      "", true);
    publish_rate_hz_ = std::max(
      1.0,
      declareDoubleParam(
        this, "publish_rate_hz", 10.0,
        "Frequencia (Hz) do ciclo de predicao do SR-EKF e publicacao de /people, REP-155 e marcadores.",
        1.0, 50.0, 0.0, true));

    enable_libhri_ = declareBoolParam(
      this, "enable_libhri", true,
      "Ativa HRIListener (ROS4HRI) para fundir corpos, faces e pessoas (/humans/*) em coordenadas polares/cartesianas.",
      true);
    publish_hri_persons_ = declareBoolParam(
      this, "publish_hri_persons", true,
      "Publica /humans/persons/tracked e sub-topicos REP-155 (desative se hri_person_manager externo estiver ativo).");
    default_dominant_side_ = declareStringParam(
      this, "default_dominant_side", "right",
      "Convencao cultural de lado dominante ('right' ou 'left') anexada as tags de cada pedestre.",
      "right | left");

    enable_rgbd_validation_ = declareBoolParam(
      this, "enable_rgbd_validation", true,
      "Valida candidatos do LiDAR consultando mediana 9x9 na imagem de profundidade alinhada RGB-D (sem PointCloud2).",
      true);
    rgbd_depth_topic_ = declareStringParam(
      this, "rgbd_depth_topic", "/camera/camera/aligned_depth_to_color/image_raw",
      "Topico 2D de profundidade alinhada da camera RGB-D frontal (~30cm do solo).", "", true);
    rgbd_info_topic_ = declareStringParam(
      this, "rgbd_info_topic", "/camera/camera/aligned_depth_to_color/camera_info",
      "Topico CameraInfo correspondente a imagem de profundidade alinhada RGB-D.", "", true);
    rgbd_max_validation_range_ = declareDoubleParam(
      this, "rgbd_max_validation_range", 2.50,
      "Alcance maximo (m) ate onde a profundidade RGB-D e usada para reforcar/atenuar candidatos.",
      0.50, 6.0);

    MhtTrackerConfig tcfg;
    const std::string assoc_str = declareStringParam(
      this, "association_method", "mht",
      "Metodo de associacao de dados: 'mht' (K-melhores hipoteses de Murty + N-scan pruning) ou 'gnn' (Hungaro).",
      "mht | gnn");
    tcfg.association_method =
      (assoc_str == "gnn") ? AssociationMethod::kGnn : AssociationMethod::kMht;
    tcfg.accel_noise_std = declareDoubleParam(
      this, "accel_noise_std", 0.75,
      "Desvio-padrao sigma_a (m/s^2) do ruido branco de aceleracao continua na matriz Q(dt) do SR-EKF.",
      0.05, 5.0);
    tcfg.occluded_velocity_damping = declareDoubleParam(
      this, "occluded_velocity_damping", 0.88,
      "Fator de amortecimento exponencial da velocidade [0.5, 1.0] durante coasting em estado Occluded [OCC].",
      0.50, 1.0);
    tcfg.max_pedestrian_speed = declareDoubleParam(
      this, "max_pedestrian_speed", 2.60,
      "Velocidade escalar maxima plausivel (m/s) para clamp de seguranca no estado do pedestre.",
      0.50, 6.0);
    tcfg.stationary_speed_threshold = declareDoubleParam(
      this, "stationary_speed_threshold", 0.12,
      "Limiar de velocidade (m/s) abaixo do qual o pedestre e considerado estacionario.",
      0.02, 0.60);
    tcfg.gating_chi2_2dof = declareDoubleParam(
      this, "gating_chi2_2dof", 9.2103,
      "Limiar qui-quadrado com 2 GL para gating de Mahalanobis (5.991=95%, 9.2103=99%, 13.816=99.9%).",
      2.0, 25.0);
    tcfg.max_global_hypotheses = declareIntParam(
      this, "max_global_hypotheses", 6,
      "Numero maximo K de hipoteses conjuntas globais mantidas simultaneamente na arvore MHT de Murty.",
      1, 20);
    tcfg.n_scan_pruning = declareIntParam(
      this, "n_scan_pruning", 3,
      "Janela N-scan para poda de ramos alternativos antigos no MHT.",
      1, 10);

    tcfg.hits_to_confirm = declareIntParam(
      this, "hits_to_confirm", 3,
      "Observacoes consistentes necessarias para confirmar uma pista validada visualmente (camera/HRI).",
      1, 15);
    tcfg.lidar_only_hits_to_confirm = declareIntParam(
      this, "lidar_only_hits_to_confirm", 5,
      "Observacoes consistentes minimas exigidas para confirmar uma pista vista exclusivamente pelo LiDAR.",
      2, 25);
    tcfg.min_lidar_displacement_to_confirm = declareDoubleParam(
      this, "min_lidar_displacement_to_confirm", 0.30,
      "Deslocamento liquido minimo desde a origem (m) exigido para confirmar pista exclusiva de LiDAR (bloqueia pes de mesa).",
      0.0, 2.0);
    tcfg.turn_displacement_penalty_gain = declareDoubleParam(
      this, "turn_displacement_penalty_gain", 0.25,
      "Exigencia extra de deslocamento por velocidade angular do robo (m por rad/s) durante curvas.",
      0.0, 1.5);
    tcfg.min_lidar_speed_to_confirm = declareDoubleParam(
      this, "min_lidar_speed_to_confirm", 0.20,
      "Velocidade filtrada minima (m/s) no SR-EKF exigida no instante da confirmacao exclusiva por LiDAR.",
      0.0, 1.5);
    tcfg.max_confirm_heading_mismatch_rad = declareDoubleParam(
      this, "max_confirm_heading_mismatch_rad", 1.15,
      "Diferenca angular maxima (rad) entre vetor velocidade e vetor deslocamento liquido para confirmar pista de LiDAR.",
      0.20, 3.14);
    tcfg.max_tentative_stationary_age_sec = declareDoubleParam(
      this, "max_tentative_stationary_age_sec", 1.50,
      "Tempo maximo (s) que um candidato Tentative imovel de LiDAR sobrevive antes de ser reciclado.",
      0.30, 10.0);

    tcfg.min_confirmed_hits_for_occlusion = declareIntParam(
      this, "min_confirmed_hits_for_occlusion", 8,
      "Maturidade minima (numero total de hits confirmados) exigida antes de conceder retencao prolongada de oclusao [OCC].",
      1, 40);
    tcfg.max_visible_miss_time_sec = declareDoubleParam(
      this, "max_visible_miss_time_sec", 0.80,
      "Tempo maximo (s) sem deteccao quando o raycasting indica linha de visada desimpedida.",
      0.10, 5.0);
    tcfg.max_out_of_fov_time_sec = declareDoubleParam(
      this, "max_out_of_fov_time_sec", 0.60,
      "Tempo maximo (s) de retencao quando a pista sai do campo angular/alcance do LiDAR.",
      0.10, 5.0);
    tcfg.max_occluded_Hold_time_sec = declareDoubleParam(
      this, "max_occluded_hold_time_sec", 3.00,
      "Tempo maximo (s) mantendo predicao [OCC] quando ha obstaculo mais proximo bloqueando a linha de visada.",
      0.20, 10.0);
    tcfg.static_wall_clearance_m = declareDoubleParam(
      this, "static_wall_clearance_m", 0.12,
      "Margem espacial (m) ao redor de paredes do /map para eliminar imediatamente pistas [OCC] que atravessem paredes.",
      0.0, 0.80);
    tcfg.min_birth_separation_m = declareDoubleParam(
      this, "min_birth_separation_m", 0.45,
      "Separacao espacial minima (m) de pistas existentes para criar uma nova pista Tentative.",
      0.15, 1.50);
    tracker_.setConfig(tcfg);

    OcclusionConfig ocfg;
    ocfg.occlusion_margin_m = declareDoubleParam(
      this, "occlusion_margin_m", 0.25,
      "Margem radial (m): se o feixe do LiDAR medir r_scan < r_track - margem, a pista e marcada como ocluida [OCC].",
      0.05, 1.0);
    ocfg.max_sensor_range = declareDoubleParam(
      this, "max_sensor_range", 7.50,
      "Alcance util maximo (m) considerado pelo modelo polar de oclusao.",
      1.0, 25.0);
    occlusion_model_.setConfig(ocfg);

    enable_group_detection_ = declareBoolParam(
      this, "enable_group_detection", true,
      "Ativa detector sociologico de F-formations de Kendon (O-Space e p-Space) para grupos conversacionais.");

    param_cb_handle_ = this->add_on_set_parameters_callback(
      std::bind(&PedestrianTrackerNode::onParametersChanged, this, std::placeholders::_1));

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    people_pub_ = this->create_publisher<people_msgs::msg::People>(people_topic_, 10);
    matches_pub_ = this->create_publisher<hri_msgs::msg::IdsMatch>("/humans/candidate_matches", 10);
    persons_tracked_pub_ = this->create_publisher<hri_msgs::msg::IdsList>(
      "/humans/persons/tracked", 10);
    groups_tracked_pub_ = this->create_publisher<hri_msgs::msg::IdsList>(
      "/humans/groups/tracked", 10);
    group_detail_pub_ = this->create_publisher<hri_msgs::msg::Group>(
      "/social_perception/groups", 10);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
      "/social_perception/markers", 10);
    diag_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 5);

    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, rclcpp::SensorDataQoS(),
      [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
        const double wz = msg->twist.twist.angular.z;
        if (std::isfinite(wz)) {
          std::lock_guard<std::mutex> lock(tracker_mutex_);
          tracker_.setRobotAngularSpeed(std::abs(wz));
        }
      });

    auto map_qos = rclcpp::QoS(1).transient_local().reliable();
    map_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
      map_topic_, map_qos,
      [this](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        static_map_ = msg;
      });
    keepout_sub_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
      keepout_topic_, rclcpp::QoS(5),
      [this](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(map_mutex_);
        keepout_map_ = msg;
      });

    scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      scan_topic_, rclcpp::SensorDataQoS(),
      std::bind(&PedestrianTrackerNode::onScan, this, std::placeholders::_1));

    lidar_det_sub_ = this->create_subscription<people_msgs::msg::PositionMeasurementArray>(
      lidar_detections_topic_, 10,
      std::bind(&PedestrianTrackerNode::onLidarDetections, this, std::placeholders::_1));

    if (enable_rgbd_validation_) {
      rgbd_info_sub_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        rgbd_info_topic_, rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::CameraInfo::SharedPtr msg) {
          std::lock_guard<std::mutex> lock(rgbd_mutex_);
          if (msg->k[0] > 1.0 && msg->k[4] > 1.0) {
            rgbd_intrinsics_.fx = msg->k[0];
            rgbd_intrinsics_.fy = msg->k[4];
            rgbd_intrinsics_.cx = msg->k[2];
            rgbd_intrinsics_.cy = msg->k[5];
            rgbd_intrinsics_.width = static_cast<int>(msg->width);
            rgbd_intrinsics_.height = static_cast<int>(msg->height);
            has_rgbd_intrinsics_ = true;
          }
        });

      rgbd_depth_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
        rgbd_depth_topic_, rclcpp::SensorDataQoS(),
        [this](const sensor_msgs::msg::Image::SharedPtr msg) {
          std::lock_guard<std::mutex> lock(rgbd_mutex_);
          latest_depth_img_ = msg;
        });
    }

    const auto period = std::chrono::duration<double>(1.0 / publish_rate_hz_);
    cycle_timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::milliseconds>(period),
      std::bind(&PedestrianTrackerNode::onCycleTick, this));

    RCLCPP_INFO(
      this->get_logger(),
      "PedestrianTrackerNode ready (assoc='%s', min_lidar_disp=%.2fm, rate=%.1f Hz)",
      assoc_str.c_str(), tcfg.min_lidar_displacement_to_confirm, publish_rate_hz_);
  }

  void initHriListener()
  {
    if (!enable_libhri_ || hri_listener_) {
      return;
    }
    try {
      hri_listener_ = hri::HRIListener::create(this->shared_from_this());
      hri_listener_->setReferenceFrame(target_frame_);
    } catch (const std::exception & ex) {
      RCLCPP_WARN(this->get_logger(), "Failed to initialize HRIListener: %s", ex.what());
    }
  }

private:
  rcl_interfaces::msg::SetParametersResult onParametersChanged(
    const std::vector<rclcpp::Parameter> & params)
  {
    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;

    std::lock_guard<std::mutex> lock(tracker_mutex_);
    MhtTrackerConfig tcfg = tracker_.getConfig();
    OcclusionConfig ocfg = occlusion_model_.getConfig();

    for (const auto & p : params) {
      const auto & name = p.get_name();
      if (name == "publish_hri_persons") {
        publish_hri_persons_ = p.as_bool();
      } else if (name == "default_dominant_side") {
        default_dominant_side_ = p.as_string();
      } else if (name == "rgbd_max_validation_range") {
        rgbd_max_validation_range_ = p.as_double();
      } else if (name == "enable_group_detection") {
        enable_group_detection_ = p.as_bool();
      } else if (name == "association_method") {
        tcfg.association_method =
          (p.as_string() == "gnn") ? AssociationMethod::kGnn : AssociationMethod::kMht;
      } else if (name == "accel_noise_std") {
        tcfg.accel_noise_std = p.as_double();
      } else if (name == "occluded_velocity_damping") {
        tcfg.occluded_velocity_damping = p.as_double();
      } else if (name == "max_pedestrian_speed") {
        tcfg.max_pedestrian_speed = p.as_double();
      } else if (name == "stationary_speed_threshold") {
        tcfg.stationary_speed_threshold = p.as_double();
      } else if (name == "gating_chi2_2dof") {
        tcfg.gating_chi2_2dof = p.as_double();
      } else if (name == "max_global_hypotheses") {
        tcfg.max_global_hypotheses = static_cast<int>(p.as_int());
      } else if (name == "n_scan_pruning") {
        tcfg.n_scan_pruning = static_cast<int>(p.as_int());
      } else if (name == "hits_to_confirm") {
        tcfg.hits_to_confirm = static_cast<int>(p.as_int());
      } else if (name == "lidar_only_hits_to_confirm") {
        tcfg.lidar_only_hits_to_confirm = static_cast<int>(p.as_int());
      } else if (name == "min_lidar_displacement_to_confirm") {
        tcfg.min_lidar_displacement_to_confirm = p.as_double();
      } else if (name == "turn_displacement_penalty_gain") {
        tcfg.turn_displacement_penalty_gain = p.as_double();
      } else if (name == "min_lidar_speed_to_confirm") {
        tcfg.min_lidar_speed_to_confirm = p.as_double();
      } else if (name == "max_confirm_heading_mismatch_rad") {
        tcfg.max_confirm_heading_mismatch_rad = p.as_double();
      } else if (name == "max_tentative_stationary_age_sec") {
        tcfg.max_tentative_stationary_age_sec = p.as_double();
      } else if (name == "min_confirmed_hits_for_occlusion") {
        tcfg.min_confirmed_hits_for_occlusion = static_cast<int>(p.as_int());
      } else if (name == "max_visible_miss_time_sec") {
        tcfg.max_visible_miss_time_sec = p.as_double();
      } else if (name == "max_out_of_fov_time_sec") {
        tcfg.max_out_of_fov_time_sec = p.as_double();
      } else if (name == "max_occluded_hold_time_sec") {
        tcfg.max_occluded_Hold_time_sec = p.as_double();
      } else if (name == "static_wall_clearance_m") {
        tcfg.static_wall_clearance_m = p.as_double();
      } else if (name == "min_birth_separation_m") {
        tcfg.min_birth_separation_m = p.as_double();
      } else if (name == "occlusion_margin_m") {
        ocfg.occlusion_margin_m = p.as_double();
      } else if (name == "max_sensor_range") {
        ocfg.max_sensor_range = p.as_double();
      }
    }

    tracker_.setConfig(tcfg);
    occlusion_model_.setConfig(ocfg);
    return res;
  }

  void buildStaticMapViews(
    const rclcpp::Time & stamp,
    nav_msgs::msg::OccupancyGrid::SharedPtr & map_hold,
    nav_msgs::msg::OccupancyGrid::SharedPtr & keepout_hold,
    std::vector<OccupancyMapView> & out_views)
  {
    out_views.clear();
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      map_hold = static_map_;
      keepout_hold = keepout_map_;
    }

    auto addGrid = [this, &stamp, &out_views](
      const nav_msgs::msg::OccupancyGrid::SharedPtr & grid, int thresh)
    {
      if (!grid || grid->data.empty()) {
        return;
      }
      const std::string mframe = grid->header.frame_id.empty() ? "map" : grid->header.frame_id;
      Eigen::Isometry2d target_to_map = Eigen::Isometry2d::Identity();
      if (mframe != target_frame_) {
        std::string tf_err;
        if (!tf_buffer_->canTransform(
              mframe, target_frame_, tf2::TimePointZero, tf2::Duration::zero(), &tf_err))
        {
          return;
        }
        try {
          geometry_msgs::msg::TransformStamped tf_msg;
          if (tf_buffer_->canTransform(
                mframe, target_frame_, stamp, rclcpp::Duration::from_nanoseconds(0), &tf_err))
          {
            tf_msg = tf_buffer_->lookupTransform(mframe, target_frame_, stamp);
          } else {
            tf_msg = tf_buffer_->lookupTransform(mframe, target_frame_, tf2::TimePointZero);
          }
          const double yaw = tf2::getYaw(tf_msg.transform.rotation);
          target_to_map.translate(Eigen::Vector2d(
            tf_msg.transform.translation.x, tf_msg.transform.translation.y));
          target_to_map.rotate(Eigen::Rotation2Dd(yaw));
        } catch (const tf2::TransformException &) {
          return;
        }
      }
      OccupancyMapView v;
      v.width = static_cast<int>(grid->info.width);
      v.height = static_cast<int>(grid->info.height);
      v.resolution = grid->info.resolution;
      v.origin_x = grid->info.origin.position.x;
      v.origin_y = grid->info.origin.position.y;
      v.target_to_map = target_to_map;
      v.data = &grid->data;
      v.occupancy_threshold = thresh;
      out_views.push_back(v);
    };

    addGrid(map_hold, 50);
    addGrid(keepout_hold, 1);
  }

  void onScan(const sensor_msgs::msg::LaserScan::SharedPtr scan)
  {
    Eigen::Isometry2d target_to_sensor = Eigen::Isometry2d::Identity();
    if (scan->header.frame_id != target_frame_) {
      try {
        const rclcpp::Time scan_stamp(scan->header.stamp);
        geometry_msgs::msg::TransformStamped tf_msg;
        if (scan_stamp.nanoseconds() > 0 &&
            tf_buffer_->canTransform(
              scan->header.frame_id, target_frame_, scan_stamp, tf2::durationFromSec(0.03)))
        {
          tf_msg = tf_buffer_->lookupTransform(scan->header.frame_id, target_frame_, scan_stamp);
        } else {
          tf_msg = tf_buffer_->lookupTransform(
            scan->header.frame_id, target_frame_, tf2::TimePointZero, tf2::durationFromSec(0.03));
        }
        const double yaw = tf2::getYaw(tf_msg.transform.rotation);
        target_to_sensor.translate(Eigen::Vector2d(
          tf_msg.transform.translation.x, tf_msg.transform.translation.y));
        target_to_sensor.rotate(Eigen::Rotation2Dd(yaw));
      } catch (const tf2::TransformException &) {
        return;
      }
    }

    std::lock_guard<std::mutex> lock(tracker_mutex_);
    occlusion_model_.updateScan(
      scan->ranges, scan->angle_min, scan->angle_max, scan->angle_increment, target_to_sensor);
  }

  std::optional<double> sampleRgbdAlignedDepthMeters(
    const Eigen::Vector2d & pos_target,
    const rclcpp::Time & stamp) const
  {
    sensor_msgs::msg::Image::SharedPtr depth_msg;
    CameraIntrinsics K;
    {
      std::lock_guard<std::mutex> lock(rgbd_mutex_);
      if (!has_rgbd_intrinsics_ || !latest_depth_img_) {
        return std::nullopt;
      }
      depth_msg = latest_depth_img_;
      K = rgbd_intrinsics_;
    }

    if (depth_msg->header.frame_id.empty()) {
      return std::nullopt;
    }

    Eigen::Isometry3d target_to_depth = Eigen::Isometry3d::Identity();
    try {
      const auto tf_msg = (stamp.nanoseconds() > 0 &&
        tf_buffer_->canTransform(depth_msg->header.frame_id, target_frame_, stamp, tf2::durationFromSec(0.02)))
          ? tf_buffer_->lookupTransform(depth_msg->header.frame_id, target_frame_, stamp)
          : tf_buffer_->lookupTransform(
              depth_msg->header.frame_id, target_frame_, tf2::TimePointZero, tf2::durationFromSec(0.02));
      target_to_depth = tf2::transformToEigen(tf_msg);
    } catch (const tf2::TransformException &) {
      return std::nullopt;
    }

    const Eigen::Vector3d pt_opt =
      target_to_depth * Eigen::Vector3d(pos_target.x(), pos_target.y(), 0.30);
    if (!pt_opt.allFinite() || pt_opt.z() <= 0.25 || pt_opt.z() > rgbd_max_validation_range_) {
      return std::nullopt;
    }

    const int u = static_cast<int>(std::llround(K.fx * (pt_opt.x() / pt_opt.z()) + K.cx));
    const int v = static_cast<int>(std::llround(K.fy * (pt_opt.y() / pt_opt.z()) + K.cy));
    if (u < 4 || u >= static_cast<int>(depth_msg->width) - 4 ||
        v < 4 || v >= static_cast<int>(depth_msg->height) - 4)
    {
      return std::nullopt;
    }

    const bool is_16u = (depth_msg->encoding == sensor_msgs::image_encodings::TYPE_16UC1 ||
                         depth_msg->encoding == sensor_msgs::image_encodings::MONO16);
    const bool is_32f = (depth_msg->encoding == sensor_msgs::image_encodings::TYPE_32FC1);
    if (!is_16u && !is_32f) {
      return std::nullopt;
    }

    std::vector<double> valid_depths;
    valid_depths.reserve(25);
    for (int dy = -4; dy <= 4; dy += 2) {
      const uint8_t * row =
        depth_msg->data.data() + static_cast<size_t>(v + dy) * depth_msg->step;
      for (int dx = -4; dx <= 4; dx += 2) {
        double d_m = 0.0;
        if (is_16u) {
          const uint16_t mm = reinterpret_cast<const uint16_t *>(row)[u + dx];
          d_m = static_cast<double>(mm) * 1e-3;
        } else {
          d_m = static_cast<double>(reinterpret_cast<const float *>(row)[u + dx]);
        }
        if (std::isfinite(d_m) && d_m > 0.15 && d_m < 8.0) {
          valid_depths.push_back(d_m);
        }
      }
    }

    if (valid_depths.size() < 3) {
      return std::nullopt;
    }
    std::nth_element(
      valid_depths.begin(), valid_depths.begin() + valid_depths.size() / 2, valid_depths.end());
    return valid_depths[valid_depths.size() / 2];
  }

  void onLidarDetections(const people_msgs::msg::PositionMeasurementArray::SharedPtr msg)
  {
    const rclcpp::Time stamp =
      (msg->header.stamp.sec == 0 && msg->header.stamp.nanosec == 0)
        ? this->now()
        : rclcpp::Time(msg->header.stamp);

    Eigen::Isometry2d msg_to_target = Eigen::Isometry2d::Identity();
    if (!msg->header.frame_id.empty() && msg->header.frame_id != target_frame_) {
      try {
        const auto tf_msg = (stamp.nanoseconds() > 0)
          ? tf_buffer_->lookupTransform(
              target_frame_, msg->header.frame_id, stamp, tf2::durationFromSec(0.06))
          : tf_buffer_->lookupTransform(
              target_frame_, msg->header.frame_id, tf2::TimePointZero, tf2::durationFromSec(0.05));
        const double yaw = tf2::getYaw(tf_msg.transform.rotation);
        msg_to_target.translate(Eigen::Vector2d(
          tf_msg.transform.translation.x, tf_msg.transform.translation.y));
        msg_to_target.rotate(Eigen::Rotation2Dd(yaw));
      } catch (const tf2::TransformException &) {
        return;
      }
    }

    std::vector<MultiModalMeasurement> batch;
    batch.reserve(msg->people.size());

    for (const auto & pm : msg->people) {
      Eigen::Vector2d pos(pm.pos.x, pm.pos.y);
      if (!pos.allFinite()) {
        continue;
      }
      pos = msg_to_target * pos;

      Eigen::Matrix2d cov;
      cov << pm.covariance[0], pm.covariance[1],
             pm.covariance[3], pm.covariance[4];
      cov = ensureBoundedSPD2x2(cov, 1e-4, 4.0);

      double conf = std::clamp(pm.reliability, 0.1, 0.99);

      if (enable_rgbd_validation_) {
        const auto d_opt = sampleRgbdAlignedDepthMeters(pos, stamp);
        if (d_opt.has_value()) {
          try {
            const auto tf_cam = tf_buffer_->lookupTransform(
              target_frame_, latest_depth_img_->header.frame_id,
              tf2::TimePointZero, tf2::durationFromSec(0.01));
            const double expected_d = std::hypot(
              pos.x() - tf_cam.transform.translation.x,
              pos.y() - tf_cam.transform.translation.y);
            if (std::abs(*d_opt - expected_d) <= 0.35) {
              conf = std::min(0.99, conf + 0.15);
              cov *= 0.75;
            } else if (*d_opt > expected_d + 0.55) {
              conf *= 0.60;
            }
          } catch (const tf2::TransformException &) {
          }
        }
      }

      MultiModalMeasurement m;
      m.source = ModalitySource::kLidar;
      m.is_polar = false;
      m.position = pos;
      m.covariance = cov;
      m.confidence = conf;
      m.is_paired_legs = (pm.initialization != 0);
      batch.push_back(m);
    }

    nav_msgs::msg::OccupancyGrid::SharedPtr map_hold, keepout_hold;
    std::vector<OccupancyMapView> static_views;
    buildStaticMapViews(stamp, map_hold, keepout_hold, static_views);

    std::lock_guard<std::mutex> lock(tracker_mutex_);
    tracker_.processMeasurements(stamp.seconds(), batch, &occlusion_model_, static_views);
  }

  void collectAndFuseLibHri(
    double now_sec,
    const std::vector<OccupancyMapView> & static_views)
  {
    if (!enable_libhri_) {
      return;
    }
    if (!hri_listener_) {
      initHriListener();
      if (!hri_listener_) {
        return;
      }
    }

    Eigen::Vector2d cam_origin = Eigen::Vector2d::Zero();
    try {
      const auto tf_base = tf_buffer_->lookupTransform(
        target_frame_, "base_link", tf2::TimePointZero, tf2::durationFromSec(0.02));
      cam_origin = Eigen::Vector2d(
        tf_base.transform.translation.x, tf_base.transform.translation.y);
    } catch (const tf2::TransformException &) {
    }

    std::vector<MultiModalMeasurement> hri_batch;

    for (const auto & [bid, body_ptr] : hri_listener_->getBodies()) {
      if (!body_ptr || !body_ptr->valid()) {
        continue;
      }
      const auto tf_opt = body_ptr->transform();
      if (!tf_opt.has_value()) {
        continue;
      }
      const Eigen::Vector2d pos(
        tf_opt->transform.translation.x, tf_opt->transform.translation.y);
      if (!pos.allFinite()) {
        continue;
      }
      const Eigen::Vector2d rel = pos - cam_origin;
      const double r = rel.norm();
      if (r < 0.15 || r > 10.0) {
        continue;
      }

      MultiModalMeasurement m;
      m.source = ModalitySource::kVisionBody;
      m.is_polar = true;
      m.sensor_origin = cam_origin;
      m.bearing_rad = std::atan2(rel.y(), rel.x());
      m.range_m = r;
      m.bearing_std = 0.035;
      m.range_std = 0.42;
      m.confidence = 0.80;
      m.hri_id = bid;
      hri_batch.push_back(std::move(m));
    }

    for (const auto & [fid, face_ptr] : hri_listener_->getFaces()) {
      if (!face_ptr || !face_ptr->valid()) {
        continue;
      }
      const auto tf_opt = face_ptr->transform();
      if (!tf_opt.has_value()) {
        continue;
      }
      const Eigen::Vector2d pos(
        tf_opt->transform.translation.x, tf_opt->transform.translation.y);
      if (!pos.allFinite()) {
        continue;
      }
      const Eigen::Vector2d rel = pos - cam_origin;
      const double r = rel.norm();
      if (r < 0.15 || r > 8.0) {
        continue;
      }

      MultiModalMeasurement m;
      m.source = ModalitySource::kVisionFace;
      m.is_polar = true;
      m.sensor_origin = cam_origin;
      m.bearing_rad = std::atan2(rel.y(), rel.x());
      m.range_m = r;
      m.bearing_std = 0.030;
      m.range_std = 0.45;
      m.confidence = 0.85;
      m.hri_id = fid;
      m.observed_yaw_rad = tf2::getYaw(tf_opt->transform.rotation);
      hri_batch.push_back(std::move(m));
    }

    if (!publish_hri_persons_) {
      for (const auto & [pid, person_ptr] : hri_listener_->getTrackedPersons()) {
        if (!person_ptr || !person_ptr->valid()) {
          continue;
        }
        const auto tf_opt = person_ptr->transform();
        if (!tf_opt.has_value()) {
          continue;
        }
        const Eigen::Vector2d pos(
          tf_opt->transform.translation.x, tf_opt->transform.translation.y);
        if (!pos.allFinite()) {
          continue;
        }

        MultiModalMeasurement m;
        m.source = ModalitySource::kHriPerson;
        m.is_polar = false;
        m.position = pos;
        m.covariance = Eigen::Matrix2d::Identity() * 0.06;
        m.confidence = 0.90;
        m.hri_id = pid;
        m.observed_yaw_rad = tf2::getYaw(tf_opt->transform.rotation);
        hri_batch.push_back(std::move(m));
      }
    }

    if (!hri_batch.empty()) {
      std::lock_guard<std::mutex> lock(tracker_mutex_);
      tracker_.processMeasurements(now_sec, hri_batch, &occlusion_model_, static_views);
    }
  }

  void onCycleTick()
  {
    const auto t0 = std::chrono::steady_clock::now();
    const rclcpp::Time stamp = this->now();
    const double now_sec = stamp.seconds();

    nav_msgs::msg::OccupancyGrid::SharedPtr map_hold, keepout_hold;
    std::vector<OccupancyMapView> static_views;
    buildStaticMapViews(stamp, map_hold, keepout_hold, static_views);

    collectAndFuseLibHri(now_sec, static_views);

    std::vector<TrackedPedestrian> tracks;
    size_t num_hypotheses = 1;
    {
      std::lock_guard<std::mutex> lock(tracker_mutex_);
      tracker_.predict(now_sec);
      tracker_.pruneStaticWallCollisions(static_views);
      tracks = tracker_.getActiveTracks();
      num_hypotheses = tracker_.numHypotheses();
    }

    std::vector<DetectedSocialGroup> groups;
    std::unordered_map<std::string, DetectedSocialGroup> member_to_group;
    if (enable_group_detection_ && tracks.size() >= 2) {
      std::vector<GroupPersonInput> g_inputs;
      g_inputs.reserve(tracks.size());
      for (const auto & trk : tracks) {
        g_inputs.push_back(
          {trk.name, trk.position, trk.velocity, trk.yaw, trk.has_valid_orientation});
      }
      groups = group_detector_.detectGroups(g_inputs);
      for (const auto & grp : groups) {
        for (const auto & mid : grp.member_ids) {
          member_to_group[mid] = grp;
        }
      }
    }

    people_msgs::msg::People people_msg;
    people_msg.header.stamp = stamp;
    people_msg.header.frame_id = target_frame_;
    people_msg.people.reserve(tracks.size());

    hri_msgs::msg::IdsList hri_persons_ids;
    hri_persons_ids.header.stamp = stamp;
    hri_persons_ids.header.frame_id = target_frame_;

    std::vector<geometry_msgs::msg::TransformStamped> person_tfs;
    std::unordered_set<std::string> active_person_ids;

    for (auto & trk : tracks) {
      people_msgs::msg::Person p;
      p.name = trk.name;
      p.position.x = trk.position.x();
      p.position.y = trk.position.y();
      p.position.z = 0.0;
      p.velocity.x = trk.velocity.x();
      p.velocity.y = trk.velocity.y();
      p.velocity.z = 0.0;
      p.reliability = trk.reliability;

      auto addTag = [&p](const std::string & k, const std::string & v) {
        p.tagnames.push_back(k);
        p.tags.push_back(v);
      };
      addTag("yaw", std::to_string(trk.yaw));
      addTag("has_orientation", trk.has_valid_orientation ? "1" : "0");
      addTag("is_stationary", trk.is_stationary ? "1" : "0");
      addTag("dominant_side", default_dominant_side_);
      addTag(
        "occlusion_state",
        (trk.status == TrackStatus::kOccluded) ? "occluded" : "visible");

      auto git = member_to_group.find(trk.name);
      if (git != member_to_group.end()) {
        trk.group_id = git->second.group_id;
        addTag("group_id", git->second.group_id);
        addTag("group_ox", std::to_string(git->second.o_space_center.x()));
        addTag("group_oy", std::to_string(git->second.o_space_center.y()));
        addTag("group_oradius", std::to_string(git->second.o_space_radius));
        addTag("group_pradius", std::to_string(git->second.p_space_radius));
      }

      people_msg.people.push_back(std::move(p));

      if (!trk.hri_body_id.empty()) {
        hri_msgs::msg::IdsMatch match;
        match.id1 = trk.hri_body_id;
        match.id1_type = hri_msgs::msg::IdsMatch::BODY;
        match.id2 = trk.name;
        match.id2_type = hri_msgs::msg::IdsMatch::PERSON;
        match.confidence = static_cast<float>(trk.reliability);
        matches_pub_->publish(match);
      }
      if (!trk.hri_face_id.empty()) {
        hri_msgs::msg::IdsMatch match;
        match.id1 = trk.hri_face_id;
        match.id1_type = hri_msgs::msg::IdsMatch::FACE;
        match.id2 = trk.name;
        match.id2_type = hri_msgs::msg::IdsMatch::PERSON;
        match.confidence = static_cast<float>(trk.reliability);
        matches_pub_->publish(match);
      }

      if (publish_hri_persons_) {
        hri_persons_ids.ids.push_back(trk.name);
        active_person_ids.insert(trk.name);
        publishPersonRep155Subtopics(trk);

        geometry_msgs::msg::TransformStamped tf_p;
        tf_p.header.stamp = stamp;
        tf_p.header.frame_id = target_frame_;
        tf_p.child_frame_id = "person_" + trk.name;
        tf_p.transform.translation.x = trk.position.x();
        tf_p.transform.translation.y = trk.position.y();
        tf_p.transform.translation.z = 0.0;
        tf2::Quaternion q;
        q.setRPY(0.0, 0.0, trk.yaw);
        tf_p.transform.rotation = tf2::toMsg(q);
        person_tfs.push_back(tf_p);
      }
    }

    people_pub_->publish(people_msg);

    if (publish_hri_persons_) {
      persons_tracked_pub_->publish(hri_persons_ids);
      if (!person_tfs.empty()) {
        tf_broadcaster_->sendTransform(person_tfs);
      }
      pruneStalePersonPublishers(active_person_ids);
    }

    hri_msgs::msg::IdsList group_ids_msg;
    group_ids_msg.header.stamp = stamp;
    group_ids_msg.header.frame_id = target_frame_;
    for (const auto & grp : groups) {
      group_ids_msg.ids.push_back(grp.group_id);
      hri_msgs::msg::Group g_msg;
      g_msg.header = group_ids_msg.header;
      g_msg.group_id = grp.group_id;
      g_msg.members = grp.member_ids;
      group_detail_pub_->publish(g_msg);
    }
    groups_tracked_pub_->publish(group_ids_msg);

    publishVisualizationMarkers(people_msg.header, tracks, groups);

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    publishDiagnostics(ms, tracks.size(), num_hypotheses);
  }

  struct PersonRep155Pubs
  {
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr body_id;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr face_id;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr anonymous;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr loc_conf;
  };

  void publishPersonRep155Subtopics(const TrackedPedestrian & trk)
  {
    auto it = person_pubs_.find(trk.name);
    if (it == person_pubs_.end()) {
      auto latched = rclcpp::QoS(1).transient_local().reliable();
      const std::string base = "/humans/persons/" + trk.name;
      PersonRep155Pubs pubs;
      pubs.body_id = this->create_publisher<std_msgs::msg::String>(base + "/body_id", latched);
      pubs.face_id = this->create_publisher<std_msgs::msg::String>(base + "/face_id", latched);
      pubs.anonymous = this->create_publisher<std_msgs::msg::Bool>(base + "/anonymous", latched);
      pubs.loc_conf = this->create_publisher<std_msgs::msg::Float32>(
        base + "/location_confidence", 5);
      it = person_pubs_.emplace(trk.name, std::move(pubs)).first;

      std_msgs::msg::Bool anon_msg;
      anon_msg.data = true;
      it->second.anonymous->publish(anon_msg);
    }

    if (!trk.hri_body_id.empty()) {
      std_msgs::msg::String s;
      s.data = trk.hri_body_id;
      it->second.body_id->publish(s);
    }
    if (!trk.hri_face_id.empty()) {
      std_msgs::msg::String s;
      s.data = trk.hri_face_id;
      it->second.face_id->publish(s);
    }
    std_msgs::msg::Float32 conf;
    conf.data = static_cast<float>(trk.reliability);
    it->second.loc_conf->publish(conf);
  }

  void pruneStalePersonPublishers(const std::unordered_set<std::string> & active)
  {
    for (auto it = person_pubs_.begin(); it != person_pubs_.end(); ) {
      if (active.find(it->first) == active.end()) {
        it = person_pubs_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void publishVisualizationMarkers(
    const std_msgs::msg::Header & header,
    const std::vector<TrackedPedestrian> & tracks,
    const std::vector<DetectedSocialGroup> & groups)
  {
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker clear;
    clear.header = header;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(clear);

    for (size_t i = 0; i < tracks.size(); ++i) {
      const auto & t = tracks[i];
      const bool occ = (t.status == TrackStatus::kOccluded);

      visualization_msgs::msg::Marker body;
      body.header = header;
      body.ns = "tracked_pedestrians";
      body.id = static_cast<int>(t.track_id * 10);
      body.type = visualization_msgs::msg::Marker::CYLINDER;
      body.action = visualization_msgs::msg::Marker::ADD;
      body.pose.position.x = t.position.x();
      body.pose.position.y = t.position.y();
      body.pose.position.z = 0.85;
      body.pose.orientation.w = 1.0;
      body.scale.x = 0.42;
      body.scale.y = 0.42;
      body.scale.z = 1.70;
      body.color.r = occ ? 1.0f : 0.15f;
      body.color.g = occ ? 0.65f : 0.80f;
      body.color.b = occ ? 0.10f : 0.95f;
      body.color.a = occ ? 0.45f : 0.80f;
      body.lifetime = rclcpp::Duration::from_seconds(0.25);
      ma.markers.push_back(body);

      visualization_msgs::msg::Marker arrow;
      arrow.header = header;
      arrow.ns = "pedestrian_heading";
      arrow.id = static_cast<int>(t.track_id * 10 + 1);
      arrow.type = visualization_msgs::msg::Marker::ARROW;
      arrow.action = visualization_msgs::msg::Marker::ADD;
      arrow.pose.position.x = t.position.x();
      arrow.pose.position.y = t.position.y();
      arrow.pose.position.z = 1.0;
      tf2::Quaternion q;
      q.setRPY(0.0, 0.0, t.yaw);
      arrow.pose.orientation = tf2::toMsg(q);
      arrow.scale.x = std::max(0.35, t.velocity.norm());
      arrow.scale.y = 0.08;
      arrow.scale.z = 0.08;
      arrow.color.r = 1.0f;
      arrow.color.g = 0.95f;
      arrow.color.b = 0.2f;
      arrow.color.a = 0.95f;
      arrow.lifetime = rclcpp::Duration::from_seconds(0.25);
      ma.markers.push_back(arrow);

      visualization_msgs::msg::Marker label;
      label.header = header;
      label.ns = "pedestrian_labels";
      label.id = static_cast<int>(t.track_id * 10 + 2);
      label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      label.action = visualization_msgs::msg::Marker::ADD;
      label.pose.position.x = t.position.x();
      label.pose.position.y = t.position.y();
      label.pose.position.z = 1.90;
      label.scale.z = 0.22;
      label.color.r = 1.0f;
      label.color.g = 1.0f;
      label.color.b = 1.0f;
      label.color.a = 1.0f;
      label.text = t.name + (occ ? " [OCC]" : "");
      label.lifetime = rclcpp::Duration::from_seconds(0.25);
      ma.markers.push_back(label);
    }

    for (size_t g = 0; g < groups.size(); ++g) {
      visualization_msgs::msg::Marker o_space;
      o_space.header = header;
      o_space.ns = "social_groups_ospace";
      o_space.id = static_cast<int>(g);
      o_space.type = visualization_msgs::msg::Marker::CYLINDER;
      o_space.action = visualization_msgs::msg::Marker::ADD;
      o_space.pose.position.x = groups[g].o_space_center.x();
      o_space.pose.position.y = groups[g].o_space_center.y();
      o_space.pose.position.z = 0.05;
      o_space.pose.orientation.w = 1.0;
      o_space.scale.x = groups[g].o_space_radius * 2.0;
      o_space.scale.y = groups[g].o_space_radius * 2.0;
      o_space.scale.z = 0.05;
      o_space.color.r = 0.95f;
      o_space.color.g = 0.25f;
      o_space.color.b = 0.45f;
      o_space.color.a = 0.40f;
      o_space.lifetime = rclcpp::Duration::from_seconds(0.25);
      ma.markers.push_back(o_space);
    }

    marker_pub_->publish(ma);
  }

  void publishDiagnostics(double cycle_ms, size_t num_tracks, size_t num_hyp)
  {
    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = this->now();
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = "social_perception: pedestrian_tracker";
    st.level = (cycle_ms < 25.0)
                 ? diagnostic_msgs::msg::DiagnosticStatus::OK
                 : diagnostic_msgs::msg::DiagnosticStatus::WARN;
    st.message = "SR-EKF + MHT/GNN multi-modal pedestrian tracker";
    diagnostic_msgs::msg::KeyValue kv1, kv2, kv3;
    kv1.key = "cycle_time_ms";
    kv1.value = std::to_string(cycle_ms);
    kv2.key = "active_tracks";
    kv2.value = std::to_string(num_tracks);
    kv3.key = "mht_hypotheses";
    kv3.value = std::to_string(num_hyp);
    st.values = {kv1, kv2, kv3};
    arr.status.push_back(st);
    diag_pub_->publish(arr);
  }

  std::string target_frame_;
  std::string lidar_detections_topic_;
  std::string scan_topic_;
  std::string odom_topic_;
  std::string map_topic_;
  std::string keepout_topic_;
  std::string people_topic_;
  double publish_rate_hz_ = 10.0;

  bool enable_libhri_ = true;
  bool publish_hri_persons_ = true;
  std::string default_dominant_side_ = "right";

  bool enable_rgbd_validation_ = true;
  std::string rgbd_depth_topic_;
  std::string rgbd_info_topic_;
  double rgbd_max_validation_range_ = 2.50;
  bool enable_group_detection_ = true;

  std::mutex tracker_mutex_;
  MultiModalMhtTracker tracker_;
  LaserOcclusionModel occlusion_model_;
  GroupDetector group_detector_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

  std::mutex map_mutex_;
  nav_msgs::msg::OccupancyGrid::SharedPtr static_map_;
  nav_msgs::msg::OccupancyGrid::SharedPtr keepout_map_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  std::shared_ptr<hri::HRIListener> hri_listener_;

  mutable std::mutex rgbd_mutex_;
  CameraIntrinsics rgbd_intrinsics_;
  bool has_rgbd_intrinsics_ = false;
  sensor_msgs::msg::Image::SharedPtr latest_depth_img_;

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr keepout_sub_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
  rclcpp::Subscription<people_msgs::msg::PositionMeasurementArray>::SharedPtr lidar_det_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr rgbd_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgbd_depth_sub_;

  rclcpp::Publisher<people_msgs::msg::People>::SharedPtr people_pub_;
  rclcpp::Publisher<hri_msgs::msg::IdsMatch>::SharedPtr matches_pub_;
  rclcpp::Publisher<hri_msgs::msg::IdsList>::SharedPtr persons_tracked_pub_;
  rclcpp::Publisher<hri_msgs::msg::IdsList>::SharedPtr groups_tracked_pub_;
  rclcpp::Publisher<hri_msgs::msg::Group>::SharedPtr group_detail_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
  rclcpp::TimerBase::SharedPtr cycle_timer_;

  std::unordered_map<std::string, PersonRep155Pubs> person_pubs_;
};

}  // namespace social_perception

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<social_perception::PedestrianTrackerNode>();
  node->initHriListener();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
