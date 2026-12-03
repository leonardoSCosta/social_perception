#include <Eigen/Eigenvalues>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "diagnostic_msgs/msg/diagnostic_status.hpp"
#include "diagnostic_msgs/msg/key_value.hpp"
#include "laser_geometry/laser_geometry.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "people_msgs/msg/position_measurement.hpp"
#include "people_msgs/msg/position_measurement_array.hpp"
#include "rcl_interfaces/msg/set_parameters_result.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "social_perception/lidar_pipeline.hpp"
#include "social_perception/math_utils.hpp"
#include "social_perception/param_utils.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2/utils.h"
#include "tf2_ros/buffer.h"
#include "tf2_ros/create_timer_ros.h"
#include "tf2_ros/message_filter.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker_array.hpp"

namespace social_perception
{

class LidarLegDetectorNode : public rclcpp::Node
{
public:
  LidarLegDetectorNode()
  : Node("lidar_leg_detector_node")
  {
    scan_topic_ = declareStringParam(
      this, "scan_topic", "/base_scan_front_filtered",
      "Topico LaserScan 2D horizontal (~20cm do solo) de entrada.", "", true);
    odom_topic_ = declareStringParam(
      this, "odom_topic", "/odometry/filtered",
      "Topico nav_msgs/Odometry filtrado (EKF) usado para compensar covariancia de ego-motion.",
      "", true);
    target_frame_ = declareStringParam(
      this, "target_frame", "odom",
      "Frame fixo continuo para deskewing intra-scan (SLERP) e publicacao das deteccoes.",
      "", true);
    map_topic_ = declareStringParam(
      this, "map_topic", "/map",
      "Topico nav_msgs/OccupancyGrid do mapa estatico para rejeitar paredes/estantes mapeadas.",
      "", true);
    keepout_topic_ = declareStringParam(
      this, "keepout_topic", "/keepout_filter_mask",
      "Topico opcional de mascara keepout para suprimir candidatos sobre zonas proibidas.",
      "", true);
    output_topic_ = declareStringParam(
      this, "detections_topic", "/social_perception/lidar_detections",
      "Topico de saida people_msgs/PositionMeasurementArray com candidatos de pernas/pares.",
      "", true);
    publish_debug_markers_ = declareBoolParam(
      this, "publish_debug_markers", true,
      "Publica cilindros, rotulos e elipses 2-sigma em /social_perception/lidar_markers.");

    LidarPipelineConfig cfg;
    cfg.min_range = declareDoubleParam(
      this, "min_range", 0.10,
      "Alcance minimo valido (m) dos feixes do LiDAR (ignora reflexos na carenagem).",
      0.01, 2.0);
    cfg.max_range = declareDoubleParam(
      this, "max_range", 7.50,
      "Alcance maximo (m) considerado para segmentacao de pernas (acima disso a resolucao angular cai).",
      1.0, 25.0);
    cfg.use_static_map_filter = declareBoolParam(
      this, "use_static_map_filter", true,
      "Filtra clusters cujos pontos caem dentro de celulas ocupadas infladas do /map ou keepout.");
    cfg.map_inflation_radius = declareDoubleParam(
      this, "map_inflation_radius", 0.30,
      "Raio de inflacao (m) ao redor de celulas ocupadas do /map para descartar clusters estaticos.",
      0.0, 1.50);

    const std::string seg_str = declareStringParam(
      this, "segmentation_method", "jump_iepf",
      "Algoritmo de segmentacao 2D: 'jump_iepf' (Dietmayer adaptativo + divisao recursiva IEPF) ou 'euclidean'.",
      "jump_iepf | euclidean");
    cfg.segmentation_method =
      (seg_str == "euclidean") ? SegmentationMethod::kEuclidean : SegmentationMethod::kJumpIepf;

    cfg.jump_dist_c0 = declareDoubleParam(
      this, "jump_dist_c0", 0.12,
      "Termo constante c0 (m) do limiar adaptativo de salto de Dietmayer: d_th = c0 + c1 * min(r_i, r_{i-1}).",
      0.02, 1.0);
    cfg.jump_dist_c1 = declareDoubleParam(
      this, "jump_dist_c1", 0.035,
      "Ganho proporcional ao alcance c1 (adimensional) no limiar de Dietmayer; compensa divergencia angular dos raios.",
      0.0, 0.30);
    cfg.euclidean_cluster_dist = declareDoubleParam(
      this, "euclidean_cluster_dist", 0.16,
      "Distancia Euclidiana maxima (m) entre pontos consecutivos quando segmentation_method='euclidean'.",
      0.03, 1.0);
    cfg.iepf_split_threshold = declareDoubleParam(
      this, "iepf_split_threshold", 0.06,
      "Desvio perpendicular maximo (m) no Iterative End-Point Fit (IEPF) antes de quebrar uma polilinha em quina.",
      0.01, 0.50);
    cfg.wall_line_min_length = declareDoubleParam(
      this, "wall_line_min_length", 0.45,
      "Comprimento minimo (m) para um segmento retilineo ser classificado e rejeitado como parede.",
      0.10, 3.0);
    cfg.wall_line_max_residual = declareDoubleParam(
      this, "wall_line_max_residual", 0.028,
      "RMSE maximo de colinearidade (m) para classificar um segmento longo como parede plana.",
      0.005, 0.20);
    cfg.reject_wall_corner_stubs = declareBoolParam(
      this, "reject_wall_corner_stubs", true,
      "Rejeita pequenos tocos adjacentes as extremidades de paredes (evita falsos positivos em quinas em 'L' de estantes).");
    cfg.wall_corner_index_margin = declareIntParam(
      this, "wall_corner_index_margin", 4,
      "Margem maxima em indices angulares do scan para considerar um subcluster colado a extremidade de uma parede.",
      1, 20);
    cfg.wall_corner_dist_margin = declareDoubleParam(
      this, "wall_corner_dist_margin", 0.15,
      "Distancia espacial maxima (m) ate a ponta de uma parede rejeitada para descartar toco de quina em 'L'.",
      0.02, 0.60);
    cfg.min_cluster_points = declareIntParam(
      this, "min_cluster_points", 3,
      "Numero minimo de feixes validos do LiDAR para formar um candidato a canela (3 permite detectar ate ~5-6m).",
      3, 30);
    cfg.max_cluster_points = declareIntParam(
      this, "max_cluster_points", 350,
      "Numero maximo de pontos em um unico cluster candidato a perna (suporta DenseBoost de perto).",
      10, 800);

    const std::string cls_str = declareStringParam(
      this, "classifier_method", "geometric_taubin",
      "Classificador de canelas: 'geometric_taubin' (circulo SVD de Taubin), 'cnn_1d_onnx' ou 'naive_cluster'.",
      "geometric_taubin | cnn_1d_onnx | naive_cluster");
    cfg.classifier_method = parseClassifierMethod(cls_str);

    cfg.min_leg_width = declareDoubleParam(
      this, "min_leg_width", 0.035,
      "Largura fisica minima (m) entre extremidades do cluster de uma canela humana.",
      0.01, 0.40);
    cfg.max_leg_width = declareDoubleParam(
      this, "max_leg_width", 0.32,
      "Largura fisica maxima (m) de uma canela/calca individual (acima disso costuma ser caixa/mobilia).",
      0.08, 0.80);
    cfg.min_circle_radius = declareDoubleParam(
      this, "min_circle_radius", 0.025,
      "Raio minimo (m) do circulo ajustado pelo metodo algebrico de Taubin.",
      0.01, 0.30);
    cfg.max_circle_radius = declareDoubleParam(
      this, "max_circle_radius", 0.18,
      "Raio maximo (m) do circulo de Taubin para uma perna real (evita arcos rasos de paredes curvas).",
      0.05, 0.60);
    cfg.max_circle_rmse = declareDoubleParam(
      this, "max_circle_rmse", 0.035,
      "Erro quadratico medio radial maximo (m) tolerado no ajuste circular de Taubin.",
      0.005, 0.20);
    cfg.min_leg_confidence = declareDoubleParam(
      this, "min_leg_confidence", 0.45,
      "Score minimo de confianca [0, 1] exigido para aceitar um cluster como perna candidata.",
      0.05, 0.99);
    cfg.allow_sim_cylinder_clusters = declareBoolParam(
      this, "allow_sim_cylinder_clusters", false,
      "Modo simulacao Gazebo: aceita cilindros largos (~0.44m) do pacote pedestrian_sim como pedestre unico.");
    cfg.sim_cylinder_max_width = declareDoubleParam(
      this, "sim_cylinder_max_width", 0.50,
      "Largura maxima (m) aceita quando allow_sim_cylinder_clusters=true.",
      0.20, 1.0);
    cfg.sim_cylinder_max_radius = declareDoubleParam(
      this, "sim_cylinder_max_radius", 0.28,
      "Raio maximo (m) aceito quando allow_sim_cylinder_clusters=true.",
      0.10, 0.60);
    cfg.cnn_onnx_model_path = declareStringParam(
      this, "cnn_onnx_model_path", "",
      "Caminho para modelo ONNX 1D-CNN (estilo DROW/upo_laser_people_detector) quando classifier_method='cnn_1d_onnx'.");
    cfg.cnn_window_size = declareIntParam(
      this, "cnn_window_size", 48,
      "Tamanho fixo da janela polar reamostrada para entrada do modelo 1D-CNN.",
      16, 256);
    cfg.cnn_fallback_to_geometric = declareBoolParam(
      this, "cnn_fallback_to_geometric", true,
      "Usa automaticamente geometric_taubin caso o modelo 1D-CNN ONNX nao esteja carregado.");

    cfg.enable_leg_pairing = declareBoolParam(
      this, "enable_leg_pairing", true,
      "Pareia duas canelas proximas compatibilizando centroide da pessoa e reduzindo covariancia.");
    cfg.min_leg_pair_dist = declareDoubleParam(
      this, "min_leg_pair_dist", 0.08,
      "Separacao minima centro-a-centro (m) entre duas canelas para formar um par bipedal.",
      0.03, 0.50);
    cfg.max_leg_pair_dist = declareDoubleParam(
      this, "max_leg_pair_dist", 0.50,
      "Separacao maxima centro-a-centro (m) entre duas canelas durante passada normal.",
      0.15, 1.00);
    cfg.emit_unpaired_legs = declareBoolParam(
      this, "emit_unpaired_legs", true,
      "Emite tambem canelas isoladas (com maior incerteza) para manter deteccao sob auto-oclusao lateral de uma perna.");
    cfg.paired_pos_std = declareDoubleParam(
      this, "paired_pos_std", 0.06,
      "Desvio-padrao base de posicao (m) atribuido a um par de pernas validado.",
      0.01, 0.50);
    cfg.unpaired_pos_std = declareDoubleParam(
      this, "unpaired_pos_std", 0.12,
      "Desvio-padrao base de posicao (m) atribuido a uma unica perna nao pareada.",
      0.02, 0.80);
    cfg.ego_motion_sync_tolerance_s = declareDoubleParam(
      this, "ego_motion_sync_tolerance_s", 0.035,
      "Incerteza residual de sincronismo scan-TF tau_sync (s) usada na inflacao tangencial r * |omega_robo| * tau_sync.",
      0.0, 0.25);

    pipeline_.setConfig(cfg);
    if (cfg.classifier_method == ClassifierMethod::kCnn1dOnnx && !pipeline_.hasLoadedOnnxModel()) {
      RCLCPP_WARN(
        this->get_logger(),
        "classifier_method='cnn_1d_onnx' selected but model '%s' was not loaded; fallback_to_geometric=%d",
        cfg.cnn_onnx_model_path.c_str(), cfg.cnn_fallback_to_geometric);
    }

    param_cb_handle_ = this->add_on_set_parameters_callback(
      std::bind(&LidarLegDetectorNode::onParametersChanged, this, std::placeholders::_1));

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
    auto timer_interface = std::make_shared<tf2_ros::CreateTimerROS>(
      this->get_node_base_interface(), this->get_node_timers_interface());
    tf_buffer_->setCreateTimerInterface(timer_interface);
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      odom_topic_, rclcpp::SensorDataQoS(),
      [this](const nav_msgs::msg::Odometry::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(odom_mutex_);
        const double vx = msg->twist.twist.linear.x;
        const double vy = msg->twist.twist.linear.y;
        const double wz = msg->twist.twist.angular.z;
        if (std::isfinite(vx) && std::isfinite(vy)) {
          robot_linear_speed_ = std::hypot(vx, vy);
        }
        if (std::isfinite(wz)) {
          robot_angular_speed_ = std::abs(wz);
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

    det_pub_ = this->create_publisher<people_msgs::msg::PositionMeasurementArray>(output_topic_, 10);
    marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
      "/social_perception/lidar_markers", 5);
    diag_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 5);

    tf_scan_filter_ = std::make_unique<tf2_ros::MessageFilter<sensor_msgs::msg::LaserScan>>(
      *tf_buffer_, target_frame_, 15,
      this->get_node_logging_interface(), this->get_node_clock_interface(),
      std::chrono::milliseconds(250));
    tf_scan_filter_->registerCallback(
      std::bind(&LidarLegDetectorNode::onSynchronizedScan, this, std::placeholders::_1));
    raw_scan_sub_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      scan_topic_, rclcpp::SensorDataQoS(),
      std::bind(&LidarLegDetectorNode::onRawScan, this, std::placeholders::_1));

    RCLCPP_INFO(
      this->get_logger(),
      "LidarLegDetectorNode ready (scan='%s', laser_geometry deskewing ON, seg='%s', cls='%s')",
      scan_topic_.c_str(), seg_str.c_str(), cls_str.c_str());
  }

private:
  static ClassifierMethod parseClassifierMethod(const std::string & cls_str)
  {
    if (cls_str == "cnn_1d_onnx") {
      return ClassifierMethod::kCnn1dOnnx;
    }
    if (cls_str == "naive_cluster") {
      return ClassifierMethod::kNaiveCluster;
    }
    return ClassifierMethod::kGeometricTaubin;
  }

  rcl_interfaces::msg::SetParametersResult onParametersChanged(
    const std::vector<rclcpp::Parameter> & params)
  {
    rcl_interfaces::msg::SetParametersResult res;
    res.successful = true;

    std::lock_guard<std::mutex> lock(config_mutex_);
    LidarPipelineConfig cfg = pipeline_.getConfig();

    for (const auto & p : params) {
      const auto & name = p.get_name();
      if (name == "publish_debug_markers") {
        publish_debug_markers_ = p.as_bool();
      } else if (name == "min_range") {
        cfg.min_range = p.as_double();
      } else if (name == "max_range") {
        cfg.max_range = p.as_double();
      } else if (name == "use_static_map_filter") {
        cfg.use_static_map_filter = p.as_bool();
      } else if (name == "map_inflation_radius") {
        cfg.map_inflation_radius = p.as_double();
      } else if (name == "segmentation_method") {
        cfg.segmentation_method = (p.as_string() == "euclidean")
                                    ? SegmentationMethod::kEuclidean
                                    : SegmentationMethod::kJumpIepf;
      } else if (name == "jump_dist_c0") {
        cfg.jump_dist_c0 = p.as_double();
      } else if (name == "jump_dist_c1") {
        cfg.jump_dist_c1 = p.as_double();
      } else if (name == "euclidean_cluster_dist") {
        cfg.euclidean_cluster_dist = p.as_double();
      } else if (name == "iepf_split_threshold") {
        cfg.iepf_split_threshold = p.as_double();
      } else if (name == "wall_line_min_length") {
        cfg.wall_line_min_length = p.as_double();
      } else if (name == "wall_line_max_residual") {
        cfg.wall_line_max_residual = p.as_double();
      } else if (name == "reject_wall_corner_stubs") {
        cfg.reject_wall_corner_stubs = p.as_bool();
      } else if (name == "wall_corner_index_margin") {
        cfg.wall_corner_index_margin = static_cast<int>(p.as_int());
      } else if (name == "wall_corner_dist_margin") {
        cfg.wall_corner_dist_margin = p.as_double();
      } else if (name == "min_cluster_points") {
        cfg.min_cluster_points = static_cast<int>(p.as_int());
      } else if (name == "max_cluster_points") {
        cfg.max_cluster_points = static_cast<int>(p.as_int());
      } else if (name == "classifier_method") {
        cfg.classifier_method = parseClassifierMethod(p.as_string());
      } else if (name == "min_leg_width") {
        cfg.min_leg_width = p.as_double();
      } else if (name == "max_leg_width") {
        cfg.max_leg_width = p.as_double();
      } else if (name == "min_circle_radius") {
        cfg.min_circle_radius = p.as_double();
      } else if (name == "max_circle_radius") {
        cfg.max_circle_radius = p.as_double();
      } else if (name == "max_circle_rmse") {
        cfg.max_circle_rmse = p.as_double();
      } else if (name == "min_leg_confidence") {
        cfg.min_leg_confidence = p.as_double();
      } else if (name == "allow_sim_cylinder_clusters") {
        cfg.allow_sim_cylinder_clusters = p.as_bool();
      } else if (name == "sim_cylinder_max_width") {
        cfg.sim_cylinder_max_width = p.as_double();
      } else if (name == "sim_cylinder_max_radius") {
        cfg.sim_cylinder_max_radius = p.as_double();
      } else if (name == "cnn_onnx_model_path") {
        cfg.cnn_onnx_model_path = p.as_string();
      } else if (name == "cnn_window_size") {
        cfg.cnn_window_size = static_cast<int>(p.as_int());
      } else if (name == "cnn_fallback_to_geometric") {
        cfg.cnn_fallback_to_geometric = p.as_bool();
      } else if (name == "enable_leg_pairing") {
        cfg.enable_leg_pairing = p.as_bool();
      } else if (name == "min_leg_pair_dist") {
        cfg.min_leg_pair_dist = p.as_double();
      } else if (name == "max_leg_pair_dist") {
        cfg.max_leg_pair_dist = p.as_double();
      } else if (name == "emit_unpaired_legs") {
        cfg.emit_unpaired_legs = p.as_bool();
      } else if (name == "paired_pos_std") {
        cfg.paired_pos_std = p.as_double();
      } else if (name == "unpaired_pos_std") {
        cfg.unpaired_pos_std = p.as_double();
      } else if (name == "ego_motion_sync_tolerance_s") {
        cfg.ego_motion_sync_tolerance_s = p.as_double();
      }
    }

    pipeline_.setConfig(cfg);
    return res;
  }

  static double computeScanDuration(const sensor_msgs::msg::LaserScan & scan)
  {
    if (scan.ranges.size() <= 1 || !std::isfinite(scan.time_increment) ||
        scan.time_increment <= 0.0f)
    {
      return 0.0;
    }
    return static_cast<double>(scan.ranges.size() - 1) * static_cast<double>(scan.time_increment);
  }

  void onRawScan(const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan)
  {
    if (!filter_tolerance_initialized_ && scan->ranges.size() > 1) {
      const double scan_duration = std::min(0.5, computeScanDuration(*scan));
      if (scan_duration > 1e-4) {
        const double tol_s = scan_duration + 0.015;
        tf_scan_filter_->setTolerance(rclcpp::Duration::from_seconds(tol_s));
        RCLCPP_INFO(
          this->get_logger(),
          "Configured TF scan filter tolerance to %.1f ms for intra-scan deskewing "
          "(scan_duration=%.1f ms)",
          tol_s * 1000.0, scan_duration * 1000.0);
      }
      filter_tolerance_initialized_ = true;
    }
    tf_scan_filter_->add(scan);
  }

  bool lookupMapFromTarget(
    const std::string & map_frame,
    const rclcpp::Time & stamp,
    Eigen::Isometry2d & out_iso)
  {
    if (map_frame == target_frame_) {
      out_iso = Eigen::Isometry2d::Identity();
      return true;
    }
    std::string tf_err;
    if (!tf_buffer_->canTransform(
          map_frame, target_frame_, tf2::TimePointZero, tf2::Duration::zero(), &tf_err))
    {
      return false;
    }
    try {
      geometry_msgs::msg::TransformStamped tf_msg;
      if (tf_buffer_->canTransform(
            map_frame, target_frame_, stamp, rclcpp::Duration::from_nanoseconds(0), &tf_err))
      {
        tf_msg = tf_buffer_->lookupTransform(map_frame, target_frame_, stamp);
      } else {
        tf_msg = tf_buffer_->lookupTransform(map_frame, target_frame_, tf2::TimePointZero);
      }
      const double yaw = tf2::getYaw(tf_msg.transform.rotation);
      out_iso = Eigen::Isometry2d::Identity();
      out_iso.translate(Eigen::Vector2d(
        tf_msg.transform.translation.x, tf_msg.transform.translation.y));
      out_iso.rotate(Eigen::Rotation2Dd(yaw));
      return out_iso.matrix().allFinite();
    } catch (const tf2::TransformException &) {
      return false;
    }
  }

  void onSynchronizedScan(const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan)
  {
    const auto t0 = std::chrono::steady_clock::now();
    const rclcpp::Time scan_stamp(scan->header.stamp);
    const double scan_duration = computeScanDuration(*scan);
    const rclcpp::Time end_stamp = scan_stamp + rclcpp::Duration::from_seconds(scan_duration);

    LidarPipelineConfig cfg_snapshot;
    bool pub_markers = true;
    {
      std::lock_guard<std::mutex> lock(config_mutex_);
      cfg_snapshot = pipeline_.getConfig();
      pub_markers = publish_debug_markers_;
    }

    sensor_msgs::msg::PointCloud2 deskewed_cloud;
    Eigen::Vector2d sensor_origin_target = Eigen::Vector2d::Zero();
    try {
      const int channels =
        laser_geometry::channel_option::Index | laser_geometry::channel_option::Distance;

      const bool start_ready =
        tf_buffer_->canTransform(target_frame_, scan->header.frame_id, scan_stamp);
      const bool end_ready =
        (scan_duration <= 0.0) ||
        tf_buffer_->canTransform(target_frame_, scan->header.frame_id, end_stamp);

      if (start_ready && end_ready) {
        const auto tf_sensor =
          tf_buffer_->lookupTransform(target_frame_, scan->header.frame_id, scan_stamp);
        sensor_origin_target = Eigen::Vector2d(
          tf_sensor.transform.translation.x, tf_sensor.transform.translation.y);
        projector_.transformLaserScanToPointCloud(
          target_frame_, *scan, deskewed_cloud, *tf_buffer_, cfg_snapshot.max_range, channels);
      } else {
        const auto tf_latest =
          tf_buffer_->lookupTransform(target_frame_, scan->header.frame_id, tf2::TimePointZero);
        const rclcpp::Time latest_stamp(tf_latest.header.stamp);
        sensor_msgs::msg::LaserScan adjusted_scan = *scan;

        if (scan_duration > 0.0 && latest_stamp.nanoseconds() > 0) {
          const rclcpp::Time shifted_start =
            latest_stamp - rclcpp::Duration::from_seconds(scan_duration);
          if (tf_buffer_->canTransform(target_frame_, scan->header.frame_id, shifted_start)) {
            adjusted_scan.header.stamp = static_cast<builtin_interfaces::msg::Time>(shifted_start);
            const auto tf_sensor =
              tf_buffer_->lookupTransform(target_frame_, scan->header.frame_id, shifted_start);
            sensor_origin_target = Eigen::Vector2d(
              tf_sensor.transform.translation.x, tf_sensor.transform.translation.y);
          } else {
            adjusted_scan.header.stamp = tf_latest.header.stamp;
            adjusted_scan.time_increment = 0.0f;
            sensor_origin_target = Eigen::Vector2d(
              tf_latest.transform.translation.x, tf_latest.transform.translation.y);
          }
        } else {
          adjusted_scan.header.stamp = tf_latest.header.stamp;
          adjusted_scan.time_increment = 0.0f;
          sensor_origin_target = Eigen::Vector2d(
            tf_latest.transform.translation.x, tf_latest.transform.translation.y);
        }

        projector_.transformLaserScanToPointCloud(
          target_frame_, adjusted_scan, deskewed_cloud, *tf_buffer_,
          cfg_snapshot.max_range, channels);
      }
    } catch (const tf2::TransformException & ex) {
      RCLCPP_WARN_THROTTLE(
        this->get_logger(), *this->get_clock(), 3000,
        "laser_geometry deskewing failed (%s <- %s): %s",
        target_frame_.c_str(), scan->header.frame_id.c_str(), ex.what());
      return;
    }

    const double r_min = std::max(
      cfg_snapshot.min_range,
      std::isfinite(scan->range_min) ? static_cast<double>(scan->range_min) : 0.0);
    const double r_max = std::min(
      cfg_snapshot.max_range,
      std::isfinite(scan->range_max) ? static_cast<double>(scan->range_max) : cfg_snapshot.max_range);

    std::vector<LaserPoint2D> valid_pts;
    valid_pts.reserve(deskewed_cloud.width * deskewed_cloud.height);

    if (deskewed_cloud.width * deskewed_cloud.height > 0) {
      sensor_msgs::PointCloud2ConstIterator<float> iter_x(deskewed_cloud, "x");
      sensor_msgs::PointCloud2ConstIterator<float> iter_y(deskewed_cloud, "y");
      sensor_msgs::PointCloud2ConstIterator<int32_t> iter_idx(deskewed_cloud, "index");

      for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_idx) {
        const int idx = *iter_idx;
        if (idx < 0 || static_cast<size_t>(idx) >= scan->ranges.size()) {
          continue;
        }
        const double raw_r = static_cast<double>(scan->ranges[static_cast<size_t>(idx)]);
        if (!std::isfinite(raw_r) || raw_r < r_min || raw_r > r_max) {
          continue;
        }
        const double px = static_cast<double>(*iter_x);
        const double py = static_cast<double>(*iter_y);
        if (!std::isfinite(px) || !std::isfinite(py)) {
          continue;
        }
        const double angle =
          scan->angle_min + static_cast<double>(idx) * scan->angle_increment;
        valid_pts.push_back({px, py, raw_r, angle, idx});
      }
    }

    std::vector<OccupancyMapView> maps;
    nav_msgs::msg::OccupancyGrid::SharedPtr map_copy;
    nav_msgs::msg::OccupancyGrid::SharedPtr keepout_copy;
    {
      std::lock_guard<std::mutex> lock(map_mutex_);
      map_copy = static_map_;
      keepout_copy = keepout_map_;
    }

    auto appendMapView =
      [this, &maps, &scan_stamp](const nav_msgs::msg::OccupancyGrid::SharedPtr & grid, int thresh) {
        if (!grid || grid->data.empty()) {
          return;
        }
        Eigen::Isometry2d target_to_map = Eigen::Isometry2d::Identity();
        const std::string mframe = grid->header.frame_id.empty() ? "map" : grid->header.frame_id;
        if (!lookupMapFromTarget(mframe, scan_stamp, target_to_map)) {
          return;
        }
        OccupancyMapView view;
        view.width = static_cast<int>(grid->info.width);
        view.height = static_cast<int>(grid->info.height);
        view.resolution = grid->info.resolution;
        view.origin_x = grid->info.origin.position.x;
        view.origin_y = grid->info.origin.position.y;
        view.target_to_map = target_to_map;
        view.data = &grid->data;
        view.occupancy_threshold = thresh;
        maps.push_back(view);
      };

    appendMapView(map_copy, 50);
    appendMapView(keepout_copy, 1);

    EgoMotionState ego;
    ego.sensor_origin_target = sensor_origin_target;
    {
      std::lock_guard<std::mutex> lock(odom_mutex_);
      ego.linear_speed = robot_linear_speed_;
      ego.angular_speed = robot_angular_speed_;
    }

    std::vector<LegClusterCandidate> debug_clusters;
    std::vector<LidarPersonDetection> detections;
    {
      std::lock_guard<std::mutex> lock(config_mutex_);
      detections = pipeline_.processDeskewedPoints(
        valid_pts,
        scan->ranges,
        scan->angle_min,
        scan->angle_increment,
        maps,
        ego,
        pub_markers ? &debug_clusters : nullptr);
    }

    people_msgs::msg::PositionMeasurementArray out_msg;
    out_msg.header.stamp = scan->header.stamp;
    out_msg.header.frame_id = target_frame_;
    out_msg.people.reserve(detections.size());

    for (size_t i = 0; i < detections.size(); ++i) {
      const auto & d = detections[i];
      people_msgs::msg::PositionMeasurement pm;
      pm.header = out_msg.header;
      pm.name = d.is_paired_legs ? "lidar_leg_pair" : "lidar_single_leg";
      pm.object_id = std::to_string(i);
      pm.pos.x = d.position.x();
      pm.pos.y = d.position.y();
      pm.pos.z = 0.0;
      pm.reliability = d.confidence;
      pm.covariance.fill(0.0);
      pm.covariance[0] = d.covariance(0, 0);
      pm.covariance[1] = d.covariance(0, 1);
      pm.covariance[3] = d.covariance(1, 0);
      pm.covariance[4] = d.covariance(1, 1);
      pm.covariance[8] = 0.10;
      pm.initialization = d.is_paired_legs ? 1 : 0;
      out_msg.people.push_back(pm);
    }

    det_pub_->publish(out_msg);

    if (pub_markers) {
      publishMarkers(out_msg.header, detections);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    publishDiagnostics(ms, detections.size());
  }

  void publishMarkers(
    const std_msgs::msg::Header & header,
    const std::vector<LidarPersonDetection> & detections)
  {
    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker clear;
    clear.header = header;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(clear);

    for (size_t i = 0; i < detections.size(); ++i) {
      const auto & det = detections[i];

      visualization_msgs::msg::Marker m;
      m.header = header;
      m.ns = "lidar_candidates";
      m.id = static_cast<int>(i);
      m.type = visualization_msgs::msg::Marker::CYLINDER;
      m.action = visualization_msgs::msg::Marker::ADD;
      m.pose.position.x = det.position.x();
      m.pose.position.y = det.position.y();
      m.pose.position.z = 0.20;
      m.pose.orientation.w = 1.0;
      m.scale.x = det.is_paired_legs ? 0.30 : 0.16;
      m.scale.y = det.is_paired_legs ? 0.30 : 0.16;
      m.scale.z = 0.40;
      m.color.r = det.is_paired_legs ? 0.1f : 1.0f;
      m.color.g = det.is_paired_legs ? 0.9f : 0.7f;
      m.color.b = 0.2f;
      m.color.a = 0.75f;
      m.lifetime = rclcpp::Duration::from_seconds(0.25);
      ma.markers.push_back(m);

      // 2-sigma covariance ellipse showing anisotropic tangential ego-motion inflation
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(det.covariance);
      if (es.info() == Eigen::Success) {
        const double a = 2.0 * std::sqrt(std::max(1e-5, es.eigenvalues()(1)));
        const double b = 2.0 * std::sqrt(std::max(1e-5, es.eigenvalues()(0)));
        const Eigen::Vector2d v_maj = es.eigenvectors().col(1);
        const double yaw = std::atan2(v_maj.y(), v_maj.x());
        const double cy = std::cos(yaw);
        const double sy = std::sin(yaw);

        visualization_msgs::msg::Marker ell;
        ell.header = header;
        ell.ns = "lidar_cov_ellipses";
        ell.id = static_cast<int>(i);
        ell.type = visualization_msgs::msg::Marker::LINE_STRIP;
        ell.action = visualization_msgs::msg::Marker::ADD;
        ell.pose.orientation.w = 1.0;
        ell.scale.x = 0.02;
        ell.color.r = det.is_paired_legs ? 0.2f : 1.0f;
        ell.color.g = 0.95f;
        ell.color.b = 0.5f;
        ell.color.a = 0.85f;
        ell.lifetime = rclcpp::Duration::from_seconds(0.25);
        constexpr int kPts = 20;
        ell.points.reserve(kPts + 1);
        for (int k = 0; k <= kPts; ++k) {
          const double th = (2.0 * M_PI * static_cast<double>(k)) / static_cast<double>(kPts);
          const double lx = a * std::cos(th);
          const double ly = b * std::sin(th);
          geometry_msgs::msg::Point pt;
          pt.x = det.position.x() + cy * lx - sy * ly;
          pt.y = det.position.y() + sy * lx + cy * ly;
          pt.z = 0.03;
          ell.points.push_back(pt);
        }
        ma.markers.push_back(ell);
      }

      visualization_msgs::msg::Marker txt;
      txt.header = header;
      txt.ns = "lidar_labels";
      txt.id = static_cast<int>(i);
      txt.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
      txt.action = visualization_msgs::msg::Marker::ADD;
      txt.pose.position.x = det.position.x();
      txt.pose.position.y = det.position.y();
      txt.pose.position.z = 0.52;
      txt.pose.orientation.w = 1.0;
      txt.scale.z = 0.14;
      txt.color.r = 1.0f;
      txt.color.g = 1.0f;
      txt.color.b = 1.0f;
      txt.color.a = 0.95f;
      char buf[64];
      std::snprintf(
        buf, sizeof(buf), "%s c=%.2f",
        det.is_paired_legs ? "PAIR" : "LEG", det.confidence);
      txt.text = buf;
      txt.lifetime = rclcpp::Duration::from_seconds(0.25);
      ma.markers.push_back(txt);
    }
    marker_pub_->publish(ma);
  }

  void publishDiagnostics(double compute_ms, size_t count)
  {
    diagnostic_msgs::msg::DiagnosticArray arr;
    arr.header.stamp = this->now();
    diagnostic_msgs::msg::DiagnosticStatus st;
    st.name = "social_perception: lidar_leg_detector";
    st.level = (compute_ms < 25.0)
                 ? diagnostic_msgs::msg::DiagnosticStatus::OK
                 : diagnostic_msgs::msg::DiagnosticStatus::WARN;
    st.message = "2D LiDAR deskewed leg detection pipeline";
    diagnostic_msgs::msg::KeyValue kv1, kv2;
    kv1.key = "process_time_ms";
    kv1.value = std::to_string(compute_ms);
    kv2.key = "num_detections";
    kv2.value = std::to_string(count);
    st.values = {kv1, kv2};
    arr.status.push_back(st);
    diag_pub_->publish(arr);
  }

  std::string scan_topic_;
  std::string odom_topic_;
  std::string target_frame_;
  std::string map_topic_;
  std::string keepout_topic_;
  std::string output_topic_;

  std::mutex config_mutex_;
  bool publish_debug_markers_ = true;
  LidarDetectionPipeline pipeline_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_cb_handle_;

  laser_geometry::LaserProjection projector_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  std::mutex odom_mutex_;
  double robot_linear_speed_ = 0.0;
  double robot_angular_speed_ = 0.0;

  std::mutex map_mutex_;
  nav_msgs::msg::OccupancyGrid::SharedPtr static_map_;
  nav_msgs::msg::OccupancyGrid::SharedPtr keepout_map_;

  bool filter_tolerance_initialized_ = false;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr raw_scan_sub_;
  std::unique_ptr<tf2_ros::MessageFilter<sensor_msgs::msg::LaserScan>> tf_scan_filter_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr map_sub_;
  rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr keepout_sub_;
  rclcpp::Publisher<people_msgs::msg::PositionMeasurementArray>::SharedPtr det_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
};

}  // namespace social_perception

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<social_perception::LidarLegDetectorNode>());
  rclcpp::shutdown();
  return 0;
}
