#ifndef SOCIAL_PERCEPTION__YOLO_BODY_DETECTOR_HPP_
#define SOCIAL_PERCEPTION__YOLO_BODY_DETECTOR_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "opencv2/core.hpp"

namespace social_perception
{

struct CameraIntrinsics
{
  double fx = 554.0;
  double fy = 554.0;
  double cx = 320.0;
  double cy = 240.0;
  int width = 640;
  int height = 480;

  bool isValid() const noexcept
  {
    return std::isfinite(fx) && std::isfinite(fy) && fx > 1.0 && fy > 1.0 &&
           width > 0 && height > 0;
  }
};

struct BodyDetection2D
{
  std::string body_id;          // Persistent 5-char REP-155 ID (e.g. "b0001")
  cv::Rect2f bbox_px;           // Bounding box in original image pixels
  cv::Rect2f roi_normalized;    // Normalized [0, 1] ROI for hri_msgs/NormalizedRegionOfInterest2D
  float confidence = 0.0f;
  std::optional<Eigen::Vector3d> position_target;  // 3D floor position in target frame (e.g. odom)
  double bearing_rad = 0.0;             // Horizontal bearing in target frame (roll/pitch immune)
  double angular_half_width_rad = 0.08; // Half angular width of 2D bbox in target frame (rad)
  double estimated_range = 0.0;         // Estimated horizontal distance (m)
  bool used_height_fallback = false;
};

struct YoloBodyDetectorConfig
{
  std::string onnx_model_path = "";
  int input_width = 320;
  int input_height = 320;
  int ort_num_threads = 4;
  float conf_threshold = 0.40f;
  float nms_threshold = 0.45f;
  int person_class_id = 0;

  // 3D Ground-plane / Height-prior localization
  bool use_ground_plane_projection = false;
  double nominal_person_height_m = 1.68;
  double max_detection_range_m = 10.0;
  int bottom_border_margin_px = 12;

  // Lightweight 2D IoU ID tracker for REP-155 body_<id> consistency
  float iou_match_threshold = 0.25f;
  int max_missed_frames = 5;
};

class YoloBodyDetector
{
public:
  explicit YoloBodyDetector(const YoloBodyDetectorConfig & config = YoloBodyDetectorConfig{});
  ~YoloBodyDetector();

  YoloBodyDetector(const YoloBodyDetector &) = delete;
  YoloBodyDetector & operator=(const YoloBodyDetector &) = delete;

  void setConfig(const YoloBodyDetectorConfig & config);
  const YoloBodyDetectorConfig & getConfig() const noexcept { return config_; }

  bool loadModel(const std::string & model_path);
  bool isModelLoaded() const noexcept { return model_loaded_; }
  const std::string & getLastError() const noexcept { return last_error_; }
  int getModelInputWidth() const noexcept;
  int getModelInputHeight() const noexcept;

  /**
   * @brief Pure tensor post-processing (supports YOLOv8 [1, 84, N] and YOLOv5 [1, N, 85] layouts).
   * Exposed publicly so automated unit tests can verify decoding, scaling, and NMS without image/ONNX files.
   */
  static std::vector<BodyDetection2D> decodeYoloOutput(
    const cv::Mat & raw_output,
    int orig_width,
    int orig_height,
    float letterbox_scale,
    float pad_x,
    float pad_y,
    float conf_threshold,
    float nms_threshold,
    int person_class_id = 0);

  /**
   * @brief Estimate 3D ground position of a 2D person bounding box using optical-to-target transform
   * (where target frame has floor at z = ground_z) + apparent bbox height fallback when feet are cropped.
   */
  static bool estimate3DGroundPosition(
    BodyDetection2D & det,
    const CameraIntrinsics & K,
    const Eigen::Isometry3d & optical_to_target,
    double ground_z = 0.0,
    double nominal_height_m = 1.68,
    double max_range_m = 10.0,
    int bottom_margin_px = 12,
    bool use_ground_plane = false) noexcept;

  /**
   * @brief Assign stable REP-155 5-character IDs ("b0001", ...) across frames via 2D IoU matching.
   */
  void assignPersistentBodyIds(std::vector<BodyDetection2D> & detections);

  /**
   * @brief Full CPU inference + 3D projection + REP-155 ID assignment on a BGR image.
   */
  std::vector<BodyDetection2D> detect(
    const cv::Mat & bgr_image,
    const CameraIntrinsics & intrinsics,
    const Eigen::Isometry3d & optical_to_target,
    double ground_z = 0.0);

private:
  struct ActiveBoxTrack
  {
    std::string id;
    cv::Rect2f bbox;
    int missed_frames = 0;
  };

  static float computeIoU(const cv::Rect2f & a, const cv::Rect2f & b) noexcept;
  std::string allocateNewBodyId();

  struct OrtImpl;

  YoloBodyDetectorConfig config_;
  std::unique_ptr<OrtImpl> ort_;
  bool model_loaded_ = false;
  std::string last_error_;
  std::vector<ActiveBoxTrack> box_tracks_;
  uint32_t next_id_counter_ = 1;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__YOLO_BODY_DETECTOR_HPP_

