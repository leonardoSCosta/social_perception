#include "social_perception/yolo_body_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>

#include "onnxruntime_cxx_api.h"
#include "opencv2/dnn.hpp"
#include "opencv2/imgproc.hpp"
#include "social_perception/math_utils.hpp"

namespace social_perception
{

struct YoloBodyDetector::OrtImpl
{
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "social_perception_yolo"};
  std::unique_ptr<Ort::Session> session;
  Ort::MemoryInfo memory_info{
    Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
  std::string input_name;
  std::string output_name;
  int model_input_width = 0;
  int model_input_height = 0;
};

YoloBodyDetector::YoloBodyDetector(const YoloBodyDetectorConfig & config)
: config_(config), ort_(std::make_unique<OrtImpl>())
{
  if (!config_.onnx_model_path.empty()) {
    loadModel(config_.onnx_model_path);
  }
}

YoloBodyDetector::~YoloBodyDetector() = default;

int YoloBodyDetector::getModelInputWidth() const noexcept
{
  return (ort_ && ort_->model_input_width > 0) ? ort_->model_input_width : config_.input_width;
}

int YoloBodyDetector::getModelInputHeight() const noexcept
{
  return (ort_ && ort_->model_input_height > 0) ? ort_->model_input_height : config_.input_height;
}

void YoloBodyDetector::setConfig(const YoloBodyDetectorConfig & config)
{
  const bool path_changed = (config.onnx_model_path != config_.onnx_model_path);
  const bool threads_changed = (config.ort_num_threads != config_.ort_num_threads);
  const bool reload =
    !config.onnx_model_path.empty() && (path_changed || threads_changed || !model_loaded_);
  config_ = config;
  if (config_.onnx_model_path.empty()) {
    model_loaded_ = false;
    last_error_.clear();
    if (ort_) {
      ort_->session.reset();
      ort_->model_input_width = 0;
      ort_->model_input_height = 0;
    }
    return;
  }
  if (reload) {
    loadModel(config_.onnx_model_path);
  }
}

bool YoloBodyDetector::loadModel(const std::string & model_path)
{
  model_loaded_ = false;
  last_error_.clear();
  if (!ort_) {
    ort_ = std::make_unique<OrtImpl>();
  }
  ort_->session.reset();
  ort_->input_name.clear();
  ort_->output_name.clear();
  ort_->model_input_width = 0;
  ort_->model_input_height = 0;

  if (model_path.empty()) {
    last_error_ = "Empty ONNX model path";
    return false;
  }
  if (!std::filesystem::exists(model_path)) {
    last_error_ = "ONNX model file does not exist: " + model_path;
    return false;
  }

  try {
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(std::clamp(config_.ort_num_threads, 1, 16));
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    ort_->session = std::make_unique<Ort::Session>(
      ort_->env, model_path.c_str(), session_options);

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr = ort_->session->GetInputNameAllocated(0, allocator);
    auto output_name_ptr = ort_->session->GetOutputNameAllocated(0, allocator);
    ort_->input_name = input_name_ptr.get();
    ort_->output_name = output_name_ptr.get();

    // Detect static NCHW input dimensions (e.g. [1, 3, 320, 320]) when exported with dynamic=False
    const auto input_shape =
      ort_->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape.size() == 4 && input_shape[2] > 0 && input_shape[3] > 0) {
      ort_->model_input_height = static_cast<int>(input_shape[2]);
      ort_->model_input_width = static_cast<int>(input_shape[3]);
    }

    model_loaded_ = true;
  } catch (const Ort::Exception & ex) {
    last_error_ = std::string("ONNX Runtime load error: ") + ex.what();
    ort_->session.reset();
    model_loaded_ = false;
  } catch (const std::exception & ex) {
    last_error_ = std::string("Model load error: ") + ex.what();
    ort_->session.reset();
    model_loaded_ = false;
  }
  return model_loaded_;
}

std::vector<BodyDetection2D> YoloBodyDetector::decodeYoloOutput(
  const cv::Mat & raw_output,
  int orig_width,
  int orig_height,
  float letterbox_scale,
  float pad_x,
  float pad_y,
  float conf_threshold,
  float nms_threshold,
  int person_class_id)
{
  std::vector<BodyDetection2D> results;
  if (raw_output.empty() || orig_width <= 0 || orig_height <= 0 ||
      !std::isfinite(letterbox_scale) || letterbox_scale <= 1e-6f)
  {
    return results;
  }

  cv::Mat mat2d;
  bool is_yolov8_layout = false;  // YOLOv8: [1, 84, N] -> channels < anchors; YOLOv5: [1, N, 85]

  if (raw_output.dims == 3) {
    const int d1 = raw_output.size[1];
    const int d2 = raw_output.size[2];
    cv::Mat cont = raw_output.isContinuous() ? raw_output : raw_output.clone();
    const bool channels_first_v8 =
      (d1 == 84 && d2 != 85) || (d1 < d2 && d1 >= 5 && d2 != 85);
    if (channels_first_v8) {
      // [1, C, N] -> transpose to [N, C]
      cv::Mat reshaped(d1, d2, CV_32F, cont.data);
      cv::transpose(reshaped, mat2d);
      is_yolov8_layout = true;
    } else if (d2 >= 5) {
      // [1, N, C]
      mat2d = cv::Mat(d1, d2, CV_32F, cont.data).clone();
      is_yolov8_layout = (d2 == 84);
    } else {
      return results;
    }
  } else if (raw_output.dims == 2) {
    mat2d = raw_output;
    is_yolov8_layout = (mat2d.cols == 84);
  } else {
    return results;
  }

  std::vector<cv::Rect> boxes_int;
  std::vector<cv::Rect2f> boxes_float;
  std::vector<float> scores;

  const int rows = mat2d.rows;
  const int cols = mat2d.cols;

  for (int r = 0; r < rows; ++r) {
    const float * row_ptr = mat2d.ptr<float>(r);
    float score = 0.0f;

    if (is_yolov8_layout) {
      const int cls_col = 4 + person_class_id;
      if (cls_col >= cols) {
        continue;
      }
      score = row_ptr[cls_col];
    } else {
      const float obj_conf = row_ptr[4];
      const int cls_col = 5 + person_class_id;
      if (cls_col >= cols) {
        continue;
      }
      score = obj_conf * row_ptr[cls_col];
    }

    if (!std::isfinite(score) || score < conf_threshold) {
      continue;
    }

    const float cx = (row_ptr[0] - pad_x) / letterbox_scale;
    const float cy = (row_ptr[1] - pad_y) / letterbox_scale;
    const float w = row_ptr[2] / letterbox_scale;
    const float h = row_ptr[3] / letterbox_scale;

    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h) ||
        w <= 2.0f || h <= 2.0f)
    {
      continue;
    }

    const float x0 = std::clamp(cx - 0.5f * w, 0.0f, static_cast<float>(orig_width - 1));
    const float y0 = std::clamp(cy - 0.5f * h, 0.0f, static_cast<float>(orig_height - 1));
    const float x1 = std::clamp(cx + 0.5f * w, x0 + 1.0f, static_cast<float>(orig_width));
    const float y1 = std::clamp(cy + 0.5f * h, y0 + 1.0f, static_cast<float>(orig_height));

    cv::Rect2f rect_f(x0, y0, x1 - x0, y1 - y0);
    boxes_float.push_back(rect_f);
    boxes_int.emplace_back(
      static_cast<int>(std::round(rect_f.x)),
      static_cast<int>(std::round(rect_f.y)),
      std::max(1, static_cast<int>(std::round(rect_f.width))),
      std::max(1, static_cast<int>(std::round(rect_f.height))));
    scores.push_back(score);
  }

  std::vector<int> keep_indices;
  cv::dnn::NMSBoxes(boxes_int, scores, conf_threshold, nms_threshold, keep_indices);

  results.reserve(keep_indices.size());
  const float inv_w = 1.0f / static_cast<float>(orig_width);
  const float inv_h = 1.0f / static_cast<float>(orig_height);

  for (int idx : keep_indices) {
    BodyDetection2D det;
    det.bbox_px = boxes_float[static_cast<size_t>(idx)];
    det.roi_normalized = cv::Rect2f(
      std::clamp(det.bbox_px.x * inv_w, 0.0f, 1.0f),
      std::clamp(det.bbox_px.y * inv_h, 0.0f, 1.0f),
      std::clamp(det.bbox_px.width * inv_w, 0.0f, 1.0f),
      std::clamp(det.bbox_px.height * inv_h, 0.0f, 1.0f));
    det.confidence = scores[static_cast<size_t>(idx)];
    results.push_back(det);
  }

  return results;
}

bool YoloBodyDetector::estimate3DGroundPosition(
  BodyDetection2D & det,
  const CameraIntrinsics & K,
  const Eigen::Isometry3d & optical_to_target,
  double ground_z,
  double nominal_height_m,
  double max_range_m,
  int bottom_margin_px,
  bool use_ground_plane) noexcept
{
  if (!K.isValid() || !optical_to_target.matrix().allFinite() || det.bbox_px.height <= 1.0f) {
    return false;
  }

  const double u_left = det.bbox_px.x;
  const double u_right = det.bbox_px.x + det.bbox_px.width;
  const double u_center = 0.5 * (u_left + u_right);
  const double v_bottom = det.bbox_px.y + det.bbox_px.height;

  const Eigen::Vector3d cam_origin = optical_to_target.translation();

  // Horizontal optical rays at v = K.cy (y_opt = 0): immune to camera roll and v_bottom jitter.
  const Eigen::Vector3d ray_center_horiz_target =
    optical_to_target.linear() * Eigen::Vector3d((u_center - K.cx) / K.fx, 0.0, 1.0);
  if (!ray_center_horiz_target.allFinite() ||
      std::hypot(ray_center_horiz_target.x(), ray_center_horiz_target.y()) < 1e-4)
  {
    return false;
  }
  const double horiz_bearing = std::atan2(ray_center_horiz_target.y(), ray_center_horiz_target.x());

  const Eigen::Vector3d ray_left_target =
    optical_to_target.linear() * Eigen::Vector3d((u_left - K.cx) / K.fx, 0.0, 1.0);
  const Eigen::Vector3d ray_right_target =
    optical_to_target.linear() * Eigen::Vector3d((u_right - K.cx) / K.fx, 0.0, 1.0);
  double half_angle = 0.08;
  if (ray_left_target.allFinite() && ray_right_target.allFinite() &&
      std::hypot(ray_left_target.x(), ray_left_target.y()) > 1e-4 &&
      std::hypot(ray_right_target.x(), ray_right_target.y()) > 1e-4)
  {
    const double b_left = std::atan2(ray_left_target.y(), ray_left_target.x());
    const double b_right = std::atan2(ray_right_target.y(), ray_right_target.x());
    half_angle = std::clamp(0.5 * std::abs(shortestAngularDistance(b_left, b_right)), 0.03, 0.45);
  }

  det.bearing_rad = horiz_bearing;
  det.angular_half_width_rad = half_angle;

  const bool feet_cropped = (v_bottom >= static_cast<double>(K.height - bottom_margin_px));

  if (use_ground_plane && !feet_cropped) {
    const Eigen::Vector3d ray_bottom_opt(
      (u_center - K.cx) / K.fx,
      (v_bottom - K.cy) / K.fy,
      1.0);
    const Eigen::Vector3d ray_bottom_target = optical_to_target.linear() * ray_bottom_opt;
    auto hit = intersectRayWithGroundPlane(cam_origin, ray_bottom_target, ground_z, max_range_m);
    if (hit.has_value()) {
      const Eigen::Vector2d rel(hit->x() - cam_origin.x(), hit->y() - cam_origin.y());
      const double dist = rel.norm();
      if (std::isfinite(dist) && dist > 0.05 && dist <= max_range_m) {
        det.estimated_range = dist;
        det.position_target = Eigen::Vector3d(
          cam_origin.x() + dist * std::cos(horiz_bearing),
          cam_origin.y() + dist * std::sin(horiz_bearing),
          ground_z);
        det.used_height_fallback = false;
        return true;
      }
    }
  }

  // Primary (default) / Fallback: apparent height depth prior projected along clean horizontal bearing
  const double z_depth =
    (K.fy * std::max(0.5, nominal_height_m)) / std::max(8.0, static_cast<double>(det.bbox_px.height));
  if (!std::isfinite(z_depth) || z_depth <= 0.15 || z_depth > max_range_m) {
    return false;
  }

  const double u_norm = (u_center - K.cx) / K.fx;
  const double dist = z_depth * std::hypot(1.0, u_norm);
  if (!std::isfinite(dist) || dist <= 0.05 || dist > max_range_m) {
    return false;
  }

  det.position_target = Eigen::Vector3d(
    cam_origin.x() + dist * std::cos(horiz_bearing),
    cam_origin.y() + dist * std::sin(horiz_bearing),
    ground_z);
  det.estimated_range = dist;
  det.used_height_fallback = true;
  return true;
}

float YoloBodyDetector::computeIoU(const cv::Rect2f & a, const cv::Rect2f & b) noexcept
{
  const float inter_x0 = std::max(a.x, b.x);
  const float inter_y0 = std::max(a.y, b.y);
  const float inter_x1 = std::min(a.x + a.width, b.x + b.width);
  const float inter_y1 = std::min(a.y + a.height, b.y + b.height);
  const float iw = std::max(0.0f, inter_x1 - inter_x0);
  const float ih = std::max(0.0f, inter_y1 - inter_y0);
  const float inter_area = iw * ih;
  const float union_area = a.area() + b.area() - inter_area;
  if (union_area <= 1e-6f) {
    return 0.0f;
  }
  return inter_area / union_area;
}

std::string YoloBodyDetector::allocateNewBodyId()
{
  char buf[16];
  std::snprintf(buf, sizeof(buf), "b%04u", next_id_counter_ % 10000u);
  ++next_id_counter_;
  return std::string(buf);
}

void YoloBodyDetector::assignPersistentBodyIds(std::vector<BodyDetection2D> & detections)
{
  for (auto & t : box_tracks_) {
    ++t.missed_frames;
  }

  const size_t prev_tracks_count = box_tracks_.size();
  std::vector<bool> track_used(prev_tracks_count, false);
  for (auto & det : detections) {
    float best_iou = config_.iou_match_threshold;
    int best_idx = -1;
    for (size_t i = 0; i < prev_tracks_count; ++i) {
      if (track_used[i]) {
        continue;
      }
      const float iou = computeIoU(det.bbox_px, box_tracks_[i].bbox);
      if (iou >= best_iou) {
        best_iou = iou;
        best_idx = static_cast<int>(i);
      }
    }

    if (best_idx >= 0) {
      auto & trk = box_tracks_[static_cast<size_t>(best_idx)];
      track_used[static_cast<size_t>(best_idx)] = true;
      trk.bbox = det.bbox_px;
      trk.missed_frames = 0;
      det.body_id = trk.id;
    } else {
      det.body_id = allocateNewBodyId();
      box_tracks_.push_back({det.body_id, det.bbox_px, 0});
    }
  }

  box_tracks_.erase(
    std::remove_if(
      box_tracks_.begin(), box_tracks_.end(),
      [this](const ActiveBoxTrack & t) { return t.missed_frames > config_.max_missed_frames; }),
    box_tracks_.end());
}

std::vector<BodyDetection2D> YoloBodyDetector::detect(
  const cv::Mat & bgr_image,
  const CameraIntrinsics & intrinsics,
  const Eigen::Isometry3d & optical_to_target,
  double ground_z)
{
  last_error_.clear();
  if (!model_loaded_ || !ort_ || !ort_->session || bgr_image.empty()) {
    return {};
  }

  const int in_w = std::max(64, getModelInputWidth());
  const int in_h = std::max(64, getModelInputHeight());
  const float scale = std::min(
    static_cast<float>(in_w) / static_cast<float>(bgr_image.cols),
    static_cast<float>(in_h) / static_cast<float>(bgr_image.rows));
  const int resized_w = std::max(1, static_cast<int>(std::round(bgr_image.cols * scale)));
  const int resized_h = std::max(1, static_cast<int>(std::round(bgr_image.rows * scale)));
  const int pad_x = (in_w - resized_w) / 2;
  const int pad_y = (in_h - resized_h) / 2;

  cv::Mat resized;
  cv::resize(bgr_image, resized, cv::Size(resized_w, resized_h), 0, 0, cv::INTER_LINEAR);

  cv::Mat letterbox;
  cv::copyMakeBorder(
    resized, letterbox,
    pad_y, in_h - resized_h - pad_y,
    pad_x, in_w - resized_w - pad_x,
    cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

  cv::Mat blob = cv::dnn::blobFromImage(
    letterbox, 1.0 / 255.0, cv::Size(in_w, in_h), cv::Scalar(), true, false, CV_32F);
  if (!blob.isContinuous()) {
    blob = blob.clone();
  }

  const std::array<int64_t, 4> input_shape = {1, 3, in_h, in_w};
  const size_t input_tensor_size = static_cast<size_t>(3) * static_cast<size_t>(in_h) *
    static_cast<size_t>(in_w);

  std::vector<BodyDetection2D> detections;
  try {
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      ort_->memory_info,
      reinterpret_cast<float *>(blob.data),
      input_tensor_size,
      input_shape.data(),
      input_shape.size());

    const char * input_names[] = {ort_->input_name.c_str()};
    const char * output_names[] = {ort_->output_name.c_str()};

    auto output_tensors = ort_->session->Run(
      Ort::RunOptions{nullptr},
      input_names, &input_tensor, 1,
      output_names, 1);

    if (output_tensors.empty() || !output_tensors[0].IsTensor()) {
      last_error_ = "ONNX Runtime returned empty or non-tensor output";
      return {};
    }

    const auto out_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    const float * out_data = output_tensors[0].GetTensorData<float>();
    if (out_data == nullptr) {
      last_error_ = "ONNX Runtime output tensor data pointer is null";
      return {};
    }

    cv::Mat raw_out;
    if (out_shape.size() == 3) {
      const int dims[3] = {
        static_cast<int>(out_shape[0]),
        static_cast<int>(out_shape[1]),
        static_cast<int>(out_shape[2])};
      raw_out = cv::Mat(3, dims, CV_32F, const_cast<float *>(out_data));
    } else if (out_shape.size() == 2) {
      raw_out = cv::Mat(
        static_cast<int>(out_shape[0]),
        static_cast<int>(out_shape[1]),
        CV_32F, const_cast<float *>(out_data));
    } else {
      last_error_ = "Unexpected ONNX output tensor rank: " + std::to_string(out_shape.size());
      return {};
    }

    detections = decodeYoloOutput(
      raw_out, bgr_image.cols, bgr_image.rows, scale,
      static_cast<float>(pad_x), static_cast<float>(pad_y),
      config_.conf_threshold, config_.nms_threshold, config_.person_class_id);
  } catch (const Ort::Exception & ex) {
    last_error_ = std::string("ONNX Runtime inference error: ") + ex.what();
    return {};
  } catch (const std::exception & ex) {
    last_error_ = std::string("Inference error: ") + ex.what();
    return {};
  }

  assignPersistentBodyIds(detections);

  for (auto & det : detections) {
    estimate3DGroundPosition(
      det, intrinsics, optical_to_target, ground_z,
      config_.nominal_person_height_m, config_.max_detection_range_m,
      config_.bottom_border_margin_px, config_.use_ground_plane_projection);
  }

  return detections;
}

}  // namespace social_perception

