#include "social_perception/yolo_body_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

#include "opencv2/imgproc.hpp"
#include "social_perception/math_utils.hpp"

namespace social_perception
{

YoloBodyDetector::YoloBodyDetector(const YoloBodyDetectorConfig & config)
: config_(config)
{
  if (!config_.onnx_model_path.empty()) {
    loadModel(config_.onnx_model_path);
  }
}

void YoloBodyDetector::setConfig(const YoloBodyDetectorConfig & config)
{
  const bool reload =
    (config.onnx_model_path != config_.onnx_model_path) && !config.onnx_model_path.empty();
  config_ = config;
  if (reload) {
    loadModel(config_.onnx_model_path);
  }
}

bool YoloBodyDetector::loadModel(const std::string & model_path)
{
  model_loaded_ = false;
  if (model_path.empty() || !std::filesystem::exists(model_path)) {
    return false;
  }
  try {
    net_ = cv::dnn::readNetFromONNX(model_path);
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    model_loaded_ = !net_.empty();
  } catch (const cv::Exception &) {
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
  int bottom_margin_px) noexcept
{
  if (!K.isValid() || !optical_to_target.matrix().allFinite() || det.bbox_px.height <= 1.0f) {
    return false;
  }

  const double u_center = det.bbox_px.x + 0.5 * det.bbox_px.width;
  const double v_bottom = det.bbox_px.y + det.bbox_px.height;
  const double v_center = det.bbox_px.y + 0.5 * det.bbox_px.height;

  // Optical frame ray (+Z forward, +X right, +Y down)
  const Eigen::Vector3d ray_bottom_opt(
    (u_center - K.cx) / K.fx,
    (v_bottom - K.cy) / K.fy,
    1.0);
  const Eigen::Vector3d cam_origin = optical_to_target.translation();
  const Eigen::Vector3d ray_bottom_target = optical_to_target.linear() * ray_bottom_opt;

  const bool feet_cropped = (v_bottom >= static_cast<double>(K.height - bottom_margin_px));

  if (!feet_cropped) {
    auto hit = intersectRayWithGroundPlane(cam_origin, ray_bottom_target, ground_z, max_range_m);
    if (hit.has_value()) {
      det.position_target = *hit;
      const Eigen::Vector2d rel(hit->x() - cam_origin.x(), hit->y() - cam_origin.y());
      det.estimated_range = rel.norm();
      det.bearing_rad = std::atan2(rel.y(), rel.x());
      det.used_height_fallback = false;
      return true;
    }
  }

  // Fallback: apparent height depth prior along bbox center ray
  const double z_depth =
    (K.fy * std::max(0.5, nominal_height_m)) / std::max(8.0, static_cast<double>(det.bbox_px.height));
  if (!std::isfinite(z_depth) || z_depth <= 0.15 || z_depth > max_range_m) {
    return false;
  }

  const Eigen::Vector3d pt_center_opt(
    (u_center - K.cx) / K.fx * z_depth,
    (v_center - K.cy) / K.fy * z_depth,
    z_depth);
  Eigen::Vector3d pt_target = optical_to_target * pt_center_opt;
  pt_target.z() = ground_z;

  if (!pt_target.allFinite()) {
    return false;
  }

  const Eigen::Vector2d rel(pt_target.x() - cam_origin.x(), pt_target.y() - cam_origin.y());
  const double dist = rel.norm();
  if (dist <= 0.05 || dist > max_range_m) {
    return false;
  }

  det.position_target = pt_target;
  det.estimated_range = dist;
  det.bearing_rad = std::atan2(rel.y(), rel.x());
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
  if (!model_loaded_ || bgr_image.empty()) {
    return {};
  }

  const int in_w = std::max(64, config_.input_width);
  const int in_h = std::max(64, config_.input_height);
  const float scale = std::min(
    static_cast<float>(in_w) / static_cast<float>(bgr_image.cols),
    static_cast<float>(in_h) / static_cast<float>(bgr_image.rows));
  const int resized_w = std::max(1, static_cast<int>(std::round(bgr_image.cols * scale)));
  const int resized_h = std::max(1, static_cast<int>(std::round(bgr_image.rows * scale)));
  const int pad_x = (in_w - resized_w) / 2;
  const int pad_y = (in_h - resized_h) / 2;

  cv::Mat resized;
  cv::resize(bgr_image, resized, cv::Size(resized_w, resized_h), 0, 0, cv::INTER_LINEAR);

  cv::Mat letterbox(in_h, in_w, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(letterbox(cv::Rect(pad_x, pad_y, resized_w, resized_h)));

  cv::Mat blob = cv::dnn::blobFromImage(
    letterbox, 1.0 / 255.0, cv::Size(in_w, in_h), cv::Scalar(), true, false, CV_32F);

  cv::Mat raw_out;
  try {
    net_.setInput(blob);
    raw_out = net_.forward();
  } catch (const cv::Exception &) {
    return {};
  }

  auto detections = decodeYoloOutput(
    raw_out, bgr_image.cols, bgr_image.rows, scale,
    static_cast<float>(pad_x), static_cast<float>(pad_y),
    config_.conf_threshold, config_.nms_threshold, config_.person_class_id);

  assignPersistentBodyIds(detections);

  for (auto & det : detections) {
    estimate3DGroundPosition(
      det, intrinsics, optical_to_target, ground_z,
      config_.nominal_person_height_m, config_.max_detection_range_m,
      config_.bottom_border_margin_px);
  }

  return detections;
}

}  // namespace social_perception

