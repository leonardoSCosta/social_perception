#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "social_perception/yolo_body_detector.hpp"

namespace social_perception
{
namespace
{

TEST(YoloPostprocessAndProjectionTest, DecodesYolov8TensorAndAppliesNms)
{
  // Synthetic YOLOv8 output tensor [1, 84, 10]
  const int dims[3] = {1, 84, 10};
  cv::Mat raw(3, dims, CV_32F, cv::Scalar(0.0f));

  auto setAnchor = [&raw](int a, float cx, float cy, float w, float h, float person_prob) {
    raw.at<float>(0, 0, a) = cx;
    raw.at<float>(0, 1, a) = cy;
    raw.at<float>(0, 2, a) = w;
    raw.at<float>(0, 3, a) = h;
    raw.at<float>(0, 4, a) = person_prob;  // class 0 = person
  };

  // Overlapping duplicate detections around person 1 + distinct person 2
  setAnchor(0, 160.0f, 160.0f, 50.0f, 120.0f, 0.91f);
  setAnchor(1, 162.0f, 159.0f, 52.0f, 118.0f, 0.75f);  // Suppressed by NMS
  setAnchor(5, 260.0f, 170.0f, 45.0f, 110.0f, 0.84f);

  const auto dets = YoloBodyDetector::decodeYoloOutput(
    raw, 640, 480, 0.5f, 0.0f, 40.0f, 0.40f, 0.45f, 0);

  ASSERT_EQ(dets.size(), 2u);
  EXPECT_NEAR(dets[0].confidence, 0.91f, 1e-3f);
  EXPECT_GE(dets[0].roi_normalized.x, 0.0f);
  EXPECT_LE(dets[0].roi_normalized.x + dets[0].roi_normalized.width, 1.0f);

  // Persistent REP-155 5-character ID tracking across frames
  YoloBodyDetector detector;
  auto frame1 = dets;
  detector.assignPersistentBodyIds(frame1);
  ASSERT_EQ(frame1[0].body_id.size(), 5u);
  ASSERT_NE(frame1[0].body_id, frame1[1].body_id);

  auto frame2 = dets;
  frame2[0].bbox_px.x += 4.0f;  // Slight shift in next frame -> must preserve same body_id!
  detector.assignPersistentBodyIds(frame2);
  EXPECT_EQ(frame2[0].body_id, frame1[0].body_id);
  EXPECT_EQ(frame2[1].body_id, frame1[1].body_id);
}

TEST(YoloPostprocessAndProjectionTest, Projects150cmCameraRayToGroundAndHandlesHorizontalEdgeCase)
{
  CameraIntrinsics K;
  K.fx = 550.0;
  K.fy = 550.0;
  K.cx = 320.0;
  K.cy = 240.0;
  K.width = 640;
  K.height = 480;

  // Camera mounted at x = 0.08m, y = 0.0m, z = 1.50m looking horizontally forward (+X in odom)
  // REP-103 optical frame: +Z_opt -> +X_odom, +X_opt -> -Y_odom, +Y_opt -> -Z_odom
  Eigen::Isometry3d optical_to_odom = Eigen::Isometry3d::Identity();
  optical_to_odom.translate(Eigen::Vector3d(0.08, 0.0, 1.50));
  Eigen::Matrix3d R_opt;
  R_opt << 0.0,  0.0, 1.0,
          -1.0,  0.0, 0.0,
           0.0, -1.0, 0.0;
  optical_to_odom.rotate(R_opt);

  // Person standing at x = 3.08m (3.0m in front of camera), feet at z = 0.0m:
  // In optical frame: Z = 3.0, Y_bottom = +1.50 -> v_bottom = cy + fy * (1.50 / 3.0) = 240 + 275 = 515 (cropped!)
  // Now test person at 4.5m in front: v_bottom = 240 + 550 * (1.5 / 4.5) = 423.33 px (inside 480px image!)
  BodyDetection2D det_visible_feet;
  det_visible_feet.bbox_px = cv::Rect2f(290.0f, 215.0f, 60.0f, 208.333f);  // v_bottom = 423.333

  ASSERT_TRUE(YoloBodyDetector::estimate3DGroundPosition(
    det_visible_feet, K, optical_to_odom, 0.0, 1.68, 10.0, 12, true));
  EXPECT_FALSE(det_visible_feet.used_height_fallback);
  ASSERT_TRUE(det_visible_feet.position_target.has_value());
  EXPECT_NEAR(det_visible_feet.position_target->x(), 4.58, 0.05);
  EXPECT_NEAR(det_visible_feet.position_target->y(), 0.00, 0.05);

  // Edge case: ray parallel to ground (v_bottom == cy == 240 -> dir.z == 0) must never divide by zero!
  BodyDetection2D det_horizontal;
  det_horizontal.bbox_px = cv::Rect2f(290.0f, 40.0f, 60.0f, 200.0f);  // v_bottom = 240.0 -> parallel ray
  ASSERT_TRUE(YoloBodyDetector::estimate3DGroundPosition(
    det_horizontal, K, optical_to_odom, 0.0, 1.68, 10.0, 12, true));
  EXPECT_TRUE(det_horizontal.used_height_fallback);
  ASSERT_TRUE(det_horizontal.position_target.has_value());
  EXPECT_TRUE(det_horizontal.position_target->allFinite());

  // Default mode (use_ground_plane = false): horizontal bearing from (u_center, cy) is immune to
  // camera pitch/roll and produces accurate angular_half_width_rad from bbox width.
  Eigen::Isometry3d tilted_cam = Eigen::Isometry3d::Identity();
  tilted_cam.translate(Eigen::Vector3d(0.08, 0.0, 1.41));
  tilted_cam.rotate(Eigen::AngleAxisd(0.08, Eigen::Vector3d::UnitY()));   // +4.6 deg pitch
  tilted_cam.rotate(Eigen::AngleAxisd(0.05, Eigen::Vector3d::UnitX()));   // +2.9 deg roll
  tilted_cam.rotate(R_opt);

  BodyDetection2D det_bearing;
  det_bearing.bbox_px = cv::Rect2f(290.0f, 150.0f, 60.0f, 310.0f);  // centered at u = 320 = cx
  ASSERT_TRUE(YoloBodyDetector::estimate3DGroundPosition(
    det_bearing, K, tilted_cam, 0.0, 1.68, 10.0, 12, false));
  EXPECT_TRUE(det_bearing.used_height_fallback);
  EXPECT_NEAR(det_bearing.bearing_rad, 0.0, 0.02);  // Must stay centered despite pitch + roll!
  EXPECT_NEAR(det_bearing.angular_half_width_rad, std::atan2(30.0, 550.0), 0.01);
}

TEST(YoloPostprocessAndProjectionTest, LoadsBundledYolov8nAndVerifiesInputShape)
{
  YoloBodyDetectorConfig cfg;
  cfg.onnx_model_path = std::string(SOCIAL_PERCEPTION_MODELS_DIR) + "/yolov8n.onnx";
  cfg.ort_num_threads = 2;

  YoloBodyDetector detector(cfg);
  ASSERT_TRUE(detector.isModelLoaded()) << detector.getLastError();
  EXPECT_TRUE(detector.getLastError().empty());
  EXPECT_EQ(detector.getModelInputWidth(), 320);
  EXPECT_EQ(detector.getModelInputHeight(), 320);
}

}  // namespace
}  // namespace social_perception

