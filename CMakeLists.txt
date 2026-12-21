cmake_minimum_required(VERSION 3.8)
project(social_perception)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(laser_geometry REQUIRED)
find_package(message_filters REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(hri REQUIRED)
find_package(hri_msgs REQUIRED)
find_package(people_msgs REQUIRED)
find_package(social_signs_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn)

# Bundled ONNX Runtime C++ (x86_64 CPU) extracted into build dir on first configure
set(ORT_VERSION "1.19.0")
set(ORT_ARCHIVE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-linux-x64-${ORT_VERSION}.tgz")
set(ORT_EXTRACT_BASE "${CMAKE_CURRENT_BINARY_DIR}/third_party")
set(ORT_ROOT "${ORT_EXTRACT_BASE}/onnxruntime-linux-x64-${ORT_VERSION}")

if(NOT EXISTS "${ORT_ARCHIVE}")
  message(FATAL_ERROR "Bundled ONNX Runtime archive not found: ${ORT_ARCHIVE}")
endif()

if(NOT EXISTS "${ORT_ROOT}/lib/libonnxruntime.so.${ORT_VERSION}")
  message(STATUS "[social_perception] Extracting bundled ONNX Runtime ${ORT_VERSION} to ${ORT_EXTRACT_BASE}")
  file(MAKE_DIRECTORY "${ORT_EXTRACT_BASE}")
  file(ARCHIVE_EXTRACT INPUT "${ORT_ARCHIVE}" DESTINATION "${ORT_EXTRACT_BASE}")
endif()

add_library(onnxruntime::onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime::onnxruntime PROPERTIES
  IMPORTED_LOCATION "${ORT_ROOT}/lib/libonnxruntime.so.${ORT_VERSION}"
  IMPORTED_SONAME "libonnxruntime.so.1"
  INTERFACE_INCLUDE_DIRECTORIES "${ORT_ROOT}/include"
)

set(SOCIAL_PERCEPTION_ROS_DEPS
  ament_index_cpp
  rclcpp
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  diagnostic_msgs
  tf2
  tf2_ros
  tf2_eigen
  tf2_geometry_msgs
  laser_geometry
  message_filters
  cv_bridge
  hri
  hri_msgs
  people_msgs
  social_signs_msgs
)

# Pure C++17 algorithmic library (deterministic & unit-testable without live camera/ROS graph)
add_library(social_perception_core SHARED
  src/lidar_pipeline.cpp
  src/yolo_body_detector.cpp
  src/occlusion_model.cpp
  src/point_cluster_locker.cpp
  src/mht_tracker.cpp
  src/group_detector.cpp
  src/semantic_map.cpp
)
target_include_directories(social_perception_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_include_directories(social_perception_core SYSTEM PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/third_party>
  $<INSTALL_INTERFACE:include/third_party>
  ${EIGEN3_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(social_perception_core
  PUBLIC
    Eigen3::Eigen
    ${OpenCV_LIBS}
    yaml-cpp
  PRIVATE
    onnxruntime::onnxruntime
)
set_target_properties(social_perception_core PROPERTIES
  BUILD_RPATH "${ORT_ROOT}/lib"
  INSTALL_RPATH "$ORIGIN"
)

# Node 1: Configurable 2D LiDAR Leg/Person Detector
add_executable(lidar_leg_detector_node
  src/lidar_leg_detector_node.cpp
)
target_link_libraries(lidar_leg_detector_node social_perception_core)
ament_target_dependencies(lidar_leg_detector_node ${SOCIAL_PERCEPTION_ROS_DEPS})

# Node 2: C++17 ONNX Runtime CPU Body Detector (ROS4HRI REP-155)
add_executable(body_detector_2d_node
  src/body_detector_2d_node.cpp
)
target_link_libraries(body_detector_2d_node social_perception_core ${OpenCV_LIBS})
ament_target_dependencies(body_detector_2d_node ${SOCIAL_PERCEPTION_ROS_DEPS})
set_target_properties(body_detector_2d_node PROPERTIES
  INSTALL_RPATH "$ORIGIN/.."
)

# Node 3: Multi-Modal SR-EKF + MHT/GNN Pedestrian Tracker
add_executable(pedestrian_tracker_node
  src/pedestrian_tracker_node.cpp
)
target_link_libraries(pedestrian_tracker_node social_perception_core)
ament_target_dependencies(pedestrian_tracker_node ${SOCIAL_PERCEPTION_ROS_DEPS})

# Node 4: Static Semantic Map Parser & Social Context Publisher
add_executable(semantic_map_node
  src/semantic_map_node.cpp
)
target_link_libraries(semantic_map_node social_perception_core)
ament_target_dependencies(semantic_map_node ${SOCIAL_PERCEPTION_ROS_DEPS})

install(TARGETS
  social_perception_core
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS
  lidar_leg_detector_node
  body_detector_2d_node
  pedestrian_tracker_node
  semantic_map_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

install(DIRECTORY "${ORT_ROOT}/lib/"
  DESTINATION lib
  FILES_MATCHING PATTERN "libonnxruntime*.so*"
)

install(DIRECTORY config launch models assets web_annotator
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/export_models.py
  scripts/tune_bag_runner.py
  scripts/semantic_map_annotator.py
  scripts/generate_default_icons.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_lidar_pipeline
    test/test_lidar_pipeline.cpp
  )
  target_link_libraries(test_lidar_pipeline social_perception_core)

  ament_add_gtest(test_yolo_postprocess_and_projection
    test/test_yolo_postprocess_and_projection.cpp
  )
  target_link_libraries(test_yolo_postprocess_and_projection social_perception_core)
  target_compile_definitions(test_yolo_postprocess_and_projection PRIVATE
    SOCIAL_PERCEPTION_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models"
  )

  ament_add_gtest(test_sr_ekf_and_mht
    test/test_sr_ekf_and_mht.cpp
  )
  target_link_libraries(test_sr_ekf_and_mht social_perception_core)

  ament_add_gtest(test_point_cluster_lock
    test/test_point_cluster_lock.cpp
  )
  target_link_libraries(test_point_cluster_lock social_perception_core)

  ament_add_gtest(test_semantic_map
    test/test_semantic_map.cpp
  )
  target_link_libraries(test_semantic_map social_perception_core)
endif()

ament_export_include_directories(include)
ament_export_libraries(social_perception_core)
ament_export_dependencies(${SOCIAL_PERCEPTION_ROS_DEPS})
ament_package()
