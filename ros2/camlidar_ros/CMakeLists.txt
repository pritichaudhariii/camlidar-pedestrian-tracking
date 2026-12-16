cmake_minimum_required(VERSION 3.16)
project(camlidar_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

set(TRACKER_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp" CACHE PATH "Directory of tracker_core.hpp")
set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "Unpacked ONNX Runtime release")

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)
find_library(ONNXRUNTIME_LIB onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" REQUIRED NO_DEFAULT_PATH)

add_library(camlidar_components SHARED
  src/decoder_component.cpp
  src/detector_component.cpp
  src/fusion_component.cpp
  src/tracker_component.cpp)
target_include_directories(camlidar_components PRIVATE
  include "${TRACKER_CORE_DIR}" "${ONNXRUNTIME_ROOT}/include")
target_link_libraries(camlidar_components ${ONNXRUNTIME_LIB} ${OpenCV_LIBS})
ament_target_dependencies(camlidar_components
  rclcpp rclcpp_components sensor_msgs geometry_msgs vision_msgs)

rclcpp_components_register_node(camlidar_components
  PLUGIN "camlidar_ros::DecoderComponent" EXECUTABLE decoder_node)
rclcpp_components_register_node(camlidar_components
  PLUGIN "camlidar_ros::DetectorComponent" EXECUTABLE detector_node)
rclcpp_components_register_node(camlidar_components
  PLUGIN "camlidar_ros::FusionComponent" EXECUTABLE fusion_node)
rclcpp_components_register_node(camlidar_components
  PLUGIN "camlidar_ros::TrackerComponent" EXECUTABLE tracker_node)

add_executable(zero_copy_bench src/zero_copy_bench.cpp)
ament_target_dependencies(zero_copy_bench rclcpp sensor_msgs)

install(TARGETS camlidar_components
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS zero_copy_bench DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS
  scripts/nuscenes_to_bag.py
  scripts/sim_to_bag.py
  scripts/record_tracks.py
  scripts/telemetry_node.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/bagging.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
