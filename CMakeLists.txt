cmake_minimum_required(VERSION 3.16)
project(hnurmvision_training LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_msgs REQUIRED)             # 真值：/tf（相机光学系）

if(NOT hnurm_interfaces_DIR AND EXISTS
   "${CMAKE_SOURCE_DIR}/simulation/install_interfaces/hnurm_interfaces/share/hnurm_interfaces/cmake/hnurm_interfacesConfig.cmake")
  set(hnurm_interfaces_DIR
      "${CMAKE_SOURCE_DIR}/simulation/install_interfaces/hnurm_interfaces/share/hnurm_interfaces/cmake")
endif()

find_package(hnurm_interfaces REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui calib3d dnn)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
add_library(training_io io/config.cpp)
target_include_directories(training_io PUBLIC include io ${OpenCV_INCLUDE_DIRS})
target_link_libraries(training_io Eigen3::Eigen yaml-cpp ${OpenCV_LIBS})
ament_target_dependencies(training_io rclcpp sensor_msgs tf2_msgs hnurm_interfaces)
target_compile_options(training_io PRIVATE -Wall -Wextra -Wpedantic)

add_library(lesson_modules STATIC
  lessons/modules/l4_frames/l4_frames.cpp
  lessons/modules/l4_observe/l4_observe.cpp
  lessons/modules/aim_ballistic/aim_ballistic.cpp
  lessons/modules/aim_servo/aim_servo.cpp
  lessons/modules/aim_fire/aim_fire.cpp
  lessons/modules/aim_debug/aim_debug.cpp)
target_include_directories(lesson_modules PUBLIC lessons/modules)
# OpenCV for l4_observe
target_link_libraries(lesson_modules PUBLIC ${OpenCV_LIBS})
target_include_directories(lesson_modules PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(lesson_modules PUBLIC training_io)
target_compile_options(lesson_modules PRIVATE -Wall -Wextra)

add_library(training_lessons lessons/lesson02_io.cpp
 lessons/lesson03_detection.cpp lessons/lesson04_tracking.cpp
 lessons/lesson05_aiming.cpp)

target_compile_options(training_lessons PRIVATE -Wall -Wextra) #编译选项

set(ONNXRUNTIME_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime")

target_include_directories(training_lessons PRIVATE ${ONNXRUNTIME_ROOT}/include)
target_link_libraries(training_lessons PUBLIC ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so)

# 让 build/training 运行时能找到 .so（否则要手动设 LD_LIBRARY_PATH

target_link_libraries(training_lessons PUBLIC training_io)
target_link_libraries(training_lessons PUBLIC lesson_modules)

add_executable(training src/main.cpp)
set_target_properties(training PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
target_link_libraries(training PRIVATE training_lessons)
