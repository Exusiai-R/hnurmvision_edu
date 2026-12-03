#pragma once
// lesson4 第 1 个库模块：世界/云台/相机坐标变换。
// 只搬原 lesson04 的 to_world/to_camera/r_gimbal_to_world，不改变语义。

#include "types.hpp"

#include <Eigen/Dense>

namespace training::l4_frames
{
  Eigen::Matrix3d r_gimbal_to_world(const Eigen::Quaterniond &imu_q);

  Eigen::Vector3d to_world(const Eigen::Vector3d &p_cam,
                           const CameraCalibration &cal,
                           const Eigen::Quaterniond &imu_q);

  Eigen::Vector3d to_camera(const Eigen::Vector3d &p_world,
                            const CameraCalibration &cal,
                            const Eigen::Quaterniond &imu_q);
} // namespace training::l4_frames
