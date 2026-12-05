#include "l4_frames/l4_frames.hpp"

#include "tuning.hpp"

#include <cmath>

namespace training::l4_frames
{
  Eigen::Matrix3d r_gimbal_to_world(const Eigen::Quaterniond &imu_q)
  {
    const Eigen::Matrix3d R = imu_q.toRotationMatrix();
    switch (training::g_g2w_mode)
    {
    case 0:
      return R;
    case 2:
    case 3:
    {
      const double off = (training::g_g2w_mode == 2 ? 1.0 : -1.0) * M_PI / 2;
      Eigen::Matrix3d Rz = Eigen::Matrix3d::Identity();
      Rz(0, 0) = std::cos(off);
      Rz(0, 1) = -std::sin(off);
      Rz(1, 0) = std::sin(off);
      Rz(1, 1) = std::cos(off);
      return Rz * R;
    }
    case 1:
    default:
      return R.transpose();
    }
  }

  Eigen::Vector3d to_world(const Eigen::Vector3d &p_cam,
                           const CameraCalibration &cal,
                           const Eigen::Quaterniond &imu_q)
  {
    Eigen::Matrix3d R_c2g = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_c2g = Eigen::Vector3d::Zero();
    if (cal.camera_to_gimbal.rows() == 3 && cal.camera_to_gimbal.cols() == 3)
      R_c2g = cal.camera_to_gimbal;
    t_c2g = cal.camera_to_gimbal_translation;
    const Eigen::Vector3d p_gimbal = R_c2g * p_cam + t_c2g;
    return r_gimbal_to_world(imu_q) * p_gimbal;
  }

  Eigen::Vector3d to_camera(const Eigen::Vector3d &p_world,
                            const CameraCalibration &cal,
                            const Eigen::Quaterniond &imu_q)
  {
    const Eigen::Matrix3d R_c2g = cal.camera_to_gimbal;
    const Eigen::Vector3d t_c2g = cal.camera_to_gimbal_translation;
    const Eigen::Matrix3d R_g2w = r_gimbal_to_world(imu_q);
    const Eigen::Vector3d p_gimbal = R_g2w.transpose() * p_world;
    return R_c2g.transpose() * (p_gimbal - t_c2g);
  }
} // namespace training::l4_frames
