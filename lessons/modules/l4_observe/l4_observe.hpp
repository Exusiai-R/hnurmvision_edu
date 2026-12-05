#pragma once
// lesson4 第 2 个库模块：观测/PnP/量测协方差。
// 第一步只搬原 lesson04 的 object_points/solve_armor/R_meas，行为不变。

#include "types.hpp"

#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>

#include <vector>

namespace training::l4_observe
{
  struct ArmorObservation
  {
    int class_id{-1};
    bool large{false};
    Eigen::Vector3d p_cam{Eigen::Vector3d::Zero()};
    Eigen::Vector3d p_world{Eigen::Vector3d::Zero()};
    cv::Vec3d rvec{0, 0, 0};
    cv::Vec3d tvec{0, 0, 0};
    double reproj_px{0.0};
    Eigen::Matrix3d R_meas{Eigen::Matrix3d::Identity()};
    bool valid{false};
  };

  std::vector<cv::Point3f> object_points(bool large);

  struct PnpSolution
  {
    cv::Vec3d rvec{0, 0, 0};
    cv::Vec3d tvec{0, 0, 0};
    double err_px{0.0};
    bool valid{false};
  };

  struct PnpDebug
  {
    std::vector<PnpSolution> sols;
    int chosen{-1};
  };

  bool solve_armor(const Detection &d,
                   const CameraCalibration &cal,
                   cv::Vec3d &rvec,
                   cv::Vec3d &tvec,
                   double &err_px,
                   PnpDebug *debug = nullptr);

  Eigen::Matrix3d measurement_covariance(const Detection &d,
                                         const Eigen::Vector3d &p_cam,
                                         const CameraCalibration &cal,
                                         const Eigen::Quaterniond &imu_q,
                                         double inflate);
} // namespace training::l4_observe
