#include "l4_observe/l4_observe.hpp"

#include "l4_frames/l4_frames.hpp"
#include "tuning.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cmath>

namespace training::l4_observe
{
  using namespace training::tune;

  std::vector<cv::Point3f> object_points(bool large)
  {
    const float W = static_cast<float>(large ? kLargeW : kSmallW) * 0.5F;
    const float H = static_cast<float>(kArmorH) * 0.5F;
    return {{-W, -H, 0.F}, {W, -H, 0.F}, {W, H, 0.F}, {-W, H, 0.F}};
  }

  namespace
  {
    double reproj_error(const std::vector<cv::Point3f> &obj,
                        const std::vector<cv::Point2f> &img,
                        const cv::Vec3d &rvec, const cv::Vec3d &tvec,
                        const cv::Mat &K, const cv::Mat &D)
    {
      std::vector<cv::Point2f> proj;
      cv::projectPoints(obj, rvec, tvec, K, D, proj);
      double s = 0.0;
      for (size_t i = 0; i < proj.size(); ++i)
        s += cv::norm(proj[i] - img[i]);
      return s / static_cast<double>(proj.size());
    }
  } // namespace

  bool solve_armor(const Detection &d,
                   const CameraCalibration &cal,
                   cv::Vec3d &rvec,
                   cv::Vec3d &tvec,
                   double &err_px,
                   PnpDebug *debug)
  {
    if (debug)
    {
      debug->sols.clear();
      debug->chosen = -1;
    }
    const auto obj = object_points(d.large_armor);
    std::vector<cv::Point2f> img(d.corners.begin(), d.corners.end());
    const cv::Mat K = cal.matrix;
    const cv::Mat D = cal.distortion.empty() ? cv::Mat() : cal.distortion;
    std::vector<cv::Vec3d> rvecs, tvecs;
    try
    {
      cv::solvePnPGeneric(obj, img, K, D, rvecs, tvecs, false, cv::SOLVEPNP_IPPE);
    }
    catch (const cv::Exception &)
    {
      return false;
    }
    if (rvecs.empty())
      return false;

    double best{1e9};
    bool found{false};
    for (size_t i = 0; i < rvecs.size(); ++i)
    {
      const bool positive = tvecs[i][2] > 0.0;
      const double e = positive
                           ? reproj_error(obj, img, rvecs[i], tvecs[i], K, D)
                           : 1e9;
      const bool valid = positive && e <= kMaxReprojPx;
      if (debug)
      {
        PnpSolution sol;
        sol.rvec = rvecs[i];
        sol.tvec = tvecs[i];
        sol.err_px = e;
        sol.valid = valid;
        debug->sols.push_back(sol);
      }
      if (!valid)
        continue;
      if (e < best)
      {
        best = e;
        rvec = rvecs[i];
        tvec = tvecs[i];
        found = true;
        if (debug)
          debug->chosen = static_cast<int>(debug->sols.size() - 1);
      }
    }
    if (!found)
      return false;
    err_px = best;
    return true;
  }

  Eigen::Matrix3d measurement_covariance(const Detection &d,
                                         const Eigen::Vector3d &p_cam,
                                         const CameraCalibration &cal,
                                         const Eigen::Quaterniond &imu_q,
                                         double inflate)
  {
    const double fx = cal.matrix.at<double>(0, 0);
    const double W = d.large_armor ? kLargeW : kSmallW;
    const double Z = std::max(p_cam.z(), 0.05);

    double sig_lat = Z * kCornerNoisePx / fx;
    double sig_dep = Z * Z * kCornerNoisePx / (fx * W);
    sig_lat = std::clamp(sig_lat, kSigLatMin, kSigLatMax);
    sig_dep = std::clamp(sig_dep, kSigDepMin, kSigDepMax);

    Eigen::Matrix3d R_cam = Eigen::Matrix3d::Zero();
    R_cam(0, 0) = sig_lat * sig_lat;
    R_cam(1, 1) = sig_lat * sig_lat;
    R_cam(2, 2) = sig_dep * sig_dep;

    const Eigen::Matrix3d R_c2g =
        (cal.camera_to_gimbal.rows() == 3 &&
         cal.camera_to_gimbal.cols() == 3)
            ? cal.camera_to_gimbal
            : Eigen::Matrix3d::Identity();
    // 与 p_world 使用同一个 R_g2w（含 g2w_mode 的转置/偏置），
    // 否则 mode=1 时协方差轴会和位置轴不一致。
    const Eigen::Matrix3d R_g2w = l4_frames::r_gimbal_to_world(imu_q);
    const Eigen::Matrix3d M = R_g2w * R_c2g;
    return M * R_cam * M.transpose() * inflate * inflate;
  }
} // namespace training::l4_observe
