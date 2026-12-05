#pragma once
// M2：世界系 CA（匀加速）滤波器。
//
// 状态顺序：p(0..2), v(3..5), a(6..8)
// 量测：p（3 维，PnP 世界系位置，R 各向异性）
//
// 目标1平移先用；目标2旋转不在这里处理。
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace training
{
  class KalmanCA
  {
  public:
    using Vec9 = Eigen::Matrix<double, 9, 1>;
    using Mat9 = Eigen::Matrix<double, 9, 9>;
    using Mat39 = Eigen::Matrix<double, 3, 9>;

    void configure(double q_jerk = 2.0, double r_init = 0.05)
    {
      q_ = std::max(q_jerk, 1e-6);
      r_init_ = std::max(r_init, 1e-6);
      reset();
    }

    void reset()
    {
      x_.setZero();
      P_.setIdentity();
      initialized_ = false;
    }

    bool initialized() const { return initialized_; }

    void init(const Eigen::Vector3d &p)
    {
      x_.setZero();
      x_.head<3>() = p;
      P_.setIdentity();
      P_.block<3, 3>(0, 0) *= r_init_;
      P_.block<3, 3>(3, 3) *= 1.0;   // (1 m/s)^2
      P_.block<3, 3>(6, 6) *= 4.0;   // (2 m/s^2)^2
      initialized_ = true;
    }

    void predict(double dt)
    {
      if (!initialized_ || dt <= 1e-5)
        return;
      dt = std::min(dt, 0.2);
      Mat9 F = Mat9::Identity();
      F.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity() * dt;
      F.block<3, 3>(0, 6) = Eigen::Matrix3d::Identity() * (0.5 * dt * dt);
      F.block<3, 3>(3, 6) = Eigen::Matrix3d::Identity() * dt;
      x_ = F * x_;
      P_ = F * P_ * F.transpose() + Q(dt);
    }

    void update(const Eigen::Vector3d &p, const Eigen::Matrix3d &R)
    {
      if (!initialized_)
        init(p);
      Mat39 H = Mat39::Zero();
      H.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
      const Eigen::Matrix3d S = H * P_ * H.transpose() + R;
      const Eigen::Matrix<double, 9, 3> K = P_ * H.transpose() * S.inverse();
      const Eigen::Vector3d y = p - x_.head<3>();
      x_ += K * y;
      const Mat9 IKH = Mat9::Identity() - K * H;
      P_ = IKH * P_ * IKH.transpose() + K * R * K.transpose();
      P_ = 0.5 * (P_ + P_.transpose());
      clamp_state();
    }

    Eigen::Vector3d position() const { return x_.head<3>(); }
    Eigen::Vector3d velocity() const { return x_.segment<3>(3); }
    Eigen::Vector3d acceleration() const { return x_.segment<3>(6); }

    Eigen::Vector3d predict_future(double T, double vel_scale = 1.0,
                                   double acc_scale = 1.0) const
    {
      return position() + velocity() * (T * vel_scale) +
             0.5 * acceleration() * (T * T * acc_scale);
    }

  private:
    Mat9 Q(double dt) const
    {
      // 白噪声 jerk 的连续时间离散化（每轴）。
      const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt, dt5 = dt4 * dt;
      Eigen::Matrix3d Q1;
      Q1 << dt5 / 20.0, dt4 / 8.0, dt3 / 6.0,
            dt4 / 8.0,  dt3 / 3.0, dt2 / 2.0,
            dt3 / 6.0,  dt2 / 2.0, dt;
      Mat9 Qm = Mat9::Zero();
      for (int i = 0; i < 3; ++i)
        Qm.block<3, 3>(3 * i, 3 * i) = Q1 * (q_ * q_);
      return Qm;
    }

    void clamp_state()
    {
      const double vn = velocity().norm();
      if (vn > 8.0 && vn > 1e-9)
        x_.segment<3>(3) *= 8.0 / vn;
      const double an = acceleration().norm();
      if (an > 8.0 && an > 1e-9)
        x_.segment<3>(6) *= 8.0 / an;
    }

    double q_{2.0};
    double r_init_{0.05};
    Vec9 x_{Vec9::Zero()};
    Mat9 P_{Mat9::Identity()};
    bool initialized_{false};
  };
} // namespace training
