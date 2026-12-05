#pragma once
// XM3.2：Singer 加速度模型（世界系线性 KF）
//
// 连续模型：
//   dp/dt = v
//   dv/dt = a
//   da/dt = -a/tau + w,  w ~ (0, 2*sigma_a^2/tau)
//
// 状态顺序：p(0..2), v(3..5), a(6..8)
// 量测：p
#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>
#include <algorithm>
#include <cmath>

namespace training
{
  class KalmanSinger
  {
  public:
    using Vec9 = Eigen::Matrix<double, 9, 1>;
    using Mat9 = Eigen::Matrix<double, 9, 9>;
    using Mat39 = Eigen::Matrix<double, 3, 9>;
    using Mat18 = Eigen::Matrix<double, 18, 18>;

    void configure(double tau = 0.8, double sigma_a = 1.5, double r_init = 0.05)
    {
      tau_ = std::max(tau, 1e-3);
      sigma_a_ = std::max(sigma_a, 1e-4);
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
      P_.block<3, 3>(3, 3) *= 1.0;
      P_.block<3, 3>(6, 6) *= 4.0;
      initialized_ = true;
    }

    void predict(double dt)
    {
      if (!initialized_ || dt <= 1e-5)
        return;
      dt = std::min(dt, 0.2);
      const Mat9 F = transition(dt);
      const Mat9 Q = process_noise(dt);
      x_ = F * x_;
      P_ = F * P_ * F.transpose() + Q;
      P_ = 0.5 * (P_ + P_.transpose());
      clamp_state();
    }

    void update(const Eigen::Vector3d &p, const Eigen::Matrix3d &R)
    {
      if (!initialized_)
        init(p);
      Mat39 H = Mat39::Zero();
      H.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
      const Eigen::Matrix3d S = H * P_ * H.transpose() + R;
      const Eigen::Matrix<double, 9, 3> K = P_ * H.transpose() * S.inverse();
      x_ += K * (p - x_.head<3>());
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
      const double e = std::exp(-T / tau_);
      const double pa = tau_ * T - tau_ * tau_ * (1.0 - e);
      return position() + velocity() * (T * vel_scale) +
             acceleration() * (pa * acc_scale);
    }

  private:
    Mat9 transition(double dt) const
    {
      const double e = std::exp(-dt / tau_);
      const double pa = tau_ * dt - tau_ * tau_ * (1.0 - e);
      const double va = tau_ * (1.0 - e);
      const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
      Mat9 F = Mat9::Identity();
      F.block<3, 3>(0, 3) = I * dt;
      F.block<3, 3>(0, 6) = I * pa;
      F.block<3, 3>(3, 6) = I * va;
      F.block<3, 3>(6, 6) = I * e;
      return F;
    }

    Mat9 continuous_A() const
    {
      Mat9 A = Mat9::Zero();
      const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
      A.block<3, 3>(0, 3) = I;
      A.block<3, 3>(3, 6) = I;
      A.block<3, 3>(6, 6) = -I / tau_;
      return A;
    }

    Mat9 process_noise(double dt) const
    {
      // Van Loan：exp([[-A, LQL^T],[0,A^T]]*dt)
      const Mat9 A = continuous_A();
      Mat9 LQLt = Mat9::Zero();
      const Eigen::Matrix3d Qa =
          Eigen::Matrix3d::Identity() * (2.0 * sigma_a_ * sigma_a_ / tau_);
      LQLt.block<3, 3>(6, 6) = Qa;
      Mat18 M = Mat18::Zero();
      M.block<9, 9>(0, 0) = -A;
      M.block<9, 9>(0, 9) = LQLt;
      M.block<9, 9>(9, 9) = A.transpose();
      const Mat18 E = (M * dt).exp();
      const Mat9 F = E.block<9, 9>(9, 9).transpose();
      Mat9 Q = F * E.block<9, 9>(0, 9);
      Q = 0.5 * (Q + Q.transpose());
      return Q;
    }

    void clamp_state()
    {
      const double vn = velocity().norm();
      if (vn > 8.0 && vn > 1e-9)
        x_.segment<3>(3) *= 8.0 / vn;
      const double an = acceleration().norm();
      if (an > 20.0 && an > 1e-9)
        x_.segment<3>(6) *= 20.0 / an;
    }

    double tau_{0.8};
    double sigma_a_{1.5};
    double r_init_{0.05};
    Vec9 x_{Vec9::Zero()};
    Mat9 P_{Mat9::Identity()};
    bool initialized_{false};
  };
} // namespace training
