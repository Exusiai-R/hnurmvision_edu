#pragma once
// P1：9 状态整车跟踪器（车心 + 速度 + yaw/ω + 半径）
//
// 状态：
//   x = [cx, cy, cz, vx, vy, vz, yaw, omega, radius]^T
//
// 预测（常速度 + 常角速度，P1 先不做车心加速度）：
//   c' = c + v dt,  v' = v,  yaw' = yaw + omega dt,  omega' = omega,  r' = r
//
// 量测：被选装甲板中心 p_a（世界系，3D）
//   第 i 块板：angle_i = yaw + i*2π/N
//   h_i(x) = [cx + r cos(angle_i), cy + r sin(angle_i), cz]
//
// P1 只做“整车几何 + 多板关联”；不解决车心加速度/正弦 jerk（P2 再做）。

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace training
{
  class VehicleTracker
  {
  public:
    using Vec9 = Eigen::Matrix<double, 9, 1>;
    using Mat9 = Eigen::Matrix<double, 9, 9>;

    static constexpr int kArmorCount = 4;
    static constexpr double kMaxSpeed = 8.0;
    static constexpr double kMaxOmega = 12.0;

    struct Config
    {
      double q_accel_xy{0.6};   // m/s²，车心水平加速度噪声（P1 用较小值）
      double q_accel_z{0.05};   // m/s²
      double q_omega{0.8};      // rad/s² 角加速度噪声
      double q_radius{1e-3};    // m/√s 半径随机游走
      double gate_m{0.9};       // 关联门限（m）
      double init_radius{0.20}; // m，步兵整车半径先验
      double min_radius{0.05};
      double max_radius{0.50};
      // 单板量测时 yaw/omega/radius 不可观；默认冻结几何，只估车心/速度。
      // 多板/旋转实验时可 set_freeze_geometry(false)。
      bool freeze_geometry{true};
    };

    void configure(const Config &c) { cfg_ = c; }

    bool initialized() const { return initialized_; }

    void reset()
    {
      x_.setZero();
      P_.setIdentity();
      initialized_ = false;
      last_index_ = 0;
    }

    // 用第一块装甲板量测初始化。
    // yaw_hint：该板相对车心的角度；不知道时给 0，后续关联会修正。
    bool init(const Eigen::Vector3d &armor, double yaw_hint,
              double radius_hint, const Eigen::Matrix3d &R)
    {
      const double r = std::clamp(radius_hint > 0.01 ? radius_hint : cfg_.init_radius,
                                  cfg_.min_radius, cfg_.max_radius);
      const double a = yaw_hint;
      x_.setZero();
      x_(0) = armor.x() - r * std::cos(a);
      x_(1) = armor.y() - r * std::sin(a);
      x_(2) = armor.z();
      x_(6) = a;
      x_(7) = 0.0;
      x_(8) = r;

      P_.setZero();
      P_.block<3, 3>(0, 0) = 0.5 * (R + R.transpose());
      P_.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 25.0;
      P_(6, 6) = cfg_.freeze_geometry ? 0.01 * 0.01 : 0.5 * 0.5;
      P_(7, 7) = cfg_.freeze_geometry ? 0.01 * 0.01 : 4.0;
      P_(8, 8) = cfg_.freeze_geometry ? 0.01 * 0.01 : 0.05 * 0.05;
      if (cfg_.freeze_geometry)
      {
        x_(7) = 0.0;
        x_(8) = r;
      }
      initialized_ = true;
      last_index_ = 0;
      return true;
    }

    // 预测 dt 秒；P1 的车心是常速度（无加速度状态）。
    void predict(double dt)
    {
      if (!initialized_ || dt <= 0.0)
        return;

      Mat9 F = Mat9::Identity();
      F(0, 3) = F(1, 4) = F(2, 5) = dt;
      F(6, 7) = cfg_.freeze_geometry ? 0.0 : dt;

      Mat9 Q = process_noise(dt);
      if (cfg_.freeze_geometry)
      {
        x_(7) = 0.0;
        Q(6, 6) = Q(6, 7) = Q(7, 6) = Q(7, 7) = 0.0;
        Q(8, 8) = 0.0;
      }
      x_ = F * x_;
      P_ = F * P_ * F.transpose() + Q;
      P_ = 0.5 * (P_ + P_.transpose());
      clamp_state();
    }

    struct Observation
    {
      Eigen::Vector3d p;
      Eigen::Matrix3d R;
    };

    bool set_freeze_geometry(bool freeze)
    {
      cfg_.freeze_geometry = freeze;
      if (freeze)
        x_(7) = 0.0;
      return true;
    }

    // 单板便捷入口
    bool update(const Eigen::Vector3d &armor, const Eigen::Matrix3d &R)
    {
      Observation o;
      o.p = armor;
      o.R = R;
      return update(std::vector<Observation>{o});
    }

    // 多板量测入口：4 块板同时可见时，yaw/omega/radius 才可观测。
    bool update(const std::vector<Observation> &obs)
    {
      if (!initialized_ || obs.empty())
        return false;

      // 逐观测关联到最近的预测板；同一帧内避免重复板。
      std::vector<int> used(kArmorCount, 0);
      std::vector<int> idx;
      std::vector<Observation> kept;
      for (const auto &o : obs)
      {
        int best = -1;
        double best_d2 = std::numeric_limits<double>::infinity();
        for (int i = 0; i < kArmorCount; ++i)
        {
          if (used[i]) continue;
          const double d2 = (armor_position(i) - o.p).squaredNorm();
          if (d2 < best_d2)
          {
            best_d2 = d2;
            best = i;
          }
        }
        if (best < 0 || !std::isfinite(best_d2) || best_d2 > cfg_.gate_m * cfg_.gate_m)
          continue;
        used[best] = 1;
        idx.push_back(best);
        kept.push_back(o);
      }
      if (kept.empty())
        return false;

      const int m = static_cast<int>(kept.size());
      Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3 * m, 9);
      Eigen::MatrixXd Rbig = Eigen::MatrixXd::Zero(3 * m, 3 * m);
      Eigen::VectorXd z(3 * m);
      for (int k = 0; k < m; ++k)
      {
        H.block<3, 9>(3 * k, 0) = measurement_jacobian(idx[k]);
        Rbig.block<3, 3>(3 * k, 3 * k) = 0.5 * (kept[k].R + kept[k].R.transpose());
        z.segment<3>(3 * k) = kept[k].p - armor_position(idx[k]);
      }

      // 单板 + freeze：yaw/omega/radius 不可观，只更新车心/速度。
      if (cfg_.freeze_geometry && m == 1)
      {
        H.block(0, 6, 3, 3).setZero();
      }

      const Eigen::MatrixXd S = H * P_ * H.transpose() + Rbig;
      const Eigen::MatrixXd K = P_ * H.transpose() * S.inverse();
      x_ = x_ + K * z;
      P_ = (Mat9::Identity() - K * H) * P_;
      P_ = 0.5 * (P_ + P_.transpose());
      clamp_state();
      last_index_ = idx.front();
      return true;
    }

    Eigen::Vector3d center() const { return Eigen::Vector3d(x_(0), x_(1), x_(2)); }
    Eigen::Vector3d velocity() const { return Eigen::Vector3d(x_(3), x_(4), x_(5)); }
    double yaw() const { return x_(6); }
    double omega() const { return x_(7); }
    double radius() const { return x_(8); }
    int last_index() const { return last_index_; }

    // 第 i 块板中心（世界系）
    Eigen::Vector3d armor_position(int i) const
    {
      const double a = plate_angle(i);
      return Eigen::Vector3d(x_(0) + x_(8) * std::cos(a),
                             x_(1) + x_(8) * std::sin(a),
                             x_(2));
    }

    // 第 i 块板中心速度（世界系）：v_center + ω × r
    Eigen::Vector3d armor_velocity(int i) const
    {
      const double a = plate_angle(i);
      return Eigen::Vector3d(x_(3) - x_(7) * x_(8) * std::sin(a),
                             x_(4) + x_(7) * x_(8) * std::cos(a),
                             x_(5));
    }

    Eigen::Vector3d best_armor_position() const { return armor_position(last_index_); }
    Eigen::Vector3d best_armor_velocity() const { return armor_velocity(last_index_); }

    double plate_angle(int i) const
    {
      const double step = 2.0 * M_PI / static_cast<double>(kArmorCount);
      return wrap(x_(6) + static_cast<double>(i) * step);
    }

  private:
    static double wrap(double a)
    {
      return std::remainder(a, 2.0 * M_PI);
    }

    Eigen::Matrix<double, 3, 9> measurement_jacobian(int i) const
    {
      Eigen::Matrix<double, 3, 9> H = Eigen::Matrix<double, 3, 9>::Zero();
      const double a = plate_angle(i);
      const double r = x_(8);
      H(0, 0) = 1.0;
      H(1, 1) = 1.0;
      H(2, 2) = 1.0;
      H(0, 6) = -r * std::sin(a);
      H(0, 8) = std::cos(a);
      H(1, 6) = r * std::cos(a);
      H(1, 8) = std::sin(a);
      return H;
    }

    Mat9 process_noise(double dt) const
    {
      Mat9 Q = Mat9::Zero();
      const double qxy = cfg_.q_accel_xy * cfg_.q_accel_xy;
      const double qz = cfg_.q_accel_z * cfg_.q_accel_z;
      const double qw = cfg_.q_omega * cfg_.q_omega;
      const double dt2 = dt * dt, dt3 = dt2 * dt;

      // x/y 车心：白噪声加速度
      Q(0, 0) = qxy * dt3 / 3.0;
      Q(1, 1) = Q(0, 0);
      Q(3, 3) = qxy * dt;
      Q(4, 4) = Q(3, 3);
      Q(0, 3) = Q(3, 0) = qxy * dt2 / 2.0;
      Q(1, 4) = Q(4, 1) = Q(0, 3);

      // z 车心
      Q(2, 2) = qz * dt3 / 3.0;
      Q(5, 5) = qz * dt;
      Q(2, 5) = Q(5, 2) = qz * dt2 / 2.0;

      // yaw/omega：白噪声角加速度
      Q(6, 6) = qw * dt3 / 3.0;
      Q(7, 7) = qw * dt;
      Q(6, 7) = Q(7, 6) = qw * dt2 / 2.0;

      // 半径随机游走
      Q(8, 8) = cfg_.q_radius * cfg_.q_radius * dt;
      return Q;
    }

    void clamp_state()
    {
      const double sp = std::hypot(x_(3), x_(4));
      if (sp > kMaxSpeed)
      {
        x_(3) *= kMaxSpeed / sp;
        x_(4) *= kMaxSpeed / sp;
      }
      x_(5) = std::clamp(x_(5), -1.5, 1.5);
      x_(7) = std::clamp(x_(7), -kMaxOmega, kMaxOmega);
      x_(8) = std::clamp(x_(8), cfg_.min_radius, cfg_.max_radius);
      x_(6) = wrap(x_(6));
    }

    Config cfg_;
    Vec9 x_{Vec9::Zero()};
    Mat9 P_{Mat9::Identity()};
    bool initialized_{false};
    int last_index_{0};
  };
} // namespace training
