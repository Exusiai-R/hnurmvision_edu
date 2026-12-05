#pragma once
// ==================== 瞄准层的跨帧状态（改动 G3）====================
// 背景：lesson05 里曾有 **20 处函数级 `static`** 作为跨帧状态：
//   last_cmd / has_last / last_ok_t（保持上次指令）
//   step / t_step / gp0 / elev0（标定序列）
//   n / prev_elev / prev_t / has_prev / prev_pitch_cmd（[trace] 打点）
//   prev_yaw / prev_pitch / prev_t / valid / state_lock_frames（低通与限速）
//   hold_until / hold_yaw / hold_pitch / holding（开火保持）
//
// 问题：`static` 藏在函数里 ⇒
//   · 重启即丢、无法观测、无法在测试里重置；
//   · 同一个函数不能有两个实例；
//   · 与 `TrackingState` 的职责重叠却看不见。
//
// 现在收进这个结构体，并用 `training::g_aim` 全局暴露，
// 语义不变（仍是进程级单例），但**位置可见、可打印、可重置**。

#include <chrono>
#include <algorithm>
#include <cmath>

#include "types.hpp"

namespace training
{
  struct AimPersistent
  {
    // ---- 保持上次指令 ----
    Command last_cmd{};
    bool has_last{false};
    TimePoint last_ok_t{};

    // ---- 静态标定序列（c 键触发）----
    int calib_step{0};
    TimePoint calib_t{};
    double calib_gp0{0.0};
    double calib_elev0{0.0};
    double calib_gp_at{0.0};
    double calib_elev_at{0.0};

    // ---- [trace] 打点 ----
    int trace_n{0};
    double trace_prev_elev{0.0};
    TimePoint trace_prev_t{};
    bool trace_has_prev{false};
    double trace_prev_pitch_cmd{0.0};

    // ---- 低通 + 限速 ----
    double lpf_prev_yaw{0.0};
    double lpf_prev_pitch{0.0};
    TimePoint lpf_prev_t{};
    bool lpf_valid{false};
    int state_lock_frames{0};

    // ---- 改动 I1：轨迹生成器打点 ----
    double traj_dbg_yaw{0.0};   // 下发角（deg）
    double traj_dbg_omega{0.0}; // 参考角速度（deg/s）
    double traj_dbg_lead{0.0};  // 预留

    // ---- 改动 B：提前量打点（v3 遗留）----
    double lead_dbg{0.0};    // 打点：本帧使用的提前量（rad）
    double omega_dbg{0.0};   // 打点：目标视线角速度（rad/s）
    double az_pred_dbg{0.0}; // 打点：预测的相对方位（rad）
    double el_lead_dbg{0.0}; // 打点：pitch 提前量（rad）

    // ---- 改动 U2：角度 EKF（2 状态：角度 + 角速度）----
    // yaw 状态 = **世界方位**（云台下方/靶车运动都不影响它）；
    // pitch 状态 = **相对仰角**（相机系，与 cmd=gp−el−drop 同口径）。
    // 3 状态 CA（角度/角速度/角加速度）。改动 H2：
    // 2 状态 CV 的角速度在正弦运动里会滞后于真实角速度——目标加速时提前量不足
    // （弹着点落后）、减速时提前量过量（弹着点超前），表现为"偏离正前方时左右不对称、
    // 且随运动方向翻转"。加一个角加速度状态后，角速度能跟住 a=−ω²x 的相位。
    struct AngleKFState
    {
      double a{0.0}; // 角度（rad）
      double d{0.0}; // 角速度（rad/s）
      double c{0.0}; // 角加速度（rad/s²）
      double t{0.0}; // 上次更新时刻（s）
      double P00{0.0}, P01{0.0}, P02{0.0}, P11{0.0}, P12{0.0}, P22{0.0};
      bool init{false};
    };
    AngleKFState kf_yaw;
    AngleKFState kf_pitch;
    double last_t_hit{0.0};  // 改动 T：上一帧的命中时刻（固定点 warm start）
    double conf_dbg{0.0};    // 改动 F：开火置信度（角度 KF 角度不确定度，rad）
    TimePoint last_shot_t{}; // 改动 F：临时连发用的上次击发时刻

    // （v6.2）提前量整形已整体回退到 v5.1 的线性形式：任何"收缩提前量"的做法
    // 都会让云台在大部分状态滞后（用户实测"云台被降速"）。

    // ---- 临时门限（低速下停转）----
    bool slow_hold{false};

    // ---- 开火保持 ----
    TimePoint hold_until{};
    double hold_yaw{0.0};
    double hold_pitch{0.0};
    bool holding{false};

    void reset() { *this = AimPersistent{}; }
  };

  inline AimPersistent g_aim;

  // XM3：CA 预测装甲点（独立控制链用）
  inline Eigen::Vector3d g_ca_armor_current_gimbal{Eigen::Vector3d::Zero()};
  inline Eigen::Vector3d g_ca_armor_pred_gimbal{Eigen::Vector3d::Zero()};
  inline Eigen::Vector3d g_ca_armor_pred_cam{Eigen::Vector3d::Zero()};
  inline Eigen::Vector3d g_ca_armor_vel_gimbal{Eigen::Vector3d::Zero()};
  inline bool g_ca_control_valid{false};
  inline Eigen::Vector3d g_ca_control_delta{Eigen::Vector3d::Zero()};

  // 标准 2 状态卡尔曼（角度 + 角速度），随机游走角速度模型。
  // q: 角加速度噪声（rad²/s³）；r: 角度量测噪声方差（rad²）。
  // q 现在是**加加速度（jerk）的功率谱**（rad²/s⁵），与原 2 状态模型的
  // "角加速度功率谱"量纲不同，数值需要重新标定（默认值见 tuning.hpp 注释）。
  inline void angle_kf_update(AimPersistent::AngleKFState &kf, double z,
                              double now_s, double q, double r)
  {
    if (!kf.init)
    {
      kf.a = z;
      kf.d = 0.0;
      kf.c = 0.0;
      kf.t = now_s;
      kf.P00 = r;
      kf.P01 = 0.0;
      kf.P02 = 0.0;
      kf.P11 = 0.01; // 初始角速度方差 (0.1 rad/s)²
      kf.P12 = 0.0;
      kf.P22 = 0.25; // 初始角加速度方差 (0.5 rad/s²)²
      kf.init = true;
      return;
    }
    // 角度展开：把量测拉到当前估计附近，避免 ±π 跳变被当成真实运动
    z += 2.0 * M_PI * std::round((kf.a - z) / (2.0 * M_PI));
    const double dt = std::clamp(now_s - kf.t, 0.005, 0.20);
    kf.t = now_s;
    const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt, dt5 = dt4 * dt;
    // predict: a' = a + d·dt + ½c·dt², d' = d + c·dt, c' = c
    kf.a += kf.d * dt + 0.5 * kf.c * dt2;
    kf.d += kf.c * dt;
    // P' = F P Fᵀ + Q（F = [[1,dt,dt²/2],[0,1,dt],[0,0,1]]）
    const double P00 = kf.P00 + 2.0 * dt * kf.P01 + dt2 * kf.P11 +
                       2.0 * dt2 * kf.P02 + 2.0 * dt3 * kf.P12 +
                       0.25 * dt4 * kf.P22 + q * dt5 / 20.0;
    const double P01 = kf.P01 + dt * kf.P11 + dt * kf.P02 +
                       1.5 * dt2 * kf.P12 + 0.5 * dt3 * kf.P22 + q * dt4 / 8.0;
    const double P02 = kf.P02 + dt * kf.P12 + 0.5 * dt2 * kf.P22 + q * dt3 / 6.0;
    const double P11 = kf.P11 + 2.0 * dt * kf.P12 + dt2 * kf.P22 + q * dt3 / 3.0;
    const double P12 = kf.P12 + dt * kf.P22 + q * dt2 / 2.0;
    const double P22 = kf.P22 + q * dt;
    // update（H = [1,0,0]）
    const double S = P00 + r;
    const double y = z - kf.a;
    const double K0 = P00 / S, K1 = P01 / S, K2 = P02 / S;
    kf.a += K0 * y;
    kf.d += K1 * y;
    kf.c += K2 * y;
    kf.P00 = P00 - K0 * P00;
    kf.P01 = P01 - K0 * P01;
    kf.P02 = P02 - K0 * P02;
    kf.P11 = P11 - K1 * P01;
    kf.P12 = P12 - K1 * P02;
    kf.P22 = P22 - K2 * P02;
  }
} // namespace training
