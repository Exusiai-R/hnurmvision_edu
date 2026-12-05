#pragma once
// ==================== 云台参考轨迹生成器（改动 I1）====================
//
// 背景
// ----
// 我们原来把云台当成"无惯性的跟随器"，用 P 控制算误差、再用 LPF + 分轴限速去压它。
// 对**匀速运动**的目标，P 控制有稳态误差：
//     e_ss = ω_target · τ,   τ ≈ dt / K = 31 ms / 0.45 ≈ 69 ms
// 靶车 0.785 m/s @ 3 m ⇒ ω ≈ 15°/s ⇒ e_ss ≈ 1.0°（≈53 mm）。
// 同济 sp_vision_25 的做法是直接把云台动力学写进 MPC，下发"0.5 s 后该到的角"。
//
// 仿真器的云台其实是什么模型（已读源码确认）
// ------------------------------------------
//   simulation/simulator/src/ros2/plugin.rs:
//     max_step     = gimbal_rotation_speed(2.5 rad/s) * dt
//     interpolation = clamp(max_step / angle_error, 0, 1)
//     rotation      = slerp(current, target, interpolation)
//
//   ⇒ **按最大角速度逼近指令角，没有惯性、不会过冲**。
//   所以这里不需要二阶模型（加速度上限），只需要：
//     ① 参考角 θ_ref 以 ≤ v_max 的速度推进（等价于原限速，但连续、不跳）
//     ② 下发 θ_ref + ω_ref·t_lead（**速度前馈**，补偿链路延迟）
//
// 为什么加 ω_ref·t_lead 就消除了滞后
// ----------------------------------
// 不带前馈：云台收到 θ_ref，按 2.5 rad/s 追；只要目标在动，θ_ref 一直在跑，
//           云台就永远落后 (ω_target / v_max)·一个固定相位。
// 带前馈  ：指令比 θ_ref 多走 ω_ref·t_lead，云台"提前"那么多，
//           匀速段正好抵消延迟；而 θ_ref 停下时 ω_ref→0，前馈自动消失，不会过冲。

#include <algorithm>
#include <cmath>

namespace training
{
  struct TrajGen
  {
    double theta{0.0}; // 参考角（rad）
    double omega{0.0}; // 参考角速度（rad/s）
    bool init{false};

    void reset(double th)
    {
      theta = th;
      omega = 0.0;
      init = true;
    }

    // 推进一个控制周期。target 是"本帧应该指向的角度"，vmax 是云台最大角速度。
    // wrap=true 时按最短圆周角处理（yaw）；pitch 用 false。
    void step(double target, double dt, double vmax, bool wrap)
    {
      if (!init)
        reset(target);
      if (dt <= 1e-6 || vmax <= 0.0)
        return;

      const double e = wrap ? std::remainder(target - theta, 2.0 * M_PI) : (target - theta);

      // 想一步到位，但受 vmax 限制 ⇒ 这就是"时间最优"的一步
      omega = std::clamp(e / dt, -vmax, vmax);
      theta += omega * dt;
      if (wrap)
        theta = std::remainder(theta, 2.0 * M_PI);

      // 收敛判定：误差与速度都很小 ⇒ 吸附，避免端点抖动
      if (std::abs(e) < 1e-4 && std::abs(omega) < 1e-3)
      {
        theta = target;
        omega = 0.0;
      }
    }

    // 下发角 = 参考角 + 速度前馈 × 提前时间
    double command(double lead_s) const
    {
      if (!init)
        return theta;
      return theta + omega * std::max(0.0, lead_s);
    }
  };
} // namespace training
