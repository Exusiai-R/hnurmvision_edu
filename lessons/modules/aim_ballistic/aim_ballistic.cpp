#include "aim_ballistic/aim_ballistic.hpp"

#include "aim_state.hpp"
#include "tuning.hpp"

#include <algorithm>
#include <chrono>

namespace training::aim_ballistic
{
  namespace
  {
    // 与 lesson05 原实现一致：drop 超过 10° 视为不合理（PNP 野值/坐标系错）。
    constexpr double kDropLimit = 10.0 * M_PI / 180.0;
    // t_lag 自动值的可信区间：太小补偿不足，太大系统性超前。
    constexpr double kLagMin = 0.10;
    constexpr double kLagMax = 0.60;
  } // namespace

  ProjectileParams make_projectile(double bullet_speed, TimePoint timestamp)
  {
    ProjectileParams pp;
    pp.v0 = bullet_speed; // 用 IO 层读到的真实初速
    pp.diameter = 0.017;  // 17 mm
    pp.mass = 0.0032;     // 3.2 g
    pp.Cd = 0.22516;      // 仿真配置里的球体阻力系数
    pp.rho = 1.225;
    pp.drag = g_ballistics_drag; // 开关（默认关，与仿真一致）
    pp.g = 9.8;

    // Δt₁：观测时刻 → 现在（讲义原文用 Clock::now() − timestamp）。
    {
      const auto now_tp = std::chrono::steady_clock::now();
      pp.latency = std::clamp(
          std::chrono::duration<double>(now_tp - timestamp).count(), 0.0, 0.5);
    }

    // 改动 B1：延迟预算补齐**执行侧**延迟（指令下发 + 开火机构）。
    // 原 pp.latency 只含"图像时刻 → 现在"的流水线延迟；真正命中时刻还要加上
    // 下发一帧与开火机构的时间，否则拦截解会系统性地少算约 50 ms。
    pp.latency = std::clamp(
        pp.latency + g_tune.lat_cmd_s + g_tune.lat_fire_s, 0.0, 0.6);
    return pp;
  }

  StaticSolution solve_static(const Eigen::Vector3d &p,
                              const ProjectileParams &pp)
  {
    StaticSolution out;
    // 只解**静止目标**弹道（drop 与 τ）。目标运动由角度 EKF 的
    // 角速度前馈补偿；深度噪声不再进弹道解算（也省掉一次求解，fps 回升）。
    out.sol = solve_aim(p, Eigen::Vector3d::Zero(), pp);
    out.ok = out.sol.ok;
    return out;
  }

  double drop_angle(const Eigen::Vector3d &p, const AimSolution &sol)
  {
    const double phi_target = std::atan2(p.z(), std::hypot(p.x(), p.y()));
    return sol.pitch - phi_target;
  }

  bool drop_reasonable(double drop)
  {
    return std::abs(drop) <= kDropLimit;
  }

  double shot_time0(TimePoint timestamp, const ProjectileParams &pp)
  {
    // t0 取"当前有效时刻" = 图像时刻 + 流水线/指令/开火延迟（pp.latency 已含）。
    return std::chrono::duration<double>(timestamp.time_since_epoch()).count() +
           pp.latency;
  }

  FireSolution solve_hit(const Eigen::Vector3d &p, const Eigen::Vector3d &v,
                         double t0_s, const ProjectileParams &pp)
  {
    // t_h = t0 + τ_f 的固定点迭代；云台转动时间 τ_g 只作输出（不进 t_h）。
    // 教训见 aim_solver.hpp 20261130_200600：τ_g 进 t_h 会形成正反馈。
    FireSolution fs = solve_fire_solution(
        p, v, t0_s, pp,
        g_tune.gimbal_wmax_yaw, g_tune.gimbal_amax_yaw,
        g_tune.gimbal_wmax_pitch, g_tune.gimbal_amax_pitch,
        g_tune.tau_settle,
        g_aim.last_t_hit);
    if (fs.ok)
      g_aim.last_t_hit = fs.t_hit;
    return fs;
  }

  double auto_t_lag(double dt, double alpha, double kp, double latency,
                    double manual)
  {
    // 环路滞后：默认随帧间隔自适应（GPU 后 43 fps ⇒ dt≈0.023 ⇒ t_lag≈0.34 s）。
    // 20261130_212008：固定 0.6 在 43 fps 下把有效提前量推到 0.31~0.46 s
    //（需要的是 0.17 s）⇒ 中段严重超前、端点因减速项抵消而显得落后。
    const double auto_lag =
        std::clamp(dt / (alpha * kp) + latency / kp, kLagMin, kLagMax);
    return (manual > 1e-3) ? manual : auto_lag;
  }

  double hit_horizon(const FireSolution &fs, const AimSolution &sol,
                     double t0_s)
  {
    // 参考外推时长：优先用固定点命中时刻（含飞行），否则退回 τ。
    const double t_hit_rel = fs.ok
                                 ? std::clamp(fs.t_hit - t0_s, 0.0, 0.6)
                                 : std::clamp(sol.tau, 0.0, 0.6);
    return std::clamp(t_hit_rel, 0.0, g_tune.ref_horizon_max);
  }
} // namespace training::aim_ballistic
