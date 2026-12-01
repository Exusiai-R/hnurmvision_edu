#pragma once
// ==================== 第五讲模块 1/4：弹道解算与命中时刻 ====================
// 职责（详见 stepC/lessons/modules/aim_ballistic/README.md）：
//   · ProjectileParams 组装（弹速、气动、流水线/指令/开火延迟）；
//   · 静止目标弹道（solve_aim）与纯重力 drop；
//   · 命中时刻固定点（solve_fire_solution）+ 上一帧 warm start；
//   · 伺服参考外推时长 t_ref 与环路滞后预算 t_lag。
//
// 不负责：云台伺服指令（aim_servo）、开火判定（aim_fire）、打点（aim_debug）。
// 依赖：include/ballistics.hpp、include/aim_solver.hpp、include/tuning.hpp。
//
// 行为约定：本模块只做纯计算 + 固定点 warm start 的跨帧回写
// （training::g_aim.last_t_hit），不改任何云台/开火状态。

#include "aim_solver.hpp"
#include "ballistics.hpp"
#include "types.hpp"

#include <Eigen/Dense>
#include <cmath>

namespace training::aim_ballistic
{
  // solve_aim 给出的静止目标弹道解。
  struct StaticSolution
  {
    bool ok{false};
    AimSolution sol;
  };

  // ==================== 弹道参数 ====================
  // 直接从仿真器模型读（simulation/simulator/config.toml）：
  //   speed=25.0, diameter=0.017, mass=0.0032
  //   [projectile.aerodynamics] enabled=false, Cd=0.22516, rho=1.225
  // pp.latency 的语义（改动 B1）：
  //   流水线（图像时刻 → 现在，钳 [0,0.5]）
  //   + 指令下发 lat_cmd_s + 开火机构 lat_fire_s，最后钳 [0,0.6]。
  ProjectileParams make_projectile(double bullet_speed, TimePoint timestamp);

  // 静止目标弹道：目标速度置零，只解 drop 与 τ。
  // （改动 U2：目标运动由角度 KF 的角速度前馈补偿，深度噪声不进弹道）
  StaticSolution solve_static(const Eigen::Vector3d &p, const ProjectileParams &pp);

  // 纯重力 drop = sol.pitch − 目标视线仰角 phi_target。
  // p 是"bearing + 慢深度"重建的位置，天然只有重力项。
  double drop_angle(const Eigen::Vector3d &p, const AimSolution &sol);

  // |drop| 是否在可信范围（≤ 10°）；超限时调用方沿用上次指令。
  bool drop_reasonable(double drop);

  // 当前有效时刻（与 TimePoint 同基准，s）= timestamp + pp.latency。
  double shot_time0(TimePoint timestamp, const ProjectileParams &pp);

  // 命中时刻固定点（改动 T）。
  // t_hit = t0 + τ_f（τ_g 只作为输出保留，见 aim_solver.hpp 的教训）；
  // warm start 与结果回写 training::g_aim.last_t_hit。
  FireSolution solve_hit(const Eigen::Vector3d &p, const Eigen::Vector3d &v,
                         double t0_s, const ProjectileParams &pp);

  // 环路滞后预算（t_lag）：
  //   manual > 1e-3  → 直接用 manual（旧行为，便于现场标定）
  //   否则           → clamp(dt/(αK) + latency/K, 0.10, 0.60)（随帧率自适应）
  double auto_t_lag(double dt, double alpha, double kp, double latency,
                    double manual);

  // 伺服参考外推时长：优先固定点命中时刻 fs.t_hit − t0_s，否则退回 τ，
  // 最后钳到 [0, ref_horizon_max]，防止大误差（换板/捕获）时把参考甩太远。
  double hit_horizon(const FireSolution &fs, const AimSolution &sol, double t0_s);
} // namespace training::aim_ballistic
