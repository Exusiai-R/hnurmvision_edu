#pragma once
// ==================== 命中时刻固定点求解（参考 Ran_AutoFire 的延迟分层）====================
//
// 问题：命中时刻 t_h 与发射角 q_cmd 互相依赖——
//   · 云台转到 q_cmd 需要 tau_g(q_cmd)；
//   · 弹丸飞到命中点需要 tau_f(q_cmd, p_h)；
//   · 而 q_cmd 又取决于 t_h 时刻的目标位置 p_h = p_t(t_h)。
// 这不是死锁，而是 t_h = f(t_h) 的固定点：把 t_h 当唯一未知量，其他量都表示成
// t_h 的函数，带阻尼迭代 3~5 次即可收敛（目标速度有界 ⇒ 收缩映射）。
//
// 本实现：
//   t_h = t0 + tau_g(q_cmd) + tau_f(p_t(t_h))
//   其中 q_cmd, tau_f = B(p_t(t_h)) 由 solve_aim（重力+阻力）给出；
//   tau_g 用"梯形速度模型 + 稳定时间"估计（含加减速），也可换成实测查表。
//
// 时间基准：t0 必须是**当前有效时刻**（图像时间戳 + 流水线/推理/传输延迟），
// 由调用方传入；本函数只管相对时间。

#include "ballistics.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace training
{
  struct FireSolution
  {
    bool ok{false};
    bool converged{false};
    double t_hit{0.0};    // 命中时刻（与 t0 同基准，s）
    double t_launch{0.0}; // 发射时刻（= t_hit − tau_f）
    double tau_f{0.0};    // 弹丸飞行时间（s）
    double tau_g{0.0};    // 云台转动时间（s，含稳定）
    double yaw{0.0};      // 发射方位（相对云台 x 轴，rad）
    double pitch{0.0};    // 发射仰角（相对云台 x 轴，rad）
    double dq_yaw{0.0};   // 云台需要转过的方位角（相对当前指向）
    double drop{0.0};     // 重力+阻力造成的抬升角（rad）
    Eigen::Vector3d p_hit{Eigen::Vector3d::Zero()}; // 击打点（云台系，t0 时刻）
    int iters{0};
  };

  // 云台从 |dq| 转到位的保守时间：
  //   dq < wmax²/amax : t = 2·sqrt(dq/amax)          （三角形速度曲线）
  //   否则            : t = dq/wmax + wmax/amax       （梯形速度曲线）
  // 再加稳定时间 settle（对准误差进入死区所需的时间）。
  inline double gimbal_slew_time(double dq, double wmax, double amax, double settle)
  {
    dq = std::abs(dq);
    if (dq < 1e-6)
      return settle;
    if (wmax <= 1e-3)
      return settle;
    double t = 0.0;
    if (amax > 1e-3 && dq < wmax * wmax / amax)
      t = 2.0 * std::sqrt(dq / amax);
    else
      t = dq / wmax + (amax > 1e-3 ? wmax / amax : 0.0);
    return t + settle;
  }

  // 固定点迭代求命中时刻。
  //   p0, v0 : t0 时刻目标在**云台系**的位置/速度（v0 已做过物理钳位）
  //   t0     : 当前有效时刻（s）
  //   pp     : 弹道参数（v0/drag/g/latency；latency 不再用于外推，由固定点代替）
  //   wy/ay  : 云台偏航轴的有效最大角速度/角加速度
  //   wp/ap  : 俯仰轴的有效最大角速度/角加速度（比偏航慢得多，必须分开）
  //   warm_t : 上一帧的 t_hit（滚动预测的初值；<=0 表示不用）
  inline FireSolution solve_fire_solution(
      const Eigen::Vector3d &p0, const Eigen::Vector3d &v0, double t0,
      const ProjectileParams &pp,
      double wy, double ay, double wp, double ap, double settle,
      double warm_t = 0.0,
      int max_iters = 10, double eps = 0.004, double damp = 0.6)
  {
    FireSolution fs;
    (void)wp; // 俯仰轴限速暂不建模（安装角使绝对 pitch 不可用；稳态俯仰已在位）
    (void)ap;
    const double r0 = p0.norm();
    if (r0 < 0.5 || pp.v0 < 1.0 || !p0.allFinite() || !v0.allFinite())
      return fs;

    double t_h = (warm_t > t0 && warm_t < t0 + 0.8)
                     ? warm_t
                     : t0 + std::clamp(r0 / pp.v0, 0.01, 0.4);
    double tau_f = std::clamp(r0 / pp.v0, 0.01, 0.4);
    double tau_g = 0.0;

    for (int k = 0; k < max_iters; ++k)
    {
      const double dt_h = std::clamp(t_h - t0, 0.0, 0.8);
      const Eigen::Vector3d p_h = p0 + v0 * dt_h;

      // 弹道解算：从原点（枪口）打到 p_h，返回发射角与飞行时间
      const AimSolution s = solve_aim(p_h, Eigen::Vector3d::Zero(), pp);
      if (!s.ok)
        return fs;

      // 云台转动时间：**只用偏航残差**。
      // ★ 20261129_224403 的教训：这里曾用 s.yaw/s.pitch 的**绝对值**当转角，
      //   而 s.pitch 含相机相对云台体的 25° 安装角 ⇒ τ_g 被算成 ~2.9 s，
      //   th 达到 3 s，伺服参考被钳到上限、系统性多给 ω·0.1 s 的提前量
      //   （2.6 m 处约 80 mm）⇒ 弹丸从装甲板侧面掠过。
      //   s.yaw 的绝对值是"相对云台 x 轴"的方位，稳态下（云台已指向拦截点）≈0，
      //   只有在捕获/大偏差时才大——正是我们要的"需要转多少"。
      //   俯仰：25° 安装角使绝对 pitch 不可用；稳态俯仰已在位，故只计稳定时间。
      const double tg_y = gimbal_slew_time(s.yaw, wy, ay, 0.0);
      tau_g = tg_y + settle;
      tau_f = s.tau;
      fs.dq_yaw = s.yaw;

      // ★ 20261130_200600 的教训：t_h 里加 tau_g 会形成"跟踪残差→τ_g→t_h→更大的
      //   发射角→更大的 τ_g"的正反馈——实测 th 从 174 ms 涨到 400 ms，
      //   固定点算出的发射方向偏离光轴 10°+，开火门控 dir 通过率从 55% 掉到 4%，
      //   fs.ok 大部分为 false ⇒ 击发很少、dps 从 40 掉到 29。
      //   讲义第五讲明确：τ_g 决定"云台能不能跟上"，不属于提前量。
      //   因此 t_h = t0 + tau_f（tau_g 只作为输出保留，供显示/限速判断）。
      const double t_new = t0 + tau_f;
      fs.yaw = s.yaw;
      fs.pitch = s.pitch;
      fs.p_hit = p_h;
      fs.drop = s.pitch - std::atan2(p_h.z(), std::hypot(p_h.x(), p_h.y()));
      fs.tau_f = tau_f;
      fs.tau_g = tau_g;
      fs.iters = k + 1;

      if (std::abs(t_new - t_h) < eps)
      {
        t_h = t_new;
        fs.converged = true;
        break;
      }
      t_h += damp * (t_new - t_h);
    }

    fs.t_hit = t_h;
    fs.t_launch = t_h - fs.tau_f;
    fs.ok = fs.p_hit.allFinite() && fs.tau_f > 0.0 && fs.tau_f < 0.6 &&
            std::abs(fs.yaw) < 1.2 && std::abs(fs.pitch) < 1.0;
    return fs;
  }
} // namespace training
