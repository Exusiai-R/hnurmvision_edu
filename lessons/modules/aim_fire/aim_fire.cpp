#include "aim_fire/aim_fire.hpp"

#include "aim_state.hpp"
#include "tuning.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace training::aim_fire
{
  namespace
  {
    // 开火锁角保持时间（原 lesson05 的 150 ms）。
    constexpr auto kHoldAfterFire = std::chrono::milliseconds(150);
  } // namespace

  void apply_hold(Command &cmd, TimePoint now)
  {
    if (g_aim.holding && now < g_aim.hold_until)
    {
      // 改动 H：锁角期间不再冻结，按角度 KF 的角速度继续旋转。
      // 原来 150 ms 内指令完全不动，连发（~10 Hz）时云台几乎一直冻结 ⇒ 一顿一顿。
      const auto hold_t0 = g_aim.hold_until - kHoldAfterFire;
      const double dt_lock =
          std::chrono::duration<double>(now - hold_t0).count();
      cmd.yaw = std::remainder(
          g_aim.hold_yaw + g_aim.omega_dbg * dt_lock, 2.0 * M_PI);
      cmd.pitch = g_aim.hold_pitch;
    }
    else
    {
      g_aim.holding = false;
    }
  }

  Decision evaluate(const Command &cmd, const FireSolution &fs, double elev,
                    double drop)
  {
    // ==================== 改动 F：开火门控（物理判据）====================
    // 旧判据 |cmd−反馈| < 0.5° 在匀速跟踪时永远不满足（稳态 cmd−gy = K·e ≈1.7°），
    // 实测 20261130_001158 整轮 0 次击发。改为直接判断"现在开火能不能打中"：
    //   ① 偏航：发射方向相对光轴的残差 |fs.yaw|（稳态≈0；瞬态大 ⇒ 不发）
    //   ② 俯仰：相机系残差 |elev + drop − pitch_offset|（稳态≈0；避开 25° 安装角）
    //   ③ 置信度：角度 KF 的角度不确定度 √P00（量测失效/发散时不发）
    //   ④ 伺服粗检：|cmd−反馈| < 3°（防止指令还没执行就发）
    //   ⑤ 解有效性：固定点收敛、飞行时间在范围内
    //   ⑥ 可选端点冻结（fire_end_freeze_rate>0 生效）
    Decision d;

    const double fire_tol = g_tune.fire_dir_tol_deg * M_PI / 180.0;
    d.dir_ok = std::abs(fs.yaw) < fire_tol;
    d.dir_v = fs.yaw;

    const double pitch_res = std::abs(elev + drop - g_pitch_offset);
    d.pitch_ok = pitch_res < g_tune.fire_pitch_res_tol_deg * M_PI / 180.0;
    d.pitch_v = pitch_res;

    d.conf_ok = g_aim.conf_dbg < g_tune.fire_conf_tol_deg * M_PI / 180.0;
    d.conf_v = g_aim.conf_dbg;

    const double dyaw = std::remainder(cmd.yaw - g_gimbal_yaw, 2.0 * M_PI);
    const double dpitch = cmd.pitch - g_gimbal_pitch;
    const double cmd_tol = g_tune.fire_cmd_tol_deg * M_PI / 180.0;
    d.cmd_ok = std::abs(dyaw) < cmd_tol && std::abs(dpitch) < cmd_tol;
    d.cmd_v = std::abs(dyaw);

    d.sol_ok = fs.ok && fs.converged && fs.tau_f > 0.02 &&
               fs.tau_f < g_tune.fire_max_flight_s;

    const double freeze_rate = g_tune.fire_end_freeze_rate;
    d.end_freeze = freeze_rate > 1e-6 && g_motion == 1 &&
                   std::abs(g_aim.omega_dbg) < freeze_rate;

    d.shoot = d.dir_ok && d.pitch_ok && d.conf_ok && d.cmd_ok && d.sol_ok &&
              !d.end_freeze;

    // 临时测试：固定频率连发（fire_test_hz>0 时绕过 ①~④，只要求有目标/有解）。
    const double test_hz = g_tune.fire_test_hz;
    if (test_hz > 1e-3)
    {
      const auto now_tp = std::chrono::steady_clock::now();
      auto &last = g_aim.last_shot_t;
      const bool first = (last.time_since_epoch().count() == 0);
      const double dt_shot = first ? 1.0
                                   : std::chrono::duration<double>(now_tp - last)
                                         .count();
      if (first || dt_shot > 1.0 / test_hz)
      {
        d.shoot = fs.ok; // 只要求有有效解，不再看角度/置信度
        last = now_tp;
      }
      else
      {
        d.shoot = false;
      }
    }
    return d;
  }

  void update_hold(const Command &cmd, TimePoint now)
  {
    if (cmd.shoot && !g_aim.holding)
    {
      g_aim.holding = true;
      g_aim.hold_yaw = cmd.yaw;
      g_aim.hold_pitch = cmd.pitch;
      g_aim.hold_until = now + kHoldAfterFire;
    }
  }
} // namespace training::aim_fire
