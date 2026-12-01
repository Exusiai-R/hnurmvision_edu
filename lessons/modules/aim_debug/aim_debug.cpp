#include "aim_debug/aim_debug.hpp"

#include "aim_state.hpp"
#include "debug_flags.hpp"
#include "tuning.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace training::aim_debug
{
  bool calib_step(double elev, Command &out)
  {
    if (!g_calib)
      return false;

    // ==================== 静态标定模式 ====================
    // 触发：按 c（main 里置 training::g_calib = true）
    // 逻辑：对 pitch 注入 +3° / −3° 的台阶，测量 elev 的稳态变化，
    //       直接算出【环路增益】与【符号】—— 不必再靠猜。
    //       预期：cmd 增大 ⇒ 光轴下压 ⇒ 目标在画面里"上移" ⇒ elev 增大
    //            所以正常闭环下 Δelev/Δcmd ≈ +1（同号 = 需要取反才能使误差收敛）
    //       同时记录"对准时的 gp"，作为零位参考。
    auto &step = g_aim.calib_step;
    auto &t_step = g_aim.calib_t;
    auto &gp0 = g_aim.calib_gp0;
    auto &elev0 = g_aim.calib_elev0;
    auto &gp_at = g_aim.calib_gp_at;
    auto &elev_at = g_aim.calib_elev_at;
    const auto now_tp = std::chrono::steady_clock::now();
    const double el = std::chrono::duration<double>(now_tp - t_step).count();

    Command c;
    c.control = true;
    c.shoot = false;
    c.yaw = g_gimbal_yaw; // 标定期间不动 yaw

    switch (step)
    {
    case 0: // 记录基准
      c.pitch = g_gimbal_pitch;
      if (el > 0.6)
      {
        gp0 = g_gimbal_pitch;
        elev0 = elev;
        step = 1;
        t_step = now_tp;
      }
      break;
    case 1: // +3°
      c.pitch = gp0 + 3.0 * M_PI / 180.0;
      if (el > 0.8)
      {
        gp_at = g_gimbal_pitch;
        elev_at = elev;
        std::printf("[calib] +3.0°  gp %.2f→%.2f  elev %.2f→%.2f  Δelev/Δcmd = %+.2f\n",
                    gp0, gp_at, elev0 * 180 / M_PI, elev_at * 180 / M_PI,
                    (elev_at - elev0) / (3.0 * M_PI / 180.0));
        step = 2;
        t_step = now_tp;
      }
      break;
    case 2: // 回基准
      c.pitch = gp0;
      if (el > 0.6)
      {
        step = 3;
        t_step = now_tp;
      }
      break;
    case 3: // −3°
      c.pitch = gp0 - 3.0 * M_PI / 180.0;
      if (el > 0.8)
      {
        gp_at = g_gimbal_pitch;
        elev_at = elev;
        std::printf("[calib] -3.0°  gp %.2f→%.2f  elev %.2f→%.2f  Δelev/Δcmd = %+.2f\n",
                    gp0, gp_at, elev0 * 180 / M_PI, elev_at * 180 / M_PI,
                    (elev_at - elev0) / (-3.0 * M_PI / 180.0));
        step = 4;
        t_step = now_tp;
      }
      break;
    default: // 回基准并结束
      c.pitch = gp0;
      if (el > 0.6)
      {
        std::printf("[calib] 结束：基准 gp=%.2f°  elev=%.2f°  对准误差=%.2f°\n",
                    gp0, elev0 * 180 / M_PI, elev0 * 180 / M_PI);
        std::printf("[calib] 判读：Δelev/Δcmd ≈ +1 ⇒ gp 与 elev 同向，"
                    "公式必须用 cmd = gp − elev；若为 −1 则用 cmd = gp + elev\n");
        std::fflush(stdout);
        g_calib = false;
        step = 0;
      }
      break;
    }
    out = c;
    return true;
  }

  void log_trace(const TraceLog &in)
  {
    if (!dbg::trace)
      return;

    // ==================== 改动 0：抖动诊断 ====================
    // 目的：把「上下抖动」拆成三项可判读的数，用来决定下一步改什么。
    //   elev     目标相对光轴的仰角偏差（°）
    //   d_elev   仰角的**变化率**（°/s）
    //   dz_pred  静止弹道命中点 − 当前瞄点 z（mm）＝ 外推把 z 推出去多少
    //   vz       滤波器输出的 z 速度（m/s）
    //   dp       俯仰指令的帧间差分（°/帧）
    auto &n = g_aim.trace_n;
    auto &prev_elev = g_aim.trace_prev_elev;
    auto &prev_t = g_aim.trace_prev_t;
    auto &has_prev = g_aim.trace_has_prev;
    auto &prev_pitch_cmd = g_aim.trace_prev_pitch_cmd;

    const double dz_pred =
        (in.sol_ok && in.sol_hit.allFinite()) ? (in.sol_hit.z() - in.p_z) * 1000.0
                                              : 0.0;
    const double dp = in.pitch_cmd - prev_pitch_cmd;

    if (has_prev)
    {
      const double dts =
          std::clamp(std::chrono::duration<double>(in.timestamp - prev_t).count(),
                     0.005, 0.50);
      const double d_elev = (in.elev - prev_elev) * 180.0 / M_PI / dts;
      if (++n % std::max(1, g_tune.aim_trace_every) == 0)
      {
        std::printf("[trace] elev=%+6.2f°  d_elev=%+7.1f°/s  "
                    "dz_pred=%+6.1f mm  vz=%+5.2f→%+5.2f  dp=%+5.2f°/帧  "
                    "lead=%+5.2f°  om=%+6.1f°/s  src=%s%s\n",
                    in.elev * 180.0 / M_PI, d_elev, dz_pred,
                    g_aim_vz_raw, g_aim_vz_used,
                    dp * 180.0 / M_PI,
                    g_aim.lead_dbg * 180.0 / M_PI,
                    g_aim.omega_dbg * 180.0 / M_PI,
                    g_aim_use_filtered ? "filt" : "raw",
                    g_aim_clamp_vz ? "" : " (z未限幅)");
        std::fflush(stdout);
      }
    }
    prev_elev = in.elev;
    prev_t = in.timestamp;
    prev_pitch_cmd = in.pitch_cmd;
    has_prev = true;
  }

  void log_aim(const AimLog &in)
  {
    // ---- 调试打点：一眼看出到底哪一步不对 ----
    if (!dbg::aim)
      return;

    static int n = 0;
    if (++n % 15 == 0)
    {
      std::printf("[aim] gy=%+7.2f gp=%+7.2f | pg=(%+5.2f,%+5.2f,%+5.2f) "
                  "pc=(%+5.2f,%+5.2f,%+5.2f) cam_ok=%d | "
                  "azim=%+6.2f baz=%+6.2f azp=%+6.2f lead=%+5.2f elev=%+6.2f drop=%+5.2f off=%+5.1f | "
                  "cmd=(%+7.2f,%+6.2f) om=%+6.1f°/s acc=%+.3f tf=%4.0fms th=%4.0fms shoot=%d\n",
                  in.gimbal_yaw * 180.0 / M_PI, in.gimbal_pitch * 180.0 / M_PI,
                  in.p.x(), in.p.y(), in.p.z(),
                  in.p_cam.x(), in.p_cam.y(), in.p_cam.z(),
                  in.cam_ok ? 1 : 0,
                  in.azim * 180.0 / M_PI, in.baz * 180.0 / M_PI,
                  in.az_pred * 180.0 / M_PI,
                  in.lead * 180.0 / M_PI,
                  in.elev * 180.0 / M_PI, in.drop * 180.0 / M_PI,
                  in.pitch_offset * 180.0 / M_PI,
                  in.cmd.yaw * 180.0 / M_PI, in.cmd.pitch * 180.0 / M_PI,
                  in.omega * 180.0 / M_PI, // 原来漏了弧度→度
                  in.acc,                  // CA 角加速度（标定用）
                  in.tau_f * 1000.0, in.t_hit_rel * 1000.0,
                  in.shoot ? 1 : 0);
      std::fflush(stdout);
    }
  }

  void log_fire(const aim_fire::Decision &d)
  {
    // 改动 F：门控打点——一眼看出是哪一条挡住了开火。
    if (!dbg::aim)
      return;

    static int nf = 0;
    if (++nf % 15 == 0)
    {
      std::printf("[fire] dir=%d(%.2f°) pitch=%d(%.2f°) conf=%d(%.2f°) "
                  "cmd=%d(%.2f°) sol=%d freeze=%d -> shoot=%d\n",
                  d.dir_ok ? 1 : 0, d.dir_v * 180.0 / M_PI,
                  d.pitch_ok ? 1 : 0, d.pitch_v * 180.0 / M_PI,
                  d.conf_ok ? 1 : 0, d.conf_v * 180.0 / M_PI,
                  d.cmd_ok ? 1 : 0, d.cmd_v * 180.0 / M_PI,
                  d.sol_ok ? 1 : 0, d.end_freeze ? 1 : 0,
                  d.shoot ? 1 : 0);
      std::fflush(stdout);
    }
  }
} // namespace training::aim_debug
