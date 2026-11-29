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

    // ---- 改动 B：提前量 EMA（跨帧）----
    // 提前量 = 视线角速度 × (τ + 环路滞后)，是慢变量；单独平滑，
    // 避免把速度估计噪声直接灌进伺服（Step A 不稳定的主因）。
    double yaw_lead_ema{0.0};   // 平滑后的提前量（rad）
    bool yaw_lead_init{false};
    double lead_dbg{0.0};       // 打点：本帧使用的提前量（rad）
    double omega_dbg{0.0};      // 打点：目标视线角速度（rad/s）

    // ---- 开火保持 ----
    TimePoint hold_until{};
    double hold_yaw{0.0};
    double hold_pitch{0.0};
    bool holding{false};

    void reset() { *this = AimPersistent{}; }
  };

  inline AimPersistent g_aim;
} // namespace training
