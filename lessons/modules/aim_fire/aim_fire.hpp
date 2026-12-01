#pragma once
// ==================== 第五讲模块 3/4：开火门控与开火锁角 ====================
// 职责（详见 stepC/lessons/modules/aim_fire/README.md）：
//   · 六条件门控（改动 F）：方向 / 俯仰残差 / 置信度 / 伺服粗检 / 解有效 / 端点冻结；
//   · 临时连发测试模式（fire_test_hz>0 时绕过 ①~④，只要求有有效固定点解）；
//   · 开火锁角 150 ms：按角度 KF 角速度继续旋转（改动 H，不再冻结）。
//
// 不负责：伺服指令本身（aim_servo）、弹道解算（aim_ballistic）、打点（aim_debug）。
// 依赖：include/aim_state.hpp、include/ballistics.hpp、include/tuning.hpp、aim_solver.hpp。
//
// ★ 行为约束：apply_hold / update_hold 必须使用**同一个** now（原 lesson05
//   在开火作用域起始处取一次 now_tp，既用于锁角判定，也用于 hold_until）。

#include "aim_solver.hpp"
#include "ballistics.hpp"
#include "types.hpp"

namespace training::aim_fire
{
  // 门控的逐项结果（供 [fire] 打点与单元测试；数值单位 rad）。
  struct Decision
  {
    bool shoot{false};
    bool dir_ok{false};     // ① |fs.yaw| < fire_dir_tol
    bool pitch_ok{false};   // ② |elev + drop − offset| < fire_pitch_res_tol
    bool conf_ok{false};    // ③ √P00 < fire_conf_tol
    bool cmd_ok{false};     // ④ |cmd − 反馈| < fire_cmd_tol
    bool sol_ok{false};     // ⑤ 固定点解有效、τ_f 在范围内
    bool end_freeze{false}; // ⑥ 端点冻结（可选）
    double dir_v{0.0};      // fs.yaw
    double pitch_v{0.0};    // |elev + drop − offset|
    double conf_v{0.0};     // √P00
    double cmd_v{0.0};      // |cmd.yaw − gy|
  };

  // 开火锁角：shoot 后 150 ms 内保持指向；不再冻结，按 KF 角速度继续旋转
  // （cmd.yaw = hold_yaw + ω·Δt，俯仰保持）。now 由调用方提供（作用域起始时刻）。
  void apply_hold(Command &cmd, TimePoint now);

  // 六条件门控 + 临时连发。内部在连发模式分支里自行取一次 now（与原实现一致）。
  //   elev : 目标相对光轴仰角（PnP，rad）；drop : 纯重力抬升角（rad）
  Decision evaluate(const Command &cmd, const FireSolution &fs, double elev,
                    double drop);

  // 本帧 shoot=true 且当前不在锁角中 → 记录锁角起点（hold_until = now + 150 ms）。
  void update_hold(const Command &cmd, TimePoint now);
} // namespace training::aim_fire
