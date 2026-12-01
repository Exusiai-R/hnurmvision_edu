#pragma once
// ==================== 第五讲模块 4/4：打点与标定 ====================
// 职责（详见 stepC/lessons/modules/aim_debug/README.md）：
//   · [trace] 抖动诊断（elev / d_elev / dz_pred / vz / dp / lead / om / src）；
//   · [aim]   云台角、目标偏差、弹道补偿、最终指令（每 15 帧）；
//   · [fire]  六条件门控逐项数值（每 15 帧）；
//   · 静态标定序列（c 键）：俯仰 ±3° 台阶，测 Δelev/Δcmd 定环路增益与符号。
//
// 不负责：任何控制决策（只读 + 标定模式）。日志格式必须与重构前逐字节一致。
// 依赖：include/debug_flags.hpp、include/aim_state.hpp、include/tuning.hpp、
//       aim_fire.hpp（门控结果结构体）。

#include "aim_fire/aim_fire.hpp"
#include "ballistics.hpp"
#include "types.hpp"

#include <Eigen/Dense>

namespace training::aim_debug
{
  // [trace] 的逐帧输入（其余量从 g_aim / 全局读）。
  struct TraceLog
  {
    double elev{0.0};   // 目标相对光轴仰角（rad，原始 PnP）
    TimePoint timestamp{};
    double pitch_cmd{0.0};
    bool sol_ok{false};
    Eigen::Vector3d sol_hit{Eigen::Vector3d::Zero()}; // 静止目标弹道解命中点
    double p_z{0.0};    // 当前瞄点 z（云台系，m）
  };

  // [aim] 的运行值（与重构前 printf 的参数一一对应）。
  struct AimLog
  {
    double gimbal_yaw{0.0};
    double gimbal_pitch{0.0};
    Eigen::Vector3d p{Eigen::Vector3d::Zero()};     // pg（云台系）
    Eigen::Vector3d p_cam{Eigen::Vector3d::Zero()}; // pc（相机系）
    bool cam_ok{false};
    double azim{0.0};
    double baz{0.0};
    double az_pred{0.0};
    double lead{0.0};
    double elev{0.0};
    double drop{0.0};
    double pitch_offset{0.0};
    Command cmd;
    double omega{0.0};
    double acc{0.0};
    double tau_f{0.0};
    double t_hit_rel{0.0};
    bool shoot{false};
  };

  // 静态标定模式（g_calib 为 true 时由 lesson05 在伺服之前调用）。
  // 返回 true 表示本帧应直接下发 out；默认步完成后会把 g_calib 置 false。
  bool calib_step(double elev, Command &out);

  // 三个打点入口；各自内部有 dbg 开关与分频计数（与原实现一致）。
  void log_trace(const TraceLog &in);
  void log_aim(const AimLog &in);
  void log_fire(const aim_fire::Decision &d);
} // namespace training::aim_debug
