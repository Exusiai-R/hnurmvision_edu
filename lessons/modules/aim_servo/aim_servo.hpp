#pragma once
// ==================== 第五讲模块 2/4：伺服指令生成 ====================
// 职责（详见 stepC/lessons/modules/aim_servo/README.md）：
//   · 目标相对光轴的角度（原始 PnP + 像素 bearing，改动 U1/U2）；
//   · 角度 KF（CA：角度/角速度/角加速度）更新与开火置信度；
//   · 参考角 = 目标未来世界方位；提前量 = d·T + ½·scale·c·T²；
//   · 偏航死区（不冻结，按 KF 角速度延续）、增益、俯仰指令；
//   · 参考轨迹生成 / 低通 / 分轴限速 / 俯仰冻结（改动 I1）；
//   · 丢目标时"保持上次指令"（避免 IO 层 control=false 把云台回正）。
//
// 不负责：弹道解算（aim_ballistic）、开火门控与开火锁角（aim_fire）、打点（aim_debug）。
// 依赖：include/aim_state.hpp、include/ballistics.hpp、include/tuning.hpp、include/traj_gen.hpp。
//
// 行为约束：本模块只写 g_aim 的伺服/滤波/打点字段，
// 不改 g_aim.last_cmd/has_last/last_ok_t（那是 lesson05 的编排职责）。

#include "aim_state.hpp"
#include "ballistics.hpp"
#include "traj_gen.hpp"
#include "tuning.hpp"
#include "types.hpp"

#include <Eigen/Dense>
#include <chrono>
#include <cmath>

namespace training::aim_servo
{
  // 目标相对光轴的角度（rad）。
  //   azim/elev : 原始 PnP 相机系算出的偏差（图像右为正 ⇒ 偏航需减小）
  //   baz/bel   : 伺服实际使用的量测；像素 bearing 可用时优先（改动 U1）
  struct Measure
  {
    double azim{0.0};
    double elev{0.0};
    double baz{0.0};
    double bel{0.0};
  };

  // 丢目标 / 无解 / 参数非法时沿用上次指令：
  //   · 重置角度 KF（避免重新捕获后沿用旧角度/角速度）；
  //   · 0.5 s 内有上次指令 → 保持指向但 shoot=false；
  //   · 真的丢了 → 方位保持、俯仰回水平位（反馈 +25° ⇔ 指令 +25°，见原注释）。
  Command hold_last();

  // 低速停转：目标速度低于阈值时，命令=当前云台角，shoot=false。
  // 与 hold_last 不同：不重置角度 KF，不回到水平位。
  Command hold_still();
  // 回差门限：speed<enter 进入 hold，speed>exit 退出。
  // 启用/关闭由 tuning.slow_hold_enable 控制；状态存 g_aim.slow_hold。
  bool slow_hold_gate(double speed);

  // 计算目标相对光轴的角度（含死区与 25° 可信范围钳位）。
  Measure measure(const Eigen::Vector3d &p);

  // 角度 KF 更新：
  //   yaw 状态 = 世界方位 az_w = 云台方位 + 相对方位（图像时刻姿态）；
  //   pitch 状态 = 相对仰角 bel（只平滑，不做速率前馈）。
  // 同时写开火置信度 g_aim.conf_dbg = √(P00_yaw + P00_pitch)。
  void update_filters(const Measure &m, TimePoint timestamp);

  // 控制周期 dt（s）：基于 g_aim.lpf_prev_t，首帧 0.03，钳 [0.005, 0.20]。
  // 同时用于 t_lag 自适应（aim_ballistic::auto_t_lag）与死区速度前馈。
  double control_dt(TimePoint timestamp);

  // 角度 EKF（CA）→ 提前量 → 参考角 → 死区/增益 → 俯仰指令。
  //   drop  : 纯重力抬升角（aim_ballistic::drop_angle）
  //   t_ref : 参考外推时长（aim_ballistic::hit_horizon）
  //   t_lag : 环路滞后补偿（aim_ballistic::auto_t_lag）
  Command make_command(double drop, double t_ref, double t_lag,
                       TimePoint timestamp);

  // 参考轨迹生成器（改动 I1）：低通 + 分轴限速 + 速度前馈；
  // 含俯仰冻结（静止靶锁定）。traj_enable=false 时退回旧的 LPF+限速。
  //   elev : 目标相对光轴仰角（rad），用于俯仰冻结判定
  Command shape(Command cmd, double elev, TimePoint timestamp);
} // namespace training::aim_servo
