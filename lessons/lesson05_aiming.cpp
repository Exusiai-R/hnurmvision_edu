#include "lessons.hpp"

#include "aim_state.hpp"
#include "ballistics.hpp"
#include "debug_flags.hpp"

#include "aim_ballistic/aim_ballistic.hpp"
#include "aim_debug/aim_debug.hpp"
#include "aim_fire/aim_fire.hpp"
#include "aim_servo/aim_servo.hpp"
#include "pipeline_trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>

namespace training
{
  // 第五讲：弹道解算（薄编排层）
  //
  // 本文件只保留「公开入口 + 模块组装」，具体实现在 lessons/modules/：
  //   aim_ballistic  弹道参数 / 静止目标解 / 固定点命中时刻 / t_lag、t_ref 预算
  //   aim_servo      角度 KF / 提前量 / 死区与增益 / 俯仰指令 / 参考轨迹整形
  //   aim_fire       六条件开火门控 / 临时连发 / 150 ms 开火锁角
  //   aim_debug      [trace] / [aim] / [fire] 打点与 c 键静态标定
  //
  // 输入格式：
  //   target       : const Target&；position 单位 m，velocity 单位 m/s，二者均采用
  //                  第四讲规定的 x 向前、y 向左、z 向上坐标系。
  //                  装甲板与能量机关共用该结构，区别只在于第四讲怎么算出它。
  //   timestamp    : TimePoint，target 对应的图像时刻，用于计算预测时间。
  //   bullet_speed : double，弹丸初速度，单位 m/s，必须为有限正数。
  //
  // 输出格式：
  //   Command：
  //   - control : true 表示请求云台跟随；无法产生安全解时必须为 false；
  //   - shoot   : true 表示请求发射，最终仍受 IO 层 allow_fire 和有效性门控；
  //   - yaw     : 世界/IMU 参考系下的绝对偏航角，单位 rad；
  //   - pitch   : 世界/IMU 参考系下的绝对俯仰角，单位 rad。
  //
  // 验收：仿真器完成静止靶、平移靶任务。
  //
  // 打符额外注意：
  //   能量机关是圆周运动，目标点在 t_flight 内会转过 ω·t_flight，
  //   所以 position 应当由第四讲**已经预测到击打时刻**再传进来；
  //   也可以在这里用 velocity 做线性外推，但圆周运动下线性外推误差较大。
  namespace
  {
  Command lesson05_aiming_legacy(const Target &target, TimePoint timestamp,
                                 double bullet_speed)
  {
    // 参数校验：弹速必须是有限正数。
    // 保持上次指令（关键）：IO 层在 control=false 时会下发 yaw=0/pitch=0，
    // 等于命令云台立刻回正；"有解→无解→有解"会让云台猛甩。
    if (!(bullet_speed > 1.0) || !std::isfinite(bullet_speed))
      return aim_servo::hold_last();

    // ---- 弹道参数：直接从仿真器模型读（延迟预算见 aim_ballistic）----
    const ProjectileParams pp =
        aim_ballistic::make_projectile(bullet_speed, timestamp);

    // ---- 解算输入：角度优先架构（改动 U2）----
    // 关键：用**云台系**的目标位置（lesson04 写入，未经世界系变换），
    // 解出的角度是相对云台当前指向的增量，再叠加当前云台角输出绝对角。
    // solve_aim 约定 x 轴 = 正前方；相机系是 z 朝前，直接传 p_cam 会算错。
    // 优先用"bearing + 慢深度"重建的位置：只用像素方向与慢深度，
    // 不带 PnP 深度双峰噪声。
    Eigen::Vector3d p = g_target_clean_valid
                            ? g_target_clean_gimbal
                            : (g_target_gimbal_valid ? g_target_gimbal
                                                     : target.position);

    // 速度：用 lesson04 从**世界系速度**旋回云台系的值。
    // 不能用"相机系 6 帧拟合"——云台一转，p_cam 跟着变，拟合出来的是
    // 云台角速度而不是目标速度。
    Eigen::Vector3d v =
        g_target_gimbal_valid ? g_target_gimbal_vel : target.velocity;

    // ==================== 改动 C：纵向速度限幅 ====================
    // 平移靶在仿真器里只做**横向**摆动，真值 vz ≡ 0；而实测 |vz| p90 有
    // 0.78~2.55 m/s。solve_aim 会沿 v 外推 (τ + latency) ≈ 0.25 s，vz 噪声
    // 经外推放大约 4 倍 ⇒ 上下抖动。只砍 z，横向速度保持不动。
    g_aim_vz_raw = v.z();
    if (g_aim_clamp_vz)
      v.z() = std::clamp(v.z(), -g_aim_vz_limit, g_aim_vz_limit);
    g_aim_vz_used = v.z();

    // 物理上限保护：地面机器人不可能超过 6 m/s。
    const double vn = v.norm();
    if (vn > 6.0)
      v *= 6.0 / vn;

    // 目标太近：不给解。
    if (p.norm() < 0.5 || std::hypot(p.x(), p.y()) < 0.30)
      return aim_servo::hold_last();

    // ---- 静止目标弹道（drop 与 τ）----
    // 目标运动由角度 EKF 的角速度前馈补偿；深度噪声不再进弹道解算。
    const aim_ballistic::StaticSolution shot =
        aim_ballistic::solve_static(p, pp);
    if (!shot.ok)
      return aim_servo::hold_last();

    // ---- 目标相对光轴的角度（原始 PnP + 像素 bearing）----
    const aim_servo::Measure meas = aim_servo::measure(p);

    // ---- 静态标定模式（c 键）：本帧只跑台阶，不进入控制 ----
    if (training::g_calib)
    {
      Command calib_cmd;
      if (aim_debug::calib_step(meas.elev, calib_cmd))
        return calib_cmd;
    }

    // 弹道补偿：**纯重力 drop**。p 已是"bearing + 慢深度"重建的位置，
    // 天然只有重力项，没有 vz 噪声经外推放大的分量（20261129_193009 教训）。
    const double drop = aim_ballistic::drop_angle(p, shot.sol);
    if (!aim_ballistic::drop_reasonable(drop))
      return aim_servo::hold_last(); // 不合理 → 沿用上次指令

    // ---- 命中时刻固定点（改动 T）----
    // t_h = t0 + τ_g(q_cmd) + τ_f；τ_g 只作为输出，不进 t_h（避免正反馈）。
    const double t0_s = aim_ballistic::shot_time0(timestamp, pp);
    const FireSolution fs = aim_ballistic::solve_hit(p, v, t0_s, pp);

    // ---- 角度 EKF 驱动伺服（改动 U2）----
    // 伺服只依赖**角度**，位置（尤其深度）只用于 drop / 飞行时间：
    //   · yaw  ：量测 az_w = gy + bearing_az（图像时刻姿态）；
    //   · pitch：量测相对仰角 bel，只平滑、不做速率前馈。
    aim_servo::update_filters(meas, timestamp);

    if (training::g_pipeline_trace.enabled())
    {
      std::ostringstream f;
      f << "\"baz\":" << meas.baz
        << ",\"bel\":" << meas.bel
        << ",\"kf_yaw_a\":" << g_aim.kf_yaw.a
        << ",\"kf_yaw_d\":" << g_aim.kf_yaw.d
        << ",\"kf_yaw_c\":" << g_aim.kf_yaw.c
        << ",\"kf_pitch_a\":" << g_aim.kf_pitch.a
        << ",\"kf_pitch_d\":" << g_aim.kf_pitch.d
        << ",\"kf_pitch_c\":" << g_aim.kf_pitch.c
        << ",\"el_lead_deg\":" << g_aim.el_lead_dbg * 180.0 / M_PI
        << ",\"v_norm\":" << v.norm();
      training::g_pipeline_trace.write("control", timestamp, f.str());
    }

    if (aim_servo::slow_hold_gate(v.norm()))
      return aim_servo::hold_still();

    // ---- 环路滞后预算 t_lag 与参考外推时长 t_ref ----
    // t_lag 默认随帧间隔自适应；loop_lag_s>0 时手动覆盖。
    const double dt_ctl = aim_servo::control_dt(timestamp);
    const double alpha_ctl = std::clamp(g_gimbal_lpf, 0.05, 1.0);
    const double kp_ctl = std::max(0.05, g_tune.traj_k_yaw);
    const double t_lag = aim_ballistic::auto_t_lag(
        dt_ctl, alpha_ctl, kp_ctl, pp.latency, g_tune.loop_lag_s);
    const double t_ref = aim_ballistic::hit_horizon(fs, shot.sol, t0_s);

    // ---- 伺服指令（角度 KF → 提前量 → 参考角 → 死区/增益 → 俯仰）----
    Command cmd = aim_servo::make_command(drop, t_ref, t_lag, timestamp);

    // ---- 跨帧状态：保持上次指令 ----
    // 改动 G3：跨帧状态收进 training::g_aim（原先是函数级 static）。
    g_aim.last_cmd = cmd;
    g_aim.has_last = true;
    g_aim.last_ok_t = std::chrono::steady_clock::now();

    // ---- 打点：[trace] 抖动诊断、[aim] 控制量 ----
    aim_debug::log_trace({meas.elev, timestamp, cmd.pitch,
                          shot.sol.ok, shot.sol.hit, p.z()});
    aim_debug::log_aim({g_gimbal_yaw, g_gimbal_pitch, p, g_target_cam,
                        g_target_cam_valid,
                        meas.azim, meas.baz,
                        g_aim.az_pred_dbg, g_aim.lead_dbg,
                        meas.elev, drop, g_pitch_offset,
                        cmd, g_aim.omega_dbg, g_aim.kf_yaw.c,
                        fs.tau_f, fs.t_hit - t0_s, cmd.shoot});

    // ---- 参考轨迹生成器（改动 I1）：低通 + 分轴限速 + 速度前馈 ----
    cmd = aim_servo::shape(cmd, meas.elev, timestamp);

    // ==================== 开火：锁角 + 门控 ====================
    // 开火作用域起始处取一次 now：锁角判定与 hold_until 共用（原实现语义）。
    {
      const auto now_fire = std::chrono::steady_clock::now();
      aim_fire::apply_hold(cmd, now_fire);

      // 改动 F：六条件门控（方向/俯仰/置信度/粗检/解有效/端点冻结）
      // + 临时连发（fire_test_hz>0 时只要求有解）。
      const aim_fire::Decision fire =
          aim_fire::evaluate(cmd, fs, meas.elev, drop);
      cmd.shoot = fire.shoot;

      if (training::g_pipeline_trace.enabled())
      {
        std::ostringstream f;
        f << "\"cmd_yaw_deg\":" << cmd.yaw * 180.0 / M_PI
          << ",\"cmd_pitch_deg\":" << cmd.pitch * 180.0 / M_PI
          << ",\"shoot\":" << (cmd.shoot ? 1 : 0)
          << ",\"dir_ok\":" << (fire.dir_ok ? 1 : 0)
          << ",\"pitch_ok\":" << (fire.pitch_ok ? 1 : 0)
          << ",\"conf_ok\":" << (fire.conf_ok ? 1 : 0)
          << ",\"cmd_ok\":" << (fire.cmd_ok ? 1 : 0)
          << ",\"sol_ok\":" << (fire.sol_ok ? 1 : 0)
          << ",\"dir_v\":" << fire.dir_v
          << ",\"pitch_v\":" << fire.pitch_v;
        training::g_pipeline_trace.write("fire", timestamp, f.str());
      }

      // 门控打点——一眼看出是哪一条挡住了开火。
      aim_debug::log_fire(fire);

      // 击发后 150 ms 锁角（按 KF 角速度继续转，改动 H）。
      aim_fire::update_hold(cmd, now_fire);
    }

    return cmd;
  }
  Command lesson05_aiming_ca(const Target &target, TimePoint timestamp,
                            double bullet_speed)
  {
    if (!training::g_ca_control_valid)
      return lesson05_aiming_legacy(target, timestamp, bullet_speed);

    const ProjectileParams pp =
        aim_ballistic::make_projectile(bullet_speed, timestamp);
    const Eigen::Vector3d p = training::g_ca_armor_pred_gimbal;
    Eigen::Vector3d v = training::g_target_gimbal_valid
                            ? training::g_target_gimbal_vel
                            : target.velocity;
    if (p.norm() < 0.5 || std::hypot(p.x(), p.y()) < 0.30)
      return aim_servo::hold_last();

    const aim_ballistic::StaticSolution shot =
        aim_ballistic::solve_static(p, pp);
    if (!shot.ok)
      return aim_servo::hold_last();
    const double drop = aim_ballistic::drop_angle(p, shot.sol);
    if (!aim_ballistic::drop_reasonable(drop))
      return aim_servo::hold_last();

    const double t0_s = aim_ballistic::shot_time0(timestamp, pp);
    const FireSolution fs = aim_ballistic::solve_hit(p, v, t0_s, pp);

    const double az = std::atan2(p.y(), p.x());
    const double el = std::atan2(p.z(), std::hypot(p.x(), p.y()));

    Command cmd;
    cmd.control = true;
    cmd.yaw = std::remainder(training::g_gimbal_yaw + az +
                                 training::g_gimbal_yaw_offset,
                             2.0 * M_PI);
    cmd.pitch = training::g_gimbal_pitch - el - drop + training::g_pitch_offset;
    cmd.pitch = std::clamp(cmd.pitch, -0.785, 0.785);
    cmd.shoot = false;
    cmd = aim_servo::shape(cmd, el, timestamp);

    const auto now_fire = std::chrono::steady_clock::now();
    aim_fire::apply_hold(cmd, now_fire);
    const aim_fire::Decision fire =
        aim_fire::evaluate(cmd, fs, el, drop);
    cmd.shoot = fire.shoot;
    aim_fire::update_hold(cmd, now_fire);
    return cmd;
  }
  } // namespace

  Command lesson05_aiming(const Target &target, TimePoint timestamp,
                          double bullet_speed)
  {
    static bool prev{false};
    if (prev != training::dbg::ca_control_chain)
    {
      training::g_aim.kf_yaw.init = false;
      training::g_aim.kf_pitch.init = false;
      prev = training::dbg::ca_control_chain;
    }
    if (training::dbg::ca_control_chain)
      return lesson05_aiming_ca(target, timestamp, bullet_speed);
    return lesson05_aiming_legacy(target, timestamp, bullet_speed);
  }

} // namespace training
