#include "aim_servo/aim_servo.hpp"

#include <algorithm>

namespace training::aim_servo
{
  namespace
  {
    // pitch 指令符号。
    // 由仿真器源码推：pitch_bevy = −cmd.pitch，反馈 pitch_deg = −rot.1
    //   ⇒ 反馈 = +指令（yaw 同理，yaw 不取反）
    // 日志佐证（2026-11-17 02:29）：cmd=(-89.77,+1.26) → IO yaw=-89.90 pitch= 13.77→10.65
    //   （同向变化）；cmd=(-53.18,+8.63) → IO yaw=-69.77 pitch= 8.07（向 -53 收敛、pitch≈8.6）。
    // 所以这里**不取反**。
    constexpr double kPitchSign = training::tune::kPitchSign;

    // 光轴误差的可信范围：目标被检测到时通常不会偏轴超过这个角度。
    constexpr double kElevLimit = training::tune::kElevLimit;

    // yaw 死区：静止靶时目标不会动，误差小于这个角度就不动，
    // 否则 PnP 噪声会让云台一直左右微摆（实测静止靶帧间 cx 跳动 p90 = 18 px ⇒ 0.80°）。
    constexpr double kYawDeadband = training::tune::kYawDeadband;

    // 云台的"水平位"：反馈 pitch = +25° 对应枪口水平（枪口相对云台体固定仰角 25°）。
    // 反馈与指令同号 ⇒ 要保持水平就下发 c = +25°。
    constexpr double kLevelPitchDeg = training::tune::kLevelPitchDeg;
    constexpr double kLevelCmd = training::tune::kLevelCmd;

    // 与仿真器 gimbal_pitch_limit 一致（±45°）。
    constexpr double kPitchLimit = training::tune::kPitchLimit;

    // 改动 I1：参考轨迹生成器（跨帧状态，代替原 LPF 的 prev_yaw/prev_pitch）。
    // 与原 lesson05 里的函数级 static 等价（进程级单例，首次调用前为全零）。
    TrajGen traj_yaw, traj_pitch;
  } // namespace

  Command hold_still()
  {
    Command c;
    c.control = true;
    c.shoot = true;
    c.yaw = g_gimbal_yaw;
    c.pitch = g_gimbal_pitch;
    g_aim.last_cmd = c;
    g_aim.has_last = true;
    return c;
  }
  bool slow_hold_gate(double speed)
  {
    if (!g_tune.slow_hold_enable || !std::isfinite(speed))
    {
      g_aim.slow_hold = false;
      return false;
    }
    const double enter = g_tune.slow_hold_enter_speed;
    const double exit = std::max(g_tune.slow_hold_exit_speed, enter + 1e-3);
    const bool old = g_aim.slow_hold;
    if (old)
    {
      if (speed > exit)
        g_aim.slow_hold = false;
    }
    else
    {
      if (speed < enter)
        g_aim.slow_hold = true;
    }
    if (old != g_aim.slow_hold)
    {
      std::printf("[slow_hold] speed=%.3f m/s -> %s (enter=%.3f exit=%.3f)\n",
                  speed, g_aim.slow_hold ? "HOLD" : "RUN", enter, exit);
      std::fflush(stdout);
    }
    return g_aim.slow_hold;
  }

  Command hold_last()
  {
    // 改动 U2：丢目标/无解时重置角度 KF，避免重新捕获后沿用旧角度/角速度。
    g_aim.kf_yaw.init = false;
    g_aim.kf_pitch.init = false;
    const double age = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - g_aim.last_ok_t)
                           .count();
    if (g_aim.has_last && age < 0.5)
    {
      Command keep = g_aim.last_cmd;
      keep.shoot = false; // 保持指向，但不要开火
      return keep;
    }
    // 真的丢了：不再"放开控制"，而是把云台回到水平位（反馈 +25° ⇔ 指令 −25°）
    Command level;
    level.control = true;
    level.shoot = false;
    level.yaw = g_aim.has_last ? g_aim.last_cmd.yaw : 0.0; // 方位保持不动
    level.pitch = kLevelCmd;                               // 俯仰回水平
    return level;
  }

  Measure measure(const Eigen::Vector3d &p)
  {
    Measure m;
    // 目标相对光轴的方位/俯仰偏差：**直接用原始 PnP 的相机系坐标**。
    // 20261129_193009 实测：用滤波位置投影回相机系后 elev std 0.73°→1.17°、
    // 方位 2.00°→2.42°，高频残差 1.24°→1.61° —— 滤波位置反而更抖。
    const Eigen::Vector3d pc =
        g_target_cam_valid ? g_target_cam : Eigen::Vector3d(0, 0, p.z());
    const double z = std::max(pc.z(), 0.1);
    // azim 必须取负：相机 x 轴（图像向右）在云台系里是 **−y**，
    // 而 ROS 的 yaw **逆时针为正（向左）** ⇒ "目标在图像右侧" ⇒ yaw 要**减小**。
    m.azim = -std::atan2(pc.x(), z);
    if (std::abs(m.azim) < kYawDeadband)
      m.azim = 0.0;                  // 死区：静止靶不许左右微摆
    m.elev = -std::atan2(pc.y(), z); // 上为正（图像 y 向下）

    // 钳位：单帧 PnP 野值可能给出几十度的"偏差"，直接照做就是"一进自瞄猛抬头"。
    m.azim = std::clamp(m.azim, -kElevLimit, kElevLimit);
    m.elev = std::clamp(m.elev, -kElevLimit, kElevLimit);

    // 改动 U1：伺服量测用**像素直算的 bearing**（PnP 角度只作退化/诊断）。
    m.baz = g_bearing_valid ? g_bearing_az : m.azim;
    m.bel = g_bearing_valid ? g_bearing_el : m.elev;
    return m;
  }

  void update_filters(const Measure &m, TimePoint timestamp)
  {
    const double now_s =
        std::chrono::duration<double>(timestamp.time_since_epoch()).count();

    // 世界方位量测（云台方位 + 相对方位）。
    const double az_w = g_gimbal_yaw + m.baz;

    angle_kf_update(g_aim.kf_yaw, az_w, now_s,
                    g_tune.ang_q_az, g_tune.ang_r_az);
    angle_kf_update(g_aim.kf_pitch, m.bel, now_s,
                    g_tune.ang_q_el, g_tune.ang_r_el);

    // 改动 F：开火置信度 = 角度 KF 的角度不确定度（yaw 世界方位 + pitch 相对仰角）。
    g_aim.conf_dbg = std::sqrt(std::max(0.0, g_aim.kf_yaw.P00 + g_aim.kf_pitch.P00));
  }

  double control_dt(TimePoint timestamp)
  {
    if (!g_aim.lpf_valid)
      return 0.03;
    return std::clamp(
        std::chrono::duration<double>(timestamp - g_aim.lpf_prev_t).count(),
        0.005, 0.20);
  }

  Command make_command(double drop, double t_ref, double t_lag,
                       TimePoint timestamp)
  {
    // 参考外推时长 = 命中/飞行时间 + 环路滞后。
    const double t_ff = t_ref + t_lag;

    // 角速度限幅（物理上限 45°/s）：速度野值不能把提前角推飞。
    // X4：平移靶实测 +0.70 拟合最好。
    const double daz = std::clamp(g_tune.lead_yaw_rate_scale * g_aim.kf_yaw.d,
                                  -0.785, 0.785);

    // ==================== 提前量：v5.1 的线性形式（v6.2 回退）====================
    // 改动 H2：CA 模型的提前量 = d·T + ½·c·T²（角加速度来自角度 KF 的第三状态）。
    // 2 状态时角速度滞后于正弦的真实角速度 ⇒ 加速段提前量不足、减速段过量，
    // 表现为"偏离正前方左右不对称、且随运动方向翻转"。
    const double az_acc = g_aim.kf_yaw.c;
    double lead = daz * t_ff +
                  0.5 * g_tune.lead_acc_scale * az_acc * t_ff * t_ff;
    if (std::abs(daz) < g_tune.yaw_ff_min_rate)
      lead = 0.0; // 死区：基本静止时不要提前量
    lead = std::clamp(lead, -g_tune.lead_max, g_tune.lead_max);

    const double az_pred = g_aim.kf_yaw.a + lead;
    // X4.1：pitch 也做 dT + ½cT²；之前完全没用 pitch d/c。
    double el_lead = g_tune.lead_pitch_rate_scale * g_aim.kf_pitch.d * t_ff +
                     0.5 * g_tune.lead_pitch_acc_scale * g_aim.kf_pitch.c * t_ff * t_ff;
    el_lead = std::clamp(el_lead, -0.35, 0.35);
    const double el_pred = g_aim.kf_pitch.a + el_lead;

    g_aim.lead_dbg = lead;
    g_aim.el_lead_dbg = el_lead;
    g_aim.omega_dbg = daz;
    g_aim.az_pred_dbg = az_pred - g_gimbal_yaw;

    // yaw：参考 = 目标未来世界方位，相对式叠加到当前角（环路增益不变）。
    const double dyaw_ref = std::remainder(
        az_pred - g_gimbal_yaw + g_yaw_offset, 2.0 * M_PI);
    const double dyaw_clamped = std::clamp(dyaw_ref, -kElevLimit, kElevLimit);

    // 改动 H：死区放**指令增量**上，但不再冻结——按角度 KF 的角速度继续转。
    // 原实现死区内 cmd.yaw = 当前角 ⇒ 云台停住，等误差攒到 1° 再跳一下，
    // 表现为"一顿一顿"；改成速度前馈后，死区内也以目标角速度平滑跟随。
    const double dt_ff = control_dt(timestamp);

    Command cmd;
    if (std::abs(dyaw_clamped) < kYawDeadband)
      cmd.yaw = std::remainder(g_gimbal_yaw + daz * dt_ff, 2.0 * M_PI);
    else
      cmd.yaw = std::remainder(
          g_gimbal_yaw + g_tune.traj_k_yaw * dyaw_clamped, 2.0 * M_PI);

    // pitch：反馈式 + 平滑后的相对仰角 + 纯重力 drop（与 835dc86 同口径）。
    cmd.pitch = g_gimbal_pitch - el_pred - drop;

    // 符号：反馈与指令同号（kPitchSign = +1），偏置最后叠加。
    cmd.pitch = kPitchSign * cmd.pitch + g_pitch_offset;
    cmd.pitch = std::clamp(cmd.pitch, -kPitchLimit, kPitchLimit);
    cmd.control = true;
    return cmd;
  }

  Command shape(Command cmd, double elev, TimePoint timestamp)
  {
    auto &prev_t = g_aim.lpf_prev_t;
    auto &valid = g_aim.lpf_valid;
    auto &state_lock_frames = g_aim.state_lock_frames;

    double dt = 0.05;
    if (valid)
      dt = std::chrono::duration<double>(timestamp - prev_t).count();
    dt = std::clamp(dt, 0.005, 0.20);

    // 分轴最大角速度：沿用原有参数（偏航按运动状态分档，俯仰恒定低速）。
    const double vmax_yaw =
        (g_motion == 1) ? g_yaw_rate_high : g_yaw_rate_low;
    const double vmax_pitch = g_pitch_max_rate;

    // 俯仰冻结（静止靶锁定后不再修正）——逻辑与原版一致。
    if (g_motion == 0 && std::abs(elev) < 0.5 * M_PI / 180.0)
    {
      if (++state_lock_frames >= 10)
        g_pitch_locked = true;
    }
    else if (g_motion != 0 || std::abs(elev) > 2.0 * M_PI / 180.0)
    {
      state_lock_frames = 0;
      g_pitch_locked = false;
    }

    // ★ 首次调用：参考角必须从**当前云台角**起步。
    //   原代码在这里做的是 prev_yaw = g_gimbal_yaw。
    //   若按 target 初始化，会从 0 rad 开始以 vmax 爬 90°，约 1.6 s 才追上。
    if (!traj_yaw.init)
      traj_yaw.reset(g_gimbal_yaw);
    if (!traj_pitch.init)
      traj_pitch.reset(g_gimbal_pitch);

    const double yaw_ref = cmd.yaw;
    const double pitch_ref = g_pitch_locked ? traj_pitch.theta : cmd.pitch;

    if (g_tune.traj_enable)
    {
      // ★ 144229 教训：直接拿"当前测量算出的目标角"喂进轨迹器，等于把
      //   低通这一级平滑丢掉了；再叠加 K=1.0 与 vmax=1.0 rad/s，
      //   就成了 4 帧一个来回、±10° 的 bang-bang 极限环。
      //   这里恢复低通，只让"已平滑的参考"进入轨迹器。
      const double alpha = std::clamp(g_gimbal_lpf, 0.05, 1.0);
      const double yaw_in =
          g_tune.traj_lpf
              ? traj_yaw.theta +
                    alpha * std::remainder(yaw_ref - traj_yaw.theta, 2.0 * M_PI)
              : yaw_ref;
      const double pitch_in =
          g_tune.traj_lpf
              ? traj_pitch.theta + alpha * (pitch_ref - traj_pitch.theta)
              : pitch_ref;

      traj_yaw.step(yaw_in, dt, vmax_yaw, /*wrap=*/true);
      traj_pitch.step(pitch_in, dt, vmax_pitch, /*wrap=*/false);

      const double lead = g_tune.traj_lead_s;
      cmd.yaw = std::remainder(traj_yaw.command(lead), 2.0 * M_PI);
      cmd.pitch = std::clamp(traj_pitch.command(lead), -kPitchLimit, kPitchLimit);

      // 打点：参考角与参考角速度（deg / deg_per_s）。
      g_aim.traj_dbg_yaw = traj_yaw.command(lead) * 180.0 / M_PI;
      g_aim.traj_dbg_omega = traj_yaw.omega * 180.0 / M_PI;
      g_aim.traj_dbg_lead = lead * 180.0 / M_PI * 0.0; // 占位，见 [aim]
    }
    else
    {
      // 回退路径：原来的 LPF + 分轴限速。
      const double alpha = std::clamp(g_gimbal_lpf, 0.05, 1.0);
      const double yaw_lp =
          g_aim.lpf_prev_yaw +
          alpha * std::remainder(cmd.yaw - g_aim.lpf_prev_yaw, 2.0 * M_PI);
      const double pitch_lp =
          g_aim.lpf_prev_pitch +
          alpha * (cmd.pitch - g_aim.lpf_prev_pitch);
      const double dy =
          std::remainder(yaw_lp - g_aim.lpf_prev_yaw, 2.0 * M_PI);
      const double dp = pitch_lp - g_aim.lpf_prev_pitch;
      cmd.yaw = std::remainder(
          g_aim.lpf_prev_yaw +
              std::clamp(dy, -vmax_yaw * dt, vmax_yaw * dt),
          2.0 * M_PI);
      cmd.pitch = g_pitch_locked
                      ? g_aim.lpf_prev_pitch
                      : g_aim.lpf_prev_pitch +
                            std::clamp(dp, -vmax_pitch * dt, vmax_pitch * dt);
    }

    g_aim.lpf_prev_yaw = cmd.yaw;
    g_aim.lpf_prev_pitch = cmd.pitch;
    prev_t = timestamp;
    valid = true;
    return cmd;
  }
} // namespace training::aim_servo
