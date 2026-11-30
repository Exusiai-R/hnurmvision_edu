#include "lessons.hpp"

#include "aim_state.hpp"
#include "traj_gen.hpp"
#include "ballistics.hpp"
#include "aim_solver.hpp"
#include "debug_flags.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>

namespace training
{

  namespace
  {
    // 开火判据见 training::g_tune.fire_* （改动 F，2026-11-30）
    // pitch 指令符号。
    // 由仿真器源码推：pitch_bevy = −cmd.pitch，反馈 pitch_deg = −rot.1
    //   ⇒ 反馈 = +指令（yaw 同理，yaw 不取反）
    // 日志佐证（2026-11-17 02:29 那次）：
    //   [aim] cmd=(-89.77,+1.26) → [IO] yaw=-89.90 pitch= 13.77→10.65（同向变化）
    //   [aim] cmd=(-53.18,+8.63) → [IO] yaw=-69.77 pitch=  8.07（yaw 向 -53 收敛、pitch≈8.6）
    // 所以这里**不取反**。
    constexpr double kPitchSign = +1.0;
    // 光轴误差的可信范围：目标被检测到时通常不会偏轴超过这个角度
    constexpr double kElevLimit = 25.0 * M_PI / 180.0;
    // yaw 死区：静止靶时目标不会动，误差小于这个角度就不动，
    // 否则 PnP 噪声会让云台一直左右微摆（实测静止靶帧间 cx 跳动 p90 = 18 px ⇒ 0.80°）。
    constexpr double kYawDeadband = 1.0 * M_PI / 180.0;
    // 偏航环路增益（< 1）。
    // 增益取 1 时：cmd = gy + azim，但 azim 是**上一个姿态**测出来的（latency 中位 68 ms、
    // p90 153 ms），而云台在这段延时里已经转过一部分 ⇒ 等效增益 > 1 ⇒ 极限环振荡。
    // 172001 那轮的实测振荡：gy 在 −80° ↔ −99° 之间来回，周期 ≈ 1.2 s。
    // 取 0.45 让环路稳定（宁可慢一点，也不要来回摆）。
    constexpr double kYawGain = 0.45;
    // 云台的"水平位"：反馈 pitch = +25° 对应枪口水平（枪口相对云台体固定仰角 25°）。
    // 反馈与指令同号 ⇒ 要保持水平就下发 c = +25°。
    constexpr double kLevelPitchDeg = 25.0;
    constexpr double kLevelCmd = +kLevelPitchDeg * M_PI / 180.0;
    // 讲义说枪口/相机固定仰角 25°，但实测（弹丸从上方飞过）对不上，
    // 所以不再硬编码，改用 training::g_pitch_offset 连续可调（u/i 键 ±1°，o 键归零）。
  } // namespace

  // 第五讲：弹道解算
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
  Command lesson05_aiming(const Target &target, TimePoint timestamp, double bullet_speed)
  {
    (void)timestamp;

    Command cmd;

    // 改动 I1：云台参考轨迹（跨帧状态，代替原 LPF 的 prev_yaw/prev_pitch）
    static training::TrajGen traj_yaw, traj_pitch;

    // ---- 保持上次指令（关键）----
    // IO 层在 control=false 时会下发 yaw=0/pitch=0，等于命令云台立刻回正。
    // 于是"有解→无解→有解"会让云台在目标角和 0° 之间来回猛甩（实测就是抬头+抖动）。
    // 因此本帧解不出时**不放弃控制**，而是沿用上一次的指令。
    // 改动 G3：跨帧状态收进 training::g_aim（原先是函数级 static）
    auto &last_cmd = training::g_aim.last_cmd;
    auto &has_last = training::g_aim.has_last;
    auto &last_ok_t = training::g_aim.last_ok_t;

    const auto hold_last = [&]() -> Command
    {
      // 改动 U2：丢目标/无解时重置角度 KF，避免重新捕获后沿用旧角度/角速度
      training::g_aim.kf_yaw.init = false;
      training::g_aim.kf_pitch.init = false;
      const double age = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - last_ok_t)
                             .count();
      if (has_last && age < 0.5)
      {
        Command keep = last_cmd;
        keep.shoot = false; // 保持指向，但不要开火
        return keep;
      }
      // 真的丢了：不再"放开控制"，而是把云台回到水平位（反馈 +25° ⇔ 指令 −25°）
      Command level;
      level.control = true;
      level.shoot = false;
      level.yaw = has_last ? last_cmd.yaw : 0.0; // 方位保持不动
      level.pitch = kLevelCmd;                   // 俯仰回水平
      return level;
    };

    // 参数校验：弹速必须是有限正数
    if (!(bullet_speed > 1.0) || !std::isfinite(bullet_speed))
      return hold_last();

    // ---- 弹道参数：直接从仿真器模型读 ----
    //   simulation/simulator/config.toml
    //     [projectile] speed = 25.0, diameter = 0.017, mass = 0.0032
    //     [projectile.aerodynamics] enabled = false, air_density = 1.225, Cd = 0.22516
    ProjectileParams pp;
    pp.v0 = bullet_speed; // 用 IO 层读到的真实初速
    pp.diameter = 0.017;  // 17 mm
    pp.mass = 0.0032;     // 3.2 g
    pp.Cd = 0.22516;      // 仿真配置里的球体阻力系数
    pp.rho = 1.225;
    pp.drag = g_ballistics_drag; // 开关（默认关，与仿真一致）
    pp.g = 9.8;
    // Δt₁：观测时刻 → 现在（讲义原文用 Clock::now() − timestamp）
    {
      const auto now_tp = std::chrono::steady_clock::now();
      pp.latency = std::clamp(
          std::chrono::duration<double>(now_tp - timestamp).count(), 0.0, 0.5);
    }

    // 改动 B1：延迟预算补齐**执行侧**延迟（指令下发 + 开火机构）。
    // 原 pp.latency 只含"图像时刻 → 现在"的流水线延迟；真正命中时刻还要加上
    // 下发一帧与开火机构的时间，否则拦截解会系统性地少算约 50 ms。
    pp.latency = std::clamp(pp.latency + training::g_tune.lat_cmd_s +
                                training::g_tune.lat_fire_s,
                            0.0, 0.6);

    // ---- 解算 ----
    // 关键：用**云台系**的目标位置（lesson04 写入，未经世界系变换），
    // 解出的角度是相对云台当前指向的增量，再叠加当前云台角输出绝对角。
    // 这样"云台系→世界系"无论用什么约定（含 90° 偏置），都不会影响结果。
    // solve_aim 约定 **x 轴 = 正前方**，所以位置必须用**云台系**（x 前 / y 左 / z 上）。
    // 注意：相机系是 z 朝前、y 朝下，直接把 p_cam 传进去会算错（曾导致"云台不转"：
    //       目标在光轴上时 p_cam=(0,0,3) → 水平距离 0 → 直接返回空指令）。
    // 改动 U2：优先用"bearing + 慢深度"重建的位置（角度优先），
    // 它只用像素方向与慢深度，不带 PnP 深度双峰噪声。
    Eigen::Vector3d p = g_target_clean_valid ? g_target_clean_gimbal
                                              : (g_target_gimbal_valid ? g_target_gimbal
                                                                       : target.position);

    // 速度：用 lesson04 从**世界系速度**旋回云台系的值。
    // 不能用"相机系 6 帧拟合"——云台一转，p_cam 跟着变，拟合出来的是
    // 云台角速度而不是目标速度（实测 drop 在 −5.7 与 +1.6 之间跳，就是它造成的）。
    Eigen::Vector3d v = g_target_gimbal_valid ? g_target_gimbal_vel : target.velocity;

    // ==================== 改动 C：纵向速度限幅 ====================
    // 平移靶在仿真器里只做**横向**摆动，真值 vz ≡ 0；而实测 |vz| p90 有 0.78~2.55 m/s。
    // solve_aim 会沿 v 外推 (τ + latency) ≈ 0.25 s，于是：
    //     vz=0.3 → z 偏  75 mm → 仰角偏 1.6°
    //     vz=1.0 → z 偏 250 mm → 仰角偏 5.3°
    //     vz=2.0 → z 偏 500 mm → 仰角偏 10.5°   ← 这就是"上下抖动"
    // 只砍 z，横向速度（真值峰值 0.785 m/s）保持不动。
    training::g_aim_vz_raw = v.z();
    if (training::g_aim_clamp_vz)
      v.z() = std::clamp(v.z(), -training::g_aim_vz_limit, training::g_aim_vz_limit);
    training::g_aim_vz_used = v.z();

    // 物理上限保护：地面机器人不可能超过 6 m/s
    const double vn = v.norm();
    if (vn > 6.0)
      v *= 6.0 / vn;

    // 目标太近：不给解
    if (p.norm() < 0.5 || std::hypot(p.x(), p.y()) < 0.30)
      return hold_last();

    // 改动 U2：只解**静止目标**弹道（drop 与 τ）。目标运动由角度 EKF 的
    // 角速度前馈补偿；深度噪声不再进弹道解算（也省掉一次求解，fps 回升）。
    const AimSolution sol = solve_aim(p, Eigen::Vector3d::Zero(), pp);
    if (!sol.ok)
      return hold_last();

    // ---- 输出：伺服式（只用"目标相对光轴的偏差"+弹道补偿）----
    constexpr double kPitchLimit = 0.785; // 与仿真器 gimbal_pitch_limit 一致（±45°）

    // 目标相对光轴的方位/俯仰偏差：**直接用原始 PnP 的相机系坐标**。
    // 20261129_193009 实测回退依据：
    //   · 用滤波位置投影回相机系后，elev std 0.73° → 1.17°、方位 2.00° → 2.42°，
    //     高频残差 1.24° → 1.61° —— 滤波位置反而更抖（深度噪声经 25° 安装角
    //     耦合进高度、并带上姿态插值残差），且与 yaw 噪声同源 ⇒ 表现为"对角抖动"；
    //   · 原始 PnP 角度在相机系内自洽、与图像时刻的姿态一致，是更干净的信号。
    // 因此伺服误差信号回到 835dc86 的原始角度；滤波状态只用于提前量（见下）。
    double azim = 0.0, elev = 0.0;
    {
      const Eigen::Vector3d pc = g_target_cam_valid ? g_target_cam : Eigen::Vector3d(0, 0, p.z());
      const double z = std::max(pc.z(), 0.1);
      // azim 必须取负：相机 x 轴（图像向右）在云台系里是 **−y**（见 R_camera2gimbal），
      // 而 ROS 的 yaw **逆时针为正（向左）**。所以"目标在图像右侧"⇒ yaw 要**减小**。
      // 之前写成 +atan2(pc.x, z)，等于把云台往右偏的方向转，形成正反馈：
      //   gy −89.9 → −85.7 → −71.8，azim 0.13 → 0.78 → 4.24 → 18.62（越大越偏）—— 就是"向左旋转"。
      azim = -std::atan2(pc.x(), z); // 图像右为正 ⇒ 云台需向右（yaw 减小）
      if (std::abs(azim) < kYawDeadband)
        azim = 0.0;                  // 死区：静止靶不许左右微摆
      elev = -std::atan2(pc.y(), z); // 上为正（图像 y 向下）

      // 钳位：单帧 PnP 野值可能给出几十度的"偏差"，直接照做就是"一进自瞄猛抬头"
      azim = std::clamp(azim, -kElevLimit, kElevLimit);
      elev = std::clamp(elev, -kElevLimit, kElevLimit);
    }

    // 改动 U1：伺服量测用**像素直算的 bearing**（PnP 角度只作退化/诊断）。
    const double baz = g_bearing_valid ? g_bearing_az : azim;
    const double bel = g_bearing_valid ? g_bearing_el : elev;

    // ==================== 静态标定模式 ====================
    // 触发：按 c（main 里置 training::g_calib = true）
    // 逻辑：对 pitch 注入 +3° / −3° 的台阶，测量 elev 的稳态变化，
    //       直接算出【环路增益】与【符号】—— 不必再靠猜。
    //       预期：cmd 增大 ⇒ 光轴下压 ⇒ 目标在画面里"上移" ⇒ elev 增大
    //            所以正常闭环下 Δelev/Δcmd ≈ +1（同号 = 需要取反才能使误差收敛）
    //       同时记录"对准时的 gp"，作为零位参考。
    if (training::g_calib)
    {
      auto &step = training::g_aim.calib_step;
      auto &t_step = training::g_aim.calib_t;
      auto &gp0 = training::g_aim.calib_gp0;
      auto &elev0 = training::g_aim.calib_elev0;
      auto &gp_at = training::g_aim.calib_gp_at;
      auto &elev_at = training::g_aim.calib_elev_at;
      const auto now_tp = std::chrono::steady_clock::now();
      const double el = std::chrono::duration<double>(now_tp - t_step).count();

      Command c;
      c.control = true;
      c.shoot = false;
      c.yaw = training::g_gimbal_yaw; // 标定期间不动 yaw

      switch (step)
      {
      case 0: // 记录基准
        c.pitch = training::g_gimbal_pitch;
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
          training::g_calib = false;
          step = 0;
        }
        break;
      }
      return c;
    }

    // 弹道补偿：**纯重力 drop**。p 已是"bearing + 慢深度"重建的位置，
    // 天然只有重力项，没有 vz 噪声经外推放大的分量（20261129_193009 的教训）。
    const double phi_target = std::atan2(p.z(), std::hypot(p.x(), p.y()));
    const double drop = sol.pitch - phi_target;
    if (std::abs(drop) > 10.0 * M_PI / 180.0)
      return hold_last(); // 不合理 → 沿用上次指令

    // ==================== 改动 T：命中时刻固定点解 ====================
    // t_h = t0 + τ_g(q_cmd(t_h)) + τ_f(p_t(t_h))，t_h 唯一未知量，带阻尼迭代。
    // t0 取"当前有效时刻" = 图像时刻 + 流水线/指令/开火延迟（pp.latency 已含）。
    const double t0_s = std::chrono::duration<double>(
                            timestamp.time_since_epoch()).count() + pp.latency;
    training::FireSolution fs = training::solve_fire_solution(
        p, v, t0_s, pp,
        training::g_tune.gimbal_wmax_yaw, training::g_tune.gimbal_amax_yaw,
        training::g_tune.gimbal_wmax_pitch, training::g_tune.gimbal_amax_pitch,
        training::g_tune.tau_settle,
        training::g_aim.last_t_hit);
    if (fs.ok)
      training::g_aim.last_t_hit = fs.t_hit;

    // ==================== 改动 U2：角度 EKF 驱动伺服 ====================
    // 依据（工作区文档《统一问题-角度与位置分离》）：
    //   伺服只该依赖**角度**，位置（尤其深度）只用于 drop / 飞行时间。
    //   · yaw  ：量测 az_w = gy + bearing_az（图像时刻姿态，E1 已对齐）；
    //            2 状态 KF（世界方位 + 角速度），az_pred = az + daz·T_ff。
    //   · pitch：量测相对仰角 bel，2 状态 KF **只平滑、不做速率前馈**
    //            （相对角速率含云台自身俯仰运动，前馈等于"误差导数前馈"，违反红线 1）。
    //   · T_ff = τ + dt/(αK)：P 环+低通的稳态滞后 e_ss = ω·dt/(αK)
    //            （dt 28ms、α0.25、K0.45 ⇒ 0.249 s，15°/s 时 3.7°，与实测 3.5° 吻合）。
    {
      auto &kf_yaw = training::g_aim.kf_yaw;
      auto &kf_pitch = training::g_aim.kf_pitch;
      const double now_s = std::chrono::duration<double>(
                               timestamp.time_since_epoch()).count();

      // 世界方位量测（云台方位 + 相对方位）
      const double az_w = g_gimbal_yaw + baz;

      training::angle_kf_update(kf_yaw, az_w, now_s,
                                training::g_tune.ang_q_az, training::g_tune.ang_r_az);
      training::angle_kf_update(kf_pitch, bel, now_s,
                                training::g_tune.ang_q_el, training::g_tune.ang_r_el);

      // 改动 F：开火置信度 = 角度 KF 的角度不确定度（yaw 世界方位 + pitch 相对仰角）
      training::g_aim.conf_dbg =
          std::sqrt(std::max(0.0, kf_yaw.P00 + kf_pitch.P00));

      // 环路滞后：默认随帧间隔自适应（GPU 后 43 fps ⇒ dt≈0.023 ⇒ t_lag≈0.34 s）。
      // 20261130_212008：固定 0.6 在 43 fps 下把有效提前量推到 0.31~0.46 s
      //（需要的是 0.17 s）⇒ 中段严重超前、端点因减速项抵消而显得落后。
      // loop_lag_s>0 时仍可手动覆盖。
      double dt_ctl = 0.03;
      if (training::g_aim.lpf_valid)
        dt_ctl = std::clamp(
            std::chrono::duration<double>(timestamp - training::g_aim.lpf_prev_t)
                .count(),
            0.005, 0.20);
      const double alpha_ctl = std::clamp(training::g_gimbal_lpf, 0.05, 1.0);
      const double kp_ctl = std::max(0.05, training::g_tune.traj_k_yaw);
      const double t_lag_auto = std::clamp(
          dt_ctl / (alpha_ctl * kp_ctl) + pp.latency / kp_ctl, 0.10, 0.60);
      const double t_lag = (training::g_tune.loop_lag_s > 1e-3)
                               ? training::g_tune.loop_lag_s
                               : t_lag_auto;
      // 参考外推时长：优先用固定点命中时刻（含云台转动+飞行），否则退回 τ。
      // 伺服参考额外钳到 ref_horizon_max：大误差（如换板/捕获）时不至于把参考甩太远。
      const double t_hit_rel = fs.ok
                                   ? std::clamp(fs.t_hit - t0_s, 0.0, 0.6)
                                   : std::clamp(sol.tau, 0.0, 0.6);
      const double t_ref = std::clamp(t_hit_rel, 0.0,
                                      training::g_tune.ref_horizon_max);
      const double t_ff = t_ref + t_lag;

      // 角速度限幅（物理上限 45°/s）：速度野值不能把提前角推飞
      const double daz = std::clamp(kf_yaw.d, -0.785, 0.785);

      // ==================== 提前量：v5.1 的线性形式（v6.2 回退）====================
      // 说明：v6/v6.1 试过"端点整形"（加速度刹车 / 速度因子），实测都会让云台
      // 在大部分状态下滞后（用户："云台被降速"）；端点过冲问题改由开火侧处理
      // （见下方火控：fire_end_freeze_rate，可选、默认关闭）。
      // 改动 H2：CA 模型的提前量 = d·T + ½·c·T²（角加速度来自角度 KF 的第三状态）。
      // 2 状态时角速度滞后于正弦的真实角速度 ⇒ 加速段提前量不足、减速段过量，
      // 表现为"偏离正前方左右不对称、且随运动方向翻转"。
      const double az_acc = training::g_aim.kf_yaw.c;
      double lead = daz * t_ff +
                    0.5 * training::g_tune.lead_acc_scale * az_acc * t_ff * t_ff;
      if (std::abs(daz) < training::g_tune.yaw_ff_min_rate)
        lead = 0.0; // 死区：基本静止时不要提前量
      lead = std::clamp(lead, -training::g_tune.lead_max,
                        training::g_tune.lead_max);

      const double az_pred = kf_yaw.a + lead;
      const double el_pred = kf_pitch.a;

      training::g_aim.lead_dbg = lead;
      training::g_aim.omega_dbg = daz;
      training::g_aim.az_pred_dbg = az_pred - g_gimbal_yaw;

      // yaw：参考 = 目标未来世界方位，相对式叠加到当前角（环路增益不变）
      const double dyaw_ref = std::remainder(
          az_pred - g_gimbal_yaw + training::g_yaw_offset, 2.0 * M_PI);
      const double dyaw_clamped = std::clamp(dyaw_ref, -kElevLimit, kElevLimit);

      // 改动 H：死区放**指令增量**上，但不再冻结——按角度 KF 的角速度继续转。
      // 原实现死区内 cmd.yaw = 当前角 ⇒ 云台停住，等误差攒到 1° 再跳一下，
      // 表现为"一顿一顿"；改成速度前馈后，死区内也以目标角速度平滑跟随。
      double dt_ff = 0.03;
      if (training::g_aim.lpf_valid)
        dt_ff = std::clamp(
            std::chrono::duration<double>(timestamp - training::g_aim.lpf_prev_t)
                .count(),
            0.005, 0.20);
      if (std::abs(dyaw_clamped) < kYawDeadband)
        cmd.yaw = std::remainder(g_gimbal_yaw + daz * dt_ff, 2.0 * M_PI);
      else
        cmd.yaw = std::remainder(
            g_gimbal_yaw + training::g_tune.traj_k_yaw * dyaw_clamped,
            2.0 * M_PI);

      // pitch：反馈式 + 平滑后的相对仰角 + 纯重力 drop（与 835dc86 同口径）
      cmd.pitch = g_gimbal_pitch - el_pred - drop;
    }
    // 符号：反馈与指令同号（kPitchSign = +1，见文件头注释），偏置最后叠加。
    cmd.pitch = kPitchSign * cmd.pitch + training::g_pitch_offset;
    cmd.pitch = std::clamp(cmd.pitch, -kPitchLimit, kPitchLimit);
    cmd.control = true;

    last_cmd = cmd;
    has_last = true;
    last_ok_t = std::chrono::steady_clock::now();

    // ==================== 改动 0：抖动诊断 ====================
    // 目的：把「上下抖动」拆成三项可判读的数，用来决定下一步改什么。
    //
    //   elev     目标相对光轴的仰角偏差（°）
    //   d_elev   仰角的**变化率**（°/s）
    //            ← 仿真器的平移靶只做横向摆动（training.rs:29），
    //              斜距只变 41 mm ⇒ 真实仰角需求 ≈ 0.2°/s 量级。
    //              若这里看到 ±10°/s，那就全是噪声或外推造成的。
    //   dz_pred  aim_z − pos_z（mm）＝ 250 ms 外推把 z 推出去多少
    //            ← 真值是 0（平移靶不上下动）。>50 mm 说明 vz 在乱飞。
    //   vz       滤波器输出的 z 速度（m/s）
    //   dp       俯仰指令的帧间差分（°/帧）
    if (training::dbg::trace)
    {
      auto &n = training::g_aim.trace_n;
      auto &prev_elev = training::g_aim.trace_prev_elev;
      auto &prev_t = training::g_aim.trace_prev_t;
      auto &has_prev = training::g_aim.trace_has_prev;
      auto &prev_pitch_cmd = training::g_aim.trace_prev_pitch_cmd;

      const double dz_pred = (sol.ok && sol.hit.allFinite())
                                 ? (sol.hit.z() - p.z()) * 1000.0
                                 : 0.0;
      const double dp = cmd.pitch - prev_pitch_cmd;

      if (has_prev)
      {
        const double dts =
            std::clamp(std::chrono::duration<double>(timestamp - prev_t).count(),
                       0.005, 0.50);
        const double d_elev =
            (elev - prev_elev) * 180.0 / M_PI / dts;
        if (++n % std::max(1, training::g_tune.aim_trace_every) == 0)
        {
          std::printf("[trace] elev=%+6.2f°  d_elev=%+7.1f°/s  "
                      "dz_pred=%+6.1f mm  vz=%+5.2f→%+5.2f  dp=%+5.2f°/帧  "
                      "lead=%+5.2f°  om=%+6.1f°/s  src=%s%s\n",
                      elev * 180.0 / M_PI, d_elev, dz_pred,
                      training::g_aim_vz_raw, training::g_aim_vz_used,
                      dp * 180.0 / M_PI,
                      training::g_aim.lead_dbg * 180.0 / M_PI,
                      training::g_aim.omega_dbg * 180.0 / M_PI,
                      training::g_aim_use_filtered ? "filt" : "raw",
                      training::g_aim_clamp_vz ? "" : " (z未限幅)");
          std::fflush(stdout);
        }
      }
      prev_elev = elev;
      prev_t = timestamp;
      prev_pitch_cmd = cmd.pitch;
      has_prev = true;
    }

    // ---- 调试打点：一眼看出到底哪一步不对 ----
    if (training::dbg::aim)
    {
      static int n = 0;
      if (++n % 15 == 0)
      {
        std::printf("[aim] gy=%+7.2f gp=%+7.2f | pg=(%+5.2f,%+5.2f,%+5.2f) "
                    "pc=(%+5.2f,%+5.2f,%+5.2f) cam_ok=%d | "
                    "azim=%+6.2f baz=%+6.2f azp=%+6.2f lead=%+5.2f elev=%+6.2f drop=%+5.2f off=%+5.1f | "
                    "cmd=(%+7.2f,%+6.2f) om=%+6.1f°/s acc=%+.3f tf=%4.0fms th=%4.0fms shoot=%d\n",
                    g_gimbal_yaw * 180.0 / M_PI, g_gimbal_pitch * 180.0 / M_PI,
                    p.x(), p.y(), p.z(),
                    g_target_cam.x(), g_target_cam.y(), g_target_cam.z(),
                    g_target_cam_valid ? 1 : 0,
                    azim * 180.0 / M_PI, baz * 180.0 / M_PI,
                    training::g_aim.az_pred_dbg * 180.0 / M_PI,
                    training::g_aim.lead_dbg * 180.0 / M_PI,
                    elev * 180.0 / M_PI, drop * 180.0 / M_PI,
                    training::g_pitch_offset * 180.0 / M_PI,
                    cmd.yaw * 180.0 / M_PI, cmd.pitch * 180.0 / M_PI,
                    training::g_aim.omega_dbg * 180.0 / M_PI, // 原来漏了弧度→度
                    training::g_aim.kf_yaw.c,                 // CA 角加速度（标定用）
                    fs.tau_f * 1000.0, (fs.t_hit - t0_s) * 1000.0,
                    cmd.shoot ? 1 : 0);
        std::fflush(stdout);
      }
    }

    // ==================== 改动 I1：参考轨迹生成器 ====================
    // 替代原来的「一阶低通 + 分轴限速」。
    //
    // 原实现的问题：
    //   · 低通 α 与限速是**两个串联的滞后**，叠在 P 控制已经存在的稳态误差上；
    //   · 限速是"每帧最多动多少"，与云台真实能力（2.5 rad/s）脱节。
    //
    // 新实现：
    //   · TrajGen 以 v_max 推进参考角 θ_ref（等价限速，但连续）；
    //   · 下发 θ_ref + ω_ref·t_lead（速度前馈，抵消链路延迟）。
    //   · 目标角用 traj_k_yaw（默认 1.0）全额修正——云台是"限速跟随、不过冲"，
    //     所以不会重现 11-18 那次正反馈振荡（那次是坐标系符号错，已被 E1 修掉）。
    {
      auto &prev_t = training::g_aim.lpf_prev_t;
      auto &valid = training::g_aim.lpf_valid;
      auto &state_lock_frames = training::g_aim.state_lock_frames;

      double dt = 0.05;
      if (valid)
        dt = std::chrono::duration<double>(timestamp - prev_t).count();
      dt = std::clamp(dt, 0.005, 0.20);

      // 分轴最大角速度：沿用原有参数（偏航按运动状态分档，俯仰恒定低速）
      const double vmax_yaw = (training::g_motion == 1) ? training::g_yaw_rate_high
                                                        : training::g_yaw_rate_low;
      const double vmax_pitch = training::g_pitch_max_rate;

      // 俯仰冻结（静止靶锁定后不再修正）——逻辑与原版一致
      if (training::g_motion == 0 && std::abs(elev) < 0.5 * M_PI / 180.0)
      {
        if (++state_lock_frames >= 10)
          training::g_pitch_locked = true;
      }
      else if (training::g_motion != 0 || std::abs(elev) > 2.0 * M_PI / 180.0)
      {
        state_lock_frames = 0;
        training::g_pitch_locked = false;
      }

      // ★ 首次调用：参考角必须从**当前云台角**起步。
      //   原代码在这里做的是 prev_yaw = g_gimbal_yaw（你引的那一段）。
      //   我的 TrajGen 首帧若按 target 初始化，会从 0 rad 开始以 vmax 爬 90°，
      //   约 1.6 s 才追上——正是原注释里说的"从 0 开始慢慢爬"。这里补回来。
      if (!traj_yaw.init)
        traj_yaw.reset(g_gimbal_yaw);
      if (!traj_pitch.init)
        traj_pitch.reset(g_gimbal_pitch);

      const double yaw_ref = cmd.yaw;
      const double pitch_ref = training::g_pitch_locked
                                   ? traj_pitch.theta  // 冻结：目标就是当前参考
                                   : cmd.pitch;

      if (training::g_tune.traj_enable)
      {
        // ★ 144229 教训：直接拿"当前测量算出的目标角"喂进轨迹器，等于把
        //   低通这一级平滑丢掉了；再叠加 K=1.0 与 vmax=1.0 rad/s，
        //   就成了 4 帧一个来回、±10° 的 bang-bang 极限环。
        //   这里恢复低通，只让"已平滑的参考"进入轨迹器。
        const double alpha = std::clamp(training::g_gimbal_lpf, 0.05, 1.0);
        const double yaw_in =
            training::g_tune.traj_lpf
                ? traj_yaw.theta + alpha * std::remainder(yaw_ref - traj_yaw.theta, 2.0 * M_PI)
                : yaw_ref;
        const double pitch_in =
            training::g_tune.traj_lpf
                ? traj_pitch.theta + alpha * (pitch_ref - traj_pitch.theta)
                : pitch_ref;

        traj_yaw.step(yaw_in, dt, vmax_yaw, /*wrap=*/true);
        traj_pitch.step(pitch_in, dt, vmax_pitch, /*wrap=*/false);

        const double lead = training::g_tune.traj_lead_s;
        cmd.yaw = std::remainder(traj_yaw.command(lead), 2.0 * M_PI);
        cmd.pitch = std::clamp(traj_pitch.command(lead), -kPitchLimit, kPitchLimit);

        // 打点：参考角与参考角速度（deg / deg_per_s）
        training::g_aim.traj_dbg_yaw = traj_yaw.command(lead) * 180.0 / M_PI;
        training::g_aim.traj_dbg_omega = traj_yaw.omega * 180.0 / M_PI;
        training::g_aim.traj_dbg_lead = lead * 180.0 / M_PI * 0.0; // 占位，见 [aim]
      }
      else
      {
        // 回退路径：原来的 LPF + 分轴限速
        const double alpha = std::clamp(training::g_gimbal_lpf, 0.05, 1.0);
        const double yaw_lp =
            training::g_aim.lpf_prev_yaw + alpha * std::remainder(cmd.yaw - training::g_aim.lpf_prev_yaw, 2.0 * M_PI);
        const double pitch_lp =
            training::g_aim.lpf_prev_pitch + alpha * (cmd.pitch - training::g_aim.lpf_prev_pitch);
        const double dy = std::remainder(yaw_lp - training::g_aim.lpf_prev_yaw, 2.0 * M_PI);
        const double dp = pitch_lp - training::g_aim.lpf_prev_pitch;
        cmd.yaw = std::remainder(training::g_aim.lpf_prev_yaw +
                                     std::clamp(dy, -vmax_yaw * dt, vmax_yaw * dt),
                                 2.0 * M_PI);
        cmd.pitch = training::g_pitch_locked
                        ? training::g_aim.lpf_prev_pitch
                        : training::g_aim.lpf_prev_pitch +
                              std::clamp(dp, -vmax_pitch * dt, vmax_pitch * dt);
      }

      training::g_aim.lpf_prev_yaw = cmd.yaw;
      training::g_aim.lpf_prev_pitch = cmd.pitch;
      prev_t = timestamp;
      valid = true;
    }

    // 开火期间"锁角"：命中瞬间靶车会短暂消失/换板，若继续追会让云台狂抖。
    // shoot 后 kHoldAfterFire 秒内保持上一帧指令，不更新。
    {
      auto &hold_until = training::g_aim.hold_until;
      auto &hold_yaw = training::g_aim.hold_yaw;
      auto &hold_pitch = training::g_aim.hold_pitch;
      auto &holding = training::g_aim.holding;

      const auto now_tp = std::chrono::steady_clock::now();
      if (holding && now_tp < hold_until)
      {
        // 改动 H：锁角期间不再冻结，按角度 KF 的角速度继续旋转。
        // 原来 150 ms 内指令完全不动，连发（~10 Hz）时云台几乎一直冻结 ⇒ 一顿一顿。
        const auto hold_t0 = hold_until - std::chrono::milliseconds(150);
        const double dt_lock =
            std::chrono::duration<double>(now_tp - hold_t0).count();
        cmd.yaw = std::remainder(
            hold_yaw + training::g_aim.omega_dbg * dt_lock, 2.0 * M_PI);
        cmd.pitch = hold_pitch;
      }
      else
      {
        holding = false;
      }

      // ==================== 改动 F：开火门控（物理判据）====================
      // 旧判据 |cmd−反馈| < 0.5° 在匀速跟踪时永远不满足（稳态 cmd−gy = K·e ≈1.7°），
      // 实测 20261130_001158 整轮 0 次击发。改为直接判断"现在开火能不能打中"：
      //   ① 偏航：发射方向相对光轴的残差 |fs.yaw|（稳态≈0；瞬态大 ⇒ 不发）
      //   ② 俯仰：相机系残差 |elev + drop − pitch_offset|（稳态≈0；避开 25° 安装角）
      //   ③ 置信度：角度 KF 的角度不确定度 √P00（量测失效/发散时不发）
      //   ④ 伺服粗检：|cmd−反馈| < 3°（防止指令还没执行就发）
      //   ⑤ 解有效性：固定点收敛、飞行时间在范围内
      //   ⑥ 可选端点冻结（fire_end_freeze_rate>0 生效）
      const double fire_tol = training::g_tune.fire_dir_tol_deg * M_PI / 180.0;
      const bool dir_ok = std::abs(fs.yaw) < fire_tol;

      const double pitch_res = std::abs(elev + drop - training::g_pitch_offset);
      const bool pitch_ok =
          pitch_res < training::g_tune.fire_pitch_res_tol_deg * M_PI / 180.0;

      const bool conf_ok =
          training::g_aim.conf_dbg <
          training::g_tune.fire_conf_tol_deg * M_PI / 180.0;

      const double dyaw = std::remainder(cmd.yaw - g_gimbal_yaw, 2.0 * M_PI);
      const double dpitch = cmd.pitch - g_gimbal_pitch;
      const double cmd_tol = training::g_tune.fire_cmd_tol_deg * M_PI / 180.0;
      const bool cmd_ok = std::abs(dyaw) < cmd_tol && std::abs(dpitch) < cmd_tol;

      const bool sol_ok = fs.ok && fs.converged && fs.tau_f > 0.02 &&
                          fs.tau_f < training::g_tune.fire_max_flight_s;

      const double freeze_rate = training::g_tune.fire_end_freeze_rate;
      const bool end_freeze = freeze_rate > 1e-6 &&
                              training::g_motion == 1 &&
                              std::abs(training::g_aim.omega_dbg) < freeze_rate;

      cmd.shoot = dir_ok && pitch_ok && conf_ok && cmd_ok && sol_ok && !end_freeze;

      // 临时测试：固定频率连发（fire_test_hz>0 时绕过 ①~④，只要求有目标/有解）
      const double test_hz = training::g_tune.fire_test_hz;
      if (test_hz > 1e-3)
      {
        const auto now_tp = std::chrono::steady_clock::now();
        auto &last = training::g_aim.last_shot_t;
        const bool first = (last.time_since_epoch().count() == 0);
        const double dt_shot = first ? 1.0
                                     : std::chrono::duration<double>(now_tp - last).count();
        if (first || dt_shot > 1.0 / test_hz)
        {
          cmd.shoot = fs.ok; // 只要求有有效解，不再看角度/置信度
          last = now_tp;
        }
        else
        {
          cmd.shoot = false;
        }
      }

      // 改动 F：门控打点——一眼看出是哪一条挡住了开火
      if (training::dbg::aim)
      {
        static int nf = 0;
        if (++nf % 15 == 0)
        {
          std::printf("[fire] dir=%d(%.2f°) pitch=%d(%.2f°) conf=%d(%.2f°) "
                      "cmd=%d(%.2f°) sol=%d freeze=%d -> shoot=%d\n",
                      dir_ok ? 1 : 0, fs.yaw * 180.0 / M_PI,
                      pitch_ok ? 1 : 0, pitch_res * 180.0 / M_PI,
                      conf_ok ? 1 : 0, training::g_aim.conf_dbg * 180.0 / M_PI,
                      cmd_ok ? 1 : 0, std::abs(dyaw) * 180.0 / M_PI,
                      sol_ok ? 1 : 0, end_freeze ? 1 : 0,
                      cmd.shoot ? 1 : 0);
          std::fflush(stdout);
        }
      }

      if (cmd.shoot && !holding)
      {
        holding = true;
        hold_yaw = cmd.yaw;
        hold_pitch = cmd.pitch;
        hold_until = now_tp + std::chrono::milliseconds(150);
      }

    } // 锁角作用域结束

    return cmd;
  }
} // namespace training
