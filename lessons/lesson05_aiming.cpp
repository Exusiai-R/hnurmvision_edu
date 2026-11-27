#include "lessons.hpp"

#include "aim_state.hpp"
#include "traj_gen.hpp"
#include "ballistics.hpp"
#include "debug_flags.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>

namespace training
{

  namespace
  {
    // 开火角误差阈值。仿真器 gimbal_command_deadband_deg = 0.05°，
    // 但那是"指令死区"，开火判据要宽一些：0.5° ≈ 5 m 处 44 mm，仍在装甲板内。
    constexpr double kFireAngleTol = 0.5 * M_PI / 180.0;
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

    // ---- 解算 ----
    // 关键：用**云台系**的目标位置（lesson04 写入，未经世界系变换），
    // 解出的角度是相对云台当前指向的增量，再叠加当前云台角输出绝对角。
    // 这样"云台系→世界系"无论用什么约定（含 90° 偏置），都不会影响结果。
    // solve_aim 约定 **x 轴 = 正前方**，所以位置必须用**云台系**（x 前 / y 左 / z 上）。
    // 注意：相机系是 z 朝前、y 朝下，直接把 p_cam 传进去会算错（曾导致"云台不转"：
    //       目标在光轴上时 p_cam=(0,0,3) → 水平距离 0 → 直接返回空指令）。
    Eigen::Vector3d p = g_target_gimbal_valid ? g_target_gimbal : target.position;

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

    const AimSolution sol = solve_aim(p, v, pp);
    if (!sol.ok)
      return hold_last();

    // ---- 输出：伺服式（只用"目标相对光轴的偏差"+弹道补偿）----
    constexpr double kPitchLimit = 0.785; // 与仿真器 gimbal_pitch_limit 一致（±45°）

    // 目标相对光轴的方位/俯仰偏差，直接由 PnP 的相机系坐标算出。
    // 优点：完全不需要知道相机/枪口装了多少度，也不需要世界系。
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

    // 弹道补偿：发射仰角 θ 与"直线指向目标"的仰角之差（通常 1~3°）
    const double phi_target = std::atan2(p.z(), std::hypot(p.x(), p.y()));
    double drop = sol.pitch - phi_target;

    // drop 是"重力补偿"，物理上只有几十毫弧度；一旦超过 5° 说明速度估计被带偏了，
    // 此时按静止目标重算（速度置零），保证至少打"当前所在位置"。
    if (std::abs(drop) > 5.0 * M_PI / 180.0)
    {
      const AimSolution still = solve_aim(p, Eigen::Vector3d::Zero(), pp);
      if (still.ok)
        drop = still.pitch - phi_target;
    }
    if (std::abs(drop) > 10.0 * M_PI / 180.0)
      return hold_last(); // 仍不合理 → 沿用上次指令

    // 伺服式：cmd = 当前角 − 光轴偏差 − 弹道补偿
    {
      // 用"目标相对光轴的偏差"，与安装角无关
      const double dyaw_total =
          std::remainder(azim + training::g_yaw_offset, 2.0 * M_PI);

      // 死区放在**指令增量**上：静止靶时误差本来就只有 0.1~0.8°，
      // 若照单全收，云台会跟着 PnP 噪声左右微摆。这里小于 1.0° 直接不动。
      if (std::abs(dyaw_total) < kYawDeadband)
        cmd.yaw = g_gimbal_yaw;
      else
        cmd.yaw = std::remainder(g_gimbal_yaw + training::g_tune.traj_k_yaw * dyaw_total, 2.0 * M_PI);

      // ★ 实测耦合：Δelev / Δgp = +1.04
      //   （gp 22.32→18.92 时 elev −7.52→−11.06：gp 变小 ⇒ 目标在画面里更靠下）
      //   ⇒ 要消除误差，gp 必须 **减去** elev：cmd = gp − elev − drop
      //   写成 gp + elev 会让"越修越偏"：向下走 → 目标更低 → 继续向下（正反馈）。
      cmd.pitch = g_gimbal_pitch - elev - drop;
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
                      "src=%s%s\n",
                      elev * 180.0 / M_PI, d_elev, dz_pred,
                      training::g_aim_vz_raw, training::g_aim_vz_used,
                      dp * 180.0 / M_PI,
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
                    "azim=%+6.2f elev=%+6.2f drop=%+5.2f off=%+5.1f | "
                    "cmd=(%+7.2f,%+6.2f) om=%+6.1f°/s shoot=%d\n",
                    g_gimbal_yaw * 180.0 / M_PI, g_gimbal_pitch * 180.0 / M_PI,
                    p.x(), p.y(), p.z(),
                    g_target_cam.x(), g_target_cam.y(), g_target_cam.z(),
                    g_target_cam_valid ? 1 : 0,
                    azim * 180.0 / M_PI, elev * 180.0 / M_PI, drop * 180.0 / M_PI,
                    training::g_pitch_offset * 180.0 / M_PI,
                    cmd.yaw * 180.0 / M_PI, cmd.pitch * 180.0 / M_PI,
                    training::g_aim.traj_dbg_omega,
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
        cmd.yaw = hold_yaw;
        cmd.pitch = hold_pitch;
      }
      else
      {
        holding = false;
      }

      // 开火门控（讲义：比较"云台实测角"和"指令角"）
      const double dyaw = std::remainder(cmd.yaw - g_gimbal_yaw, 2.0 * M_PI);
      const double dpitch = cmd.pitch - g_gimbal_pitch;
      cmd.shoot = std::abs(dyaw) < kFireAngleTol && std::abs(dpitch) < kFireAngleTol;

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
