#pragma once
// ==================== 统一参数表（改动 G2）====================
// 背景：仓库曾有 **68 个可调参数**散在两个文件里
//   · lesson04 匿名 namespace 的 29 个 `constexpr`
//   · ballistics.hpp 的 32 个 `inline g_*` 全局
// 后果是"改一个行为要翻两个文件"，而且出现过 `frontality()` 恒等于 1.0
// 这种"参数在但没生效"没人发现的问题。
//
// 本文件把两类参数收进来：
//   · `training::tune`  —— 编译期常量（原 lesson04 的 constexpr）
//   · `training::g_tune` —— 运行时可改（原 ballistics 的 g_*）
// 老代码不用改：ballistics.hpp 与 lesson04 都通过别名继续使用旧名字。

#include <Eigen/Dense>
#include <cmath>

namespace training
{
  // ---------- 编译期常量（原 lesson04 匿名 namespace）----------
  namespace tune
  {
    constexpr double kLargeW{0.225};
    constexpr double kSmallW{0.135};
    constexpr double kArmorH{0.125};
    constexpr int kDetectFrames{5};
    constexpr int kTempLostMax{10};
    constexpr double kMaxReprojPx{3.0};
    constexpr double kQAccel{0.30};
    // 改动 M1：阈值语义回到"最好版本"（2168f8f / 0c015af 都是 0.15）。
    // 改动 J2 把进入阈值抬到 0.55，于是绝大部分时间停在 S 档
    // （偏航限速 0.30 rad/s = 17°/s），而平移靶峰值需求 15°/s ⇒ 跟不上，err 132→159。
    // 现在：>0.15 进 M（快档 1.00），<0.08 才回 S（迟滞仍然保留）。
    constexpr double kStaticSpeed{0.15};  // 兼容旧名（= kStaticEnter）
    constexpr double kStaticEnter{0.15};  // 改动 M1：S → M 进入阈值（m/s）
    constexpr double kStaticExit{0.08};   // 改动 M1：M → S 退出阈值（m/s）
    constexpr double kMotionDwellS{0.40}; // 改动 J2：两次切换最小间隔（s）
    constexpr int kMotionVotes{8};
    constexpr double kRPosInit{0.08};
    constexpr double kQAccelZ{0.02};
    constexpr double kQTheta{0.05};
    constexpr double kQOmega{0.40};
    constexpr double kPredMaxShift{0.80};
    constexpr float kMinBoxPx{40.0F};
    constexpr double kSwitchDeadZone{0.17};
    constexpr double kSelPosWeight{0.45};
    constexpr double kLockGateBox{2.5};       // CTRV/旋转
    constexpr double kLockGateBoxNormal{3.0}; // 非CTRV，略强于2.5，避免把邻板纳入
    constexpr int kSwitchConfirmFramesNormal{8}; // 非CTRV换板更保守
    constexpr double kCandSameBox{0.5};
    constexpr int kSwitchConfirmFrames{3};
    constexpr double kDistRatioMax{1.8};
    constexpr double kDistRatioMin{0.55};
    constexpr double kDistJumpRatio{1.35};
    constexpr int kDistRejectMax{12};
    constexpr double kCornerNoisePx{3.0};
    constexpr double kSigLatMin{0.002};
    constexpr double kSigLatMax{0.05};
    constexpr double kSigDepMin{0.01};
    constexpr double kSigDepMax{0.60};
    constexpr float kLatencyS{0.040F};
    // 检测/能量机关常量（原 lesson03 匿名 namespace）
    constexpr int kDetInput{640};
    constexpr float kDetConfThres{0.25F};
    constexpr float kDetNmsThres{0.45F};
    constexpr float kRuneMatchThres{0.70F};
    constexpr float kRuneRatioLo{0.8F};
    constexpr float kRuneRatioHi{3.4F};
    constexpr int kRuneLostMax{3};
    constexpr int kRuneEscape{5};
    constexpr double kPredBaselineMm{0.0};
    // 伺服常量（原 aim_servo 匿名 namespace）
    constexpr double kPitchSign{+1.0};
    constexpr double kElevLimit{25.0 * M_PI / 180.0};
    constexpr double kYawDeadband{1.0 * M_PI / 180.0};
    constexpr double kLevelPitchDeg{25.0};
    constexpr double kLevelCmd{kLevelPitchDeg * M_PI / 180.0};
    constexpr double kPitchLimit{0.785};
  } // namespace tune

  // ---------- 运行时可改参数（原 ballistics.hpp）----------
  struct Tunables
  {
    // ---- 改动 I1：参考轨迹生成器 ----
    double traj_lead_s{0.0};  // s，速度前馈的提前时间（144229 实测：0.055 太大）
    double traj_acc_lim{0.0}; // 预留（仿真器云台无惯性，暂不使用）
    bool traj_enable{true};   // 关掉即退回旧的 LPF + 分轴限速
    double traj_k_yaw{0.45};  // 方位目标角比例（144229 实测：1.0 会 bang-bang 振荡）
    bool traj_lpf{true};      // 参考角先过低通（恢复 144229 丢掉的那一级平滑）
    double pred_lead_s{0.25};
    double pitch_max_rate{0.15};
    double yaw_rate_low{0.30};
    double yaw_rate_high{1.00};
    double gimbal_lpf{0.25};
    double pitch_offset{-1.25 * M_PI / 180.0};
    double yaw_offset{0.0};
    int g2w_mode{1};
    bool aim_use_filtered{true};
    bool aim_trace{true};
    int aim_trace_every{10};
    bool aim_clamp_vz{true};
    double aim_vz_limit{0.30};

    // ---- 改动 B：延迟预算 + 物理前馈（Step B）----
    // 伺服环路等效滞后（参考必须领先光轴多少秒）。
    // 20261130_155703 实测：参考领先光轴 = 0.616·ω，而 dt/(αK) 公式只给 0.267·ω；
    // 光轴落后目标 0.137·ω ⇒ 平移靶命中率只有 ~35%（静止靶 99%）。
    // 差值的来源：相对式指令用**图像时刻**的 gy 做基准（多出 ω·latency/K ≈0.22ω）+ LPF/增益。
    // 补偿：把 t_lag 提到实测值 0.6（目标：光轴领先目标 ≈ω·(t_f+Δt₁)≈0.18ω）。
    // 0 = 自动（t_lag = dt/(αK) + 延迟/K，随帧率自适应；GPU 后 43fps 约 0.34 s）；
    // >0 = 手动固定（旧行为）。20261130_212008：固定 0.6 在 43 fps 下系统性超前
    // （有效提前量 0.31~0.46 s，需要的是 0.17 s），故默认改回自动。
    double loop_lag_s{0.0};
    double lat_cmd_s{0.030};  // 指令下发→云台执行（约一帧，可标定）
    double lat_fire_s{0.020}; // 开火机构延迟（s）
    double lead_scale{1.0};   // 提前量缩放：出现超前振荡时先降它
    // stepE Rbest：0.15→0.3，回到 2026-11-30_222052（dps 29.8）的 scale。
    // 该轮实测：eff 0.177、相位差 0.404/0.217、acc std 0.284、命中 600 发 229 中（dps 29.8）。
    double lead_acc_scale{0.30};
    // X4：平移靶 yaw 前馈系数；实测 +0.70 拟合最好（不是负号）。
    double lead_yaw_rate_scale{0.70};
    // X4.1：pitch 前馈（目标1 z 正弦），先给保守值，AB 验证。
    // X4.4 数据：rate=1.0 单独无收益且 target0 掉点；默认改回 0。
    double lead_pitch_rate_scale{0.0};
    double lead_pitch_acc_scale{0.30};
    // XM2.3：CA 量测 R 自适应（运行开关见 runtime_config.hpp）
    // XM2.5：CA 预测速度/加速度缩放；离线 target1 拟合 0.75 最好。
    double ca_vel_scale{1.0};
    double ca_acc_scale{1.0};
    // XM2.6：用预测残差自适应调整 vel_scale（运行开关见 runtime_config.hpp）。
    // XM3.2：Singer
    double singer_tau{0.8};
    double singer_sigma_a{1.5};
    double singer_vel_scale{1.0};
    double singer_acc_scale{1.0};
    // XM2.8：CA 预测点接入控制链（默认关，测试用）
    double ca_control_scale{1.0};
    // XM2.7：EKF-CTRV 接管判据（迟滞）
    // XM2.9：ROI 策略
    double roi_normal_factor{3.0};  // 比旧2.5稍大
    double roi_ctrv_factor{4.5};    // CTRV 时扩框
    double roi_ctrv_ring_factor{1.5};
    int roi_lost_frames{2};         // 连续丢失>=2帧回全图
    int roi_reacquire_frames{3};    // 重新锁定后先全图3帧
    double ctrv_enter_omega{0.60}; // rad/s
    double ctrv_exit_omega{0.30};
    int ctrv_confirm_frames{5};
    double ca_residual_ref{0.10}; // m, 250ms 预测残差参考
    double lead_max{10.0 * M_PI / 180.0}; // 提前量钳位（rad）
                                          // 实测：t_ff≈0.52 s，目标峰值 18°/s ⇒ 需 9.3°；
                                          // 6° 时约 28% 的帧被钳（峰值欠提前 1.4~3.3°）
    double lead_ema_alpha{0.20};          // 提前量 EMA 系数（越小越平滑、越滞后）
    double yaw_ff_min_rate{0.03};         // 视线角速度死区（rad/s，≈1.7°/s）
    double yaw_ff_max_rate{0.785};        // 视线角速度野值上限（rad/s=45°/s，超过视为尖峰丢弃）
    // 端点冻结开火（可选，0=关闭）：目标在平移、但角速度接近 0（即端点附近）时禁发。
    // 只影响开火，不改云台指向，因此不会"降速"；代价是端点附近的击发机会减少。
    double fire_end_freeze_rate{0.0}; // rad/s，建议 0.07（≈4°/s）开启

    // ---- 改动 U2：角度 EKF（角度优先架构）----
    // 20261130_220302 标定：CA 的角加速度状态 std=0.315 rad/s²，
    // 而真实值 ω²A ≈ 0.034 —— 噪声是信号的 10 倍（73% 的帧 |c|>0.1），
    // 说明 jerk PSD 给大了。0.12→0.03 把加速度状态压回 ~0.16，牺牲一点响应换稳定。
    // 20261201_122317：q=0.03 时 acc std 仍 0.268（49% 帧 |acc|>0.1），
    // 说明加速度状态被量测噪声主导，q 再降一档；同时把加速度项权重减半。
    // stepE Rbest：0.01→0.03，回到 2026-11-30_222052（dps 29.8）的 q。
    // 164742 的 R1 只把 scale 提到 0.5、q 仍是 0.01，相位差反而变差（0.52 vs 0.40）。
    double ang_q_az{0.03};   // CA 模型的 jerk 功率谱 (rad²/s⁵)
                             // 0.08→0.12：端点角速度响应快一点（离线端点误差 1.48→1.39°），
                             //  代价是噪声略增（巡航误差 0.67→0.64 基本不变）
    double ang_q_el{0.03};   // 相对仰角角速度过程噪声 (rad²/s³)
    double ang_r_az{4.9e-5}; // 方位量测噪声方差 (rad²，≈0.4°)
    double ang_r_el{4.9e-5}; // 仰角量测噪声方差 (rad²，≈0.4°)

    // ---- 改动 T：固定点命中时刻求解（云台时间模型 + 开火窗口）----
    // 两轴分开：俯仰被 g_pitch_max_rate 限在 0.15 rad/s，比偏航慢一个量级
    double gimbal_wmax_yaw{1.0};    // 偏航有效最大角速度（rad/s；= traj 高档）
    double gimbal_amax_yaw{8.0};    // 偏航有效最大角加速度（rad/s²）
    double gimbal_wmax_pitch{0.15}; // 俯仰有效最大角速度（rad/s）
    double gimbal_amax_pitch{2.0};  // 俯仰有效最大角加速度（rad/s²）
    double tau_settle{0.04};        // 到位稳定时间（s）
    double fire_max_flight_s{0.35}; // 超过这个飞行时间视为不可击发（弱模型不盲发）
    double ref_horizon_max{0.25};   // 伺服参考外推的保守上限（s），防止大误差时过冲

    // ---- 改动 G：检测推理设备（GPU）----
    // true=优先 CUDA EP（需要 GPU 版 onnxruntime + 匹配的 CUDA/cuDNN）；失败自动回退 CPU。
    bool det_use_cuda{true};

    // ---- 改动 F：开火门控（2026-11-30，stepC）----
    // 旧判据 |cmd−反馈|<0.5° 在匀速跟踪时永远不满足（稳态 cmd−gy = K·e ≈1.7°）⇒ 整轮 0 击发。
    // 新判据改为"现在开火能不能打中"：
    double fire_dir_tol_deg{1.0};       // ① 偏航发射方向残差 |fs.yaw| 上限（度）
    double fire_pitch_res_tol_deg{0.6}; // ② 俯仰残差 |elev+drop−pitch_offset| 上限（度）
    double fire_conf_tol_deg{0.8};      // ③ 角度 KF 角度不确定度 √P00 上限（度）
    double fire_cmd_tol_deg{3.0};       // ④ cmd vs 反馈 粗检上限（度，防指令未执行）
    // 临时测试：固定频率连发（绕过上面 ①~④，只要求"有目标"）。
    // 仿真器端：空格手射受 projectile.cooldown=0.05 s（20 Hz）限制；
    // 这里发 1000 Hz 请求，经仿真器 FireRateLimiter(10 Hz) 平均后约 9 Hz
    // 置 0 即恢复正式门控。
    double fire_test_hz{1000.0};
    // P1: 整车 9 状态跟踪器（单板 freeze；部署版默认启用；A/B 时改 false）
    bool use_vehicle_tracker{true};
    double vehicle_radius{0.212};

    // 临时门限：目标速度低于阈值时，云台停在当前角（shoot=false）
    bool slow_hold_enable{false};
    double slow_hold_enter_speed{0.15}; // m/s
    double slow_hold_exit_speed{0.20};  // m/s
  };
  inline Tunables g_tune;

  // ---------- 兼容别名 ----------
  inline double &g_pred_lead_s = g_tune.pred_lead_s;
  inline double &g_pitch_max_rate = g_tune.pitch_max_rate;
  inline double &g_yaw_rate_low = g_tune.yaw_rate_low;
  inline double &g_yaw_rate_high = g_tune.yaw_rate_high;
  inline double &g_gimbal_lpf = g_tune.gimbal_lpf;
  inline double &g_pitch_offset = g_tune.pitch_offset;
  inline double &g_yaw_offset = g_tune.yaw_offset;
  inline int &g_g2w_mode = g_tune.g2w_mode;
  inline bool &g_aim_use_filtered = g_tune.aim_use_filtered;
  inline bool &g_aim_trace = g_tune.aim_trace;
  inline int &g_aim_trace_every = g_tune.aim_trace_every;
  inline bool &g_aim_clamp_vz = g_tune.aim_clamp_vz;
  inline double &g_aim_vz_limit = g_tune.aim_vz_limit;
} // namespace training
