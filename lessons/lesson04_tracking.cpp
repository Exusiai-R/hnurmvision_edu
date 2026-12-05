#include "lessons.hpp"
#include "runtime_config.hpp"
#include "debug_flags.hpp"
#include "ballistics.hpp"
#include "kalman_cv.hpp"
#include "aim_state.hpp" // 改动 H3：显示预测用角度 KF（上一帧状态）
#include "pipeline_trace.hpp"
#include "l4_frames/l4_frames.hpp"
#include "l4_observe/l4_observe.hpp"
#include "tuning.hpp"

#include <opencv2/calib3d.hpp>

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <vector>

namespace training
{
  // 第四讲：位姿、坐标与基础跟踪
  //
  // 输入格式：
  //   detections : const std::vector<Detection>&，第三讲输出的本帧观测
  //                mode=kArmor 时是装甲板，mode=kRune 时是符文叶片
  //                符文叶片的 Detection::center 里带着 R 标圆心（全帧共享）
  //   mode       : DetMode，决定解算分支：
  //                · kArmor：用装甲板四角 + 大小板物理尺寸做 solvePnP
  //                · kRune ：叶片四角 + 圆心 -> 极坐标 (r, θ)，再做角速度估计
  //   timestamp  : TimePoint，本帧图像时刻只能与其他 TimePoint 求时间差
  //   imu_q      : const Eigen::Quaterniond&，图像时刻的归一化姿态四元数
  //   calibration: const CameraCalibration&：
  //                matrix=3x3 CV_64F 相机内参distortion=1x5 CV_64F 畸变
  //                camera_to_gimbal=相机到云台的 3x3 旋转矩阵
  //                camera_to_gimbal_translation=相机到云台平移，单位 m
  //   state      : TrackingState&，仅本讲使用的跨帧状态函数需要原地更新
  //
  // 输出格式：
  //   std::optional<Target>有目标时：
  //   - position : IMU 稳定参考系中、相对云台原点的目标向量，单位 m
  //   - velocity : 同一参考坐标系中的目标速度，单位 m/s
  //   本课程统一使用 x 向前、y 向左、z 向上的右手坐标系
  //   无有效观测、PnP 失败或跟踪未建立时返回 std::nullopt
  //
  // 打符思路：
  //   1) 叶片中心 b = 四角均值R 标圆心 C 来自 Detection::center
  //   2) r = ‖b − C‖，θ = atan2(b.y − C.y, b.x − C.x)
  //   3) ω = Δθ/Δt（注意 ±π 展开，用 std::remainder）
  //   4) 叶片三维位置用四角 solvePnP击打点是"叶片绕 C 旋转 ω·t_flight 后"的位置
  //   5) 只用 1 片叶子也能解：r 与 θ 都来自这一片 + 圆心

  namespace
  {
    // 改动 G2：参数已统一到 include/tuning.hpp（namespace training::tune）
    using namespace training::tune;
    // 装甲板物理尺寸（m）
    // 预测提前量 n 走 training::g_pred_lead_s（默认 0.25 s，可运行时切换）

    // ---------- 卡尔曼噪声参数 ----------
    // 关键：configure() 之前从未被调用，滤波器一直用默认 q_accel=8 m/s²，
    // 意味着每帧速度允许抖动 √(q·dt) ≈ 0.68 m/s，
    // 预测 250 ms 时被放大成 ±170 mm —— 这就是"静止靶也抖"的根因。
    // ---- 整车运动状态判定的门限 ----
    // 自旋检测开关。当前**关闭**：CTRV 的 ω 在平移时会被噪声推到 ±12，
    // 一旦误判成自旋就又会用 CTRV 出预测（正是要修的那个 bug）。
    // 自旋任务重启时，应先实现"换板率"判据（相邻两帧位置跳 > 0.25 m 计一次），
    // 再打开这个开关。
    // 预测位移上限：速度估计有噪声时，0.25 s 外推会把误差放大成米级跳变

    // ---------- 观测有效性门限 ----------
    // 切板死区：新候选正面度必须比锁定板高这么多才切（0.17 ≈ 10°）
    // ---- 改动 D 的参数 ----
    // 旋转 EKF：omega 超过它才认为是旋转靶；装甲板 yaw 的量测噪声
    // 整车观测（多板圆周 EKF）。打开后旋转段用它的预测；关闭则退回纯 CTRV。
    // 2026-11-17 复原：11-16 09:35 的版本是 false。
    // 打开后平移靶的 ω 会被毛刺带到 ±12（kMaxOmega 限幅），
    // radius_trusted() 又偶发放行 ⇒ predict_future 按圆周外推 ⇒ 预测直接飞掉。
    // 时间维度的距离比：超过它认为换了个物体（不是同一块板）
    // 连续被门 2b 拒绝多少帧后强制重新同步（防止 EMA 陈旧导致永久锁死）

    // 噪声量测模型（距离自适应）
    // 由针孔几何推出：
    //   深度 Z = fx·W/w   ->  ∂Z/∂w = −Z²/(fx·W)
    //   横向 X = Z·u/fx   ->  ∂X/∂u = Z/fx
    // 因此角点像素噪声 σ_px 传播成
    //   横向 σ_lat = Z·σ_px/fx        （∝ Z）
    //   深度 σ_dep = Z²·σ_px/(fx·W)   （∝ Z²，且与板宽 W 成反比）
    // 2 m、小板(135 mm)、σ_px=3 px：σ_lat≈4.6 mm，σ_dep≈82 mm（实测 80 mm）

    // 用二维框宽估测距离（针孔模型，不需要 PnP）：
    //   像素宽 w = fx * W / Z  ->  Z ≈ fx * W / w
    double estimate_distance(const Detection &d, double fx)
    {
      const double W = d.large_armor ? kLargeW : kSmallW;
      const double w = std::max(static_cast<double>(d.box.width), 1.0);
      return fx * W / w;
    }

    // 装甲板"正面度"：≈ cos(法向与视线夹角)
    //
    // ⚠ 旧实现是**退化**的：它先用框宽反算深度 z = fx·W/w，再算
    //     w·z/(fx·W) = w·(fx·W/w)/(fx·W) ≡ 1.0
    //   对任何正常框宽都恒等于 1，于是"选正面度最大者"退化成
    //   "取检测列表里的第一个" —— 这正是实测 4.9~9.4 次/秒换板的根因。
    //
    // 正确做法：用**板的高宽比**。板物理尺寸 W×H，正对时宽高比 = W/H；
    // 偏转 α 后投影宽 = W·cosα，投影高不变 ⇒
    //     cosα = (投影宽/投影高) / (W/H)
    // 宽高从四个关键点取（比轴对齐 AABB 更可靠）。
    double frontality(const Detection &d)
    {
      const cv::Point2f *c = d.corners.data();
      const double w = 0.5 * (cv::norm(c[1] - c[0]) + cv::norm(c[2] - c[3]));
      const double h = 0.5 * (cv::norm(c[3] - c[0]) + cv::norm(c[2] - c[1]));
      if (h < 1e-6 || w < 1e-6)
        return 0.0;
      const double W = d.large_armor ? kLargeW : kSmallW;
      const double nominal = W / kArmorH; // 正对时的宽高比
      return std::clamp((w / h) / nominal, 0.0, 1.0);
    }

    cv::Point2f center_of(const cv::Point2f c[4])
    {
      return (c[0] + c[1] + c[2] + c[3]) * 0.25F;
    }
  } // namespace

  std::optional<Target> lesson04_tracking(const std::vector<Detection> &detections,
                                          DetMode mode,
                                          TimePoint timestamp,
                                          const Eigen::Quaterniond &imu_q,
                                          const CameraCalibration &calibration,
                                          TrackingState &state)
  {
    // ===== 实现区 BEGIN =====

    // 暂不实现打符
    if (mode != DetMode::kArmor)
      return std::nullopt;

    // 本帧没有有效观测时的统一降级（检测为空/PnP 失败）
    const auto degrade = [&state]() -> std::optional<Target>
    {
      state.selected_idx = -1; // 本帧没有真正选中任何板（日志据此判断）
      if (state.phase == TrackingState::Phase::kTracking ||
          state.phase == TrackingState::Phase::kTempLost)
      {
        if (++state.lost_frames > kTempLostMax)
        {
          state.phase = TrackingState::Phase::kLost;
          state.vehicle.reset(); // 真丢失才清整车跟踪器
          state.ca.reset();
          state.ca_valid = false;
          state.ca_updates = 0;
          state.singer_updates = 0;
          state.singer_valid = false;
          state.singer.reset();
          state.stable_class_id = -1;
          state.stable_class_votes = 0;
          state.ca_prev_pred_valid = false;
          state.ca_pred_residual_ema = 0.0;
          state.ca_vel_scale_used = training::g_tune.ca_vel_scale;
          state.p1_prev_center_valid = false;
          state.ctrv_active = false;
          state.ctrv_votes = 0;
          state.same_target_frames = 0;
        }
        else
        {
          state.phase = TrackingState::Phase::kTempLost; // 保留 P1 中心，供重捕获
        }
      }
      else
      {
        state.phase = TrackingState::Phase::kLost;
        state.vehicle.reset();
        state.same_target_frames = 0;
      }
      state.has_pred = false;
      return std::nullopt;
    };

    // 空结果降级
    if (calibration.matrix.empty() || detections.empty())
      return degrade();

    // 1. 筛选：通过二维框宽估测的距离筛选
    const double fx{calibration.matrix.at<double>(0, 0)};

    // ==================== 改动 D：选板稳健化 ====================
    // 旧逻辑的两个致命问题（实测 4.9~9.4 次/秒换板）：
    //   ① frontality 恒等于 1.0（见其定义处注释）⇒ "取最大正面度" = "取第一个"
    //   ② 锁定板一旦不在 dpx 半径内，就掉进那个"取第一个"的全局选择 ⇒ 乱切
    //
    // 新逻辑四条：
    //   D1 打分 = 真正面度 − 位置连续性惩罚（离预测位置越远越扣分）
    //   D2 切换必须连续 kSwitchConfirmFrames 帧胜出
    //   D3 位置比较用**预测像素位置**（上一帧位置 + 像素速度 × dt）
    //   D4 class_id（板编号）作为"同一块板"的硬身份，优先保持
    {
      // D3：本帧的预测像素位置。state.last_stamp 此处还没更新，仍是上一帧。
      double dt_sel{0.031};
      if (state.last_stamp.time_since_epoch().count() != 0)
        dt_sel = std::clamp(
            std::chrono::duration<double>(timestamp - state.last_stamp).count(), 0.005, 0.2);
      const cv::Point2f pred_px{
          state.target_px.x + state.px_velocity.x * static_cast<float>(dt_sel),
          state.target_px.y + state.px_velocity.y * static_cast<float>(dt_sel)};

      auto score_of = [&](size_t i) -> double
      {
        const double face{frontality(detections[i])};
        const double w{std::max(static_cast<double>(detections[i].box.width), 8.0)};
        const cv::Point2f c{center_of(detections[i].corners.data())};
        const double dpx{(state.target_px.x >= 0.0F) ? cv::norm(c - pred_px) : 0.0};
        return face - kSelPosWeight * (dpx / w);
      };

      const bool ctrv_like =
          state.ctrv_active || state.motion == TrackingState::Motion::kSpinning;
      const double lock_gate_box =
          ctrv_like ? kLockGateBox : kLockGateBoxNormal;
      const int switch_confirm_frames =
          ctrv_like ? kSwitchConfirmFrames : kSwitchConfirmFramesNormal;

      int global_idx{-1};
      double global_score{-1e9};
      int lock_idx{-1};
      double lock_score{-1e9};
      double lock_dpx{1e9};
      for (size_t i{0}; i < detections.size(); ++i)
      {
        if (detections[i].box.width < kMinBoxPx)
          continue;
        const double sc{score_of(i)};
        if (sc > global_score)
        {
          global_score = sc;
          global_idx = static_cast<int>(i);
        }
        // 同一块板：**位置**是身份（编号会抖——代码注释里早就记过"310 次换号里
        // 142 次位置几乎没动"，所以不能拿 class_id 当身份）
        const cv::Point2f c{center_of(detections[i].corners.data())};
        const double w{std::max(static_cast<double>(detections[i].box.width), 8.0)};
        const double dpx{cv::norm(c - pred_px)};
        if (state.lock_class_id >= 0 && dpx < lock_gate_box * w)
        {
          // 同一块板：位置优先，避免侧面两块板 frontality 翻转导致抢锁。
          const double tol{0.05 * w};
          if (dpx < lock_dpx - tol ||
              (std::abs(dpx - lock_dpx) <= tol && sc > lock_score))
          {
            lock_dpx = dpx;
            lock_score = sc;
            lock_idx = static_cast<int>(i);
          }
        }
      }
      if (global_idx < 0)
        return std::nullopt;

      // X3.3：TEMP_LOST 重捕获时，候选板必须和已确认车辆编号一致
      if (state.vehicle_id_confirmed_valid && lock_idx >= 0)
      {
        const auto &ld = detections[static_cast<size_t>(lock_idx)];
        if (ld.vehicle_id_valid && ld.vehicle_id != state.vehicle_id_confirmed)
          lock_idx = -1;
      }

      if (state.lock_class_id < 0)
      {
        // 还没上锁：直接用全局最优，并立刻上锁
        state.ca.reset();
        state.ca_valid = false;
        state.ca_updates = 0;
        state.singer_updates = 0;
        state.singer_valid = false;
        state.singer.reset();
        state.stable_class_id = -1;
        state.stable_class_votes = 0;
        state.ca_prev_pred_valid = false;
        state.ca_pred_residual_ema = 0.0;
        state.ca_vel_scale_used = training::g_tune.ca_vel_scale;
        state.p1_prev_center_valid = false;
        state.ctrv_active = false;
        state.ctrv_votes = 0;
        state.selected_idx = global_idx;
        state.lock_class_id = detections[static_cast<size_t>(global_idx)].class_id;
        state.lock_miss = 0;
        state.cand_frames = 0;
        state.cand_class_id = -1;
      }
      else if (lock_idx >= 0)
      {
        // 锁定的板仍可见 ⇒ 只用它，不参与"谁更正对"的竞争
        state.selected_idx = lock_idx;
        state.lock_miss = 0;
        state.cand_frames = 0;
        state.cand_class_id = -1;
      }
      else
      {
        // 锁定的板这一帧没找到
        ++state.lock_miss;
        const Detection &gd{detections[static_cast<size_t>(global_idx)]};
        const int gid{gd.class_id};
        // X3.3：TEMP_LOST 重捕获只接受同一车辆编号；unknown 不确认换板
        if (state.vehicle_id_confirmed_valid)
        {
          if (!gd.vehicle_id_valid || gd.vehicle_id != state.vehicle_id_confirmed)
            return degrade();
        }
        const cv::Point2f gpx{center_of(gd.corners.data())};
        const double gwx{std::max(static_cast<double>(gd.box.width), 8.0)};
        // 候选的身份同样是**位置**：与上一帧候选中心足够近才算同一块
        const bool same_cand{
            state.cand_px.x >= 0.0F && cv::norm(gpx - state.cand_px) < kCandSameBox * gwx};
        if (same_cand)
          ++state.cand_frames;
        else
        {
          state.cand_frames = 1;
          state.cand_px = gpx;
        }
        state.cand_class_id = gid;
        if (state.cand_frames >= switch_confirm_frames)
        {
          // D2：连续 kSwitchConfirmFrames 帧胜出 ⇒ 认可换板
          if (training::dbg::sel)
            std::printf("[sel] 换板 %d → %d（连续 %d 帧，累计丢失 %d 帧）\n",
                        state.lock_class_id, gid, state.cand_frames, state.lock_miss);
          std::fflush(stdout);
          state.lock_class_id = gid;
          state.stable_class_id = -1;
          state.stable_class_votes = 0;
          state.p1_prev_center_valid = false;
          state.ctrv_active = false;
          state.ctrv_votes = 0;
          state.lock_miss = 0;
          state.cand_frames = 0;
          state.cand_class_id = -1;
          state.cand_px = cv::Point2f{-1.0F, -1.0F};
          state.selected_idx = global_idx;
        }
        else
        {
          // 还没确认：这一帧**不给观测**，避免把别的高面当成我们的板
          // （状态机允许 TEMP_LOST 10 帧，可容忍 1~2 帧的空档）
          return degrade();
        }
      }
    }

    if (state.selected_idx < 0)
      return std::nullopt;
    const int best_idx{state.selected_idx};
    const Detection &d{detections[static_cast<size_t>(best_idx)]};
    const cv::Point2f px{center_of(d.corners.data())};

    // 改动 D3：维护像素速度（旧代码里 state.px_velocity 从来没被赋值，一直是 0）
    if (state.target_px.x >= 0.0F)
    {
      double dt_v{0.031};
      if (state.last_stamp.time_since_epoch().count() != 0)
        dt_v = std::clamp(
            std::chrono::duration<double>(timestamp - state.last_stamp).count(), 0.005, 0.2);
      const cv::Point2f v_now{(px.x - state.target_px.x) / static_cast<float>(dt_v),
                              (px.y - state.target_px.y) / static_cast<float>(dt_v)};
      state.px_velocity = 0.7F * state.px_velocity + 0.3F * v_now;
    }

    // 注：半径先验原本由 spin_ekf 设置；改动 G1 移除 ekf_spin 后此注释仅作历史记录，
    // 旧的 SpinModel 已不再参与主链路，这里不再调用它的接口。

    // 2. PnP解算
    cv::Vec3d rvec, tvec;
    double err_px{0.0};
    l4_observe::PnpDebug pnp_dbg;
    if (!l4_observe::solve_armor(d, calibration, rvec, tvec, err_px, &pnp_dbg))
      return degrade(); // PnP 失败返回本帧无有效观测

    // 3. 坐标变换
    const Eigen::Vector3d p_cam(tvec[0], tvec[1], tvec[2]);

    // 门 2b：时间维度——距离不能突然跳变。
    // 实测（2026-11-16）：选板偶尔挑到 4~5.4 m 的远处目标（正常 2.7 m），
    // 它的 z 更高（2.9 m vs 1.9 m），一帧就把垂直估计拽上去 → 上下抖动。
    {
      const double d_now = p_cam.norm();
      const bool jump =
          state.dist_ema > 0.5 &&
          (d_now > kDistJumpRatio * state.dist_ema || d_now < state.dist_ema / kDistJumpRatio);

      if (jump)
      {
        // 逃生：连续拒绝超过 kDistRejectMax 帧，说明是我们自己的 EMA 陈旧了
        // （目标真的走远了/靠近了），此时重新同步，不能永久锁死。
        if (++state.dist_reject > kDistRejectMax)
        {
          state.dist_ema = d_now;
          state.dist_reject = 0;
        }
        else
        {
          return degrade();
        }
      }
      else
      {
        state.dist_reject = 0;
        state.dist_ema = (state.dist_ema > 0.0) ? 0.9 * state.dist_ema + 0.1 * d_now : d_now;
      }
    }

    // 门 2：PnP 距离必须与单目估距一致。
    // 远处小目标（框 30 px）会被解到 16 m，重投影反而更小（0.31 px），
    // 所以重投影门限拦不住，只能靠两路距离互相校验。
    {
      const double d_pnp = p_cam.norm();
      const double d_mono = estimate_distance(d, fx);
      if (d_mono > 0.1 && (d_pnp > kDistRatioMax * d_mono || d_pnp < kDistRatioMin * d_mono))
        return degrade();
    }
    const Eigen::Vector3d p_world(l4_frames::to_world(p_cam, calibration, imu_q));
    Eigen::Matrix3d R_meas = Eigen::Matrix3d::Identity();
    double armor_yaw_hint = 0.0;
    bool armor_yaw_valid = false;

    // 云台快速转动时，imu 四元数与图像时刻不同步，世界系位置会额外摆动。
    // 用"相对上一帧的转角"放大量测噪声，让滤波器自动降低对这类帧的信任。
    double inflate = 1.0;
    if (state.has_prev_q)
    {
      const double dq = state.prev_q.angularDistance(imu_q); // rad，两帧转角
      const double dtq =
          std::max(std::chrono::duration<double>(timestamp - state.prev_q_stamp).count(), 1e-3);
      const double rate = dq / dtq;                     // rad/s
      inflate = 1.0 + std::clamp(rate / 2.0, 0.0, 8.0); // 2 rad/s 起明显放大
    }
    state.prev_q = imu_q;
    state.prev_q_stamp = timestamp;
    state.has_prev_q = true;

    // 两个滤波器都要给各向异性 R：CV 现在是"静止 + 平移"的主滤波器，
    // 只在对比开关打开时才设 R 会让它退化成标量噪声。
    R_meas = l4_observe::measurement_covariance(d, p_cam, calibration, imu_q, inflate);
    state.kf.set_R(R_meas);
    state.ekf.set_R(R_meas);

    // P1：从选中板的 PnP 旋转取“板法向”的世界方位，作为整车 yaw 初值。
    // 可见板的法向应朝向相机；用 -p_world 判断方向，避免 PnP z 轴反向。
    try
    {
      cv::Mat Rmat;
      cv::Rodrigues(rvec, Rmat);
      Eigen::Matrix3d R_armor_cam;
      for (int r = 0; r < 3; ++r)
        for (int cix = 0; cix < 3; ++cix)
          R_armor_cam(r, cix) = Rmat.at<double>(r, cix);
      const Eigen::Matrix3d R_c2g =
          (calibration.camera_to_gimbal.rows() == 3 &&
           calibration.camera_to_gimbal.cols() == 3)
              ? calibration.camera_to_gimbal
              : Eigen::Matrix3d::Identity();
      Eigen::Vector3d n = (l4_frames::r_gimbal_to_world(imu_q) * R_c2g * R_armor_cam).col(2);
      n.z() = 0.0;
      if (n.head<2>().norm() > 1e-6)
      {
        n.normalize();
        if (n.dot(-p_world) < 0.0)
          n = -n;
        armor_yaw_hint = std::atan2(n.y(), n.x());
        armor_yaw_valid = true;
      }
    }
    catch (const cv::Exception &)
    {
      armor_yaw_valid = false;
    }

    if (training::g_pipeline_trace.enabled())
    {
      std::ostringstream f;
      f << "\"class_id\":" << d.class_id
        << ",\"large\":" << (d.large_armor ? 1 : 0)
        << ",\"p_cam\":" << training::PipelineTrace::v3(p_cam)
        << ",\"p_world\":" << training::PipelineTrace::v3(p_world)
        << ",\"reproj_px\":" << err_px
        << ",\"cov_diag\":[" << R_meas(0, 0) << ',' << R_meas(1, 1) << ',' << R_meas(2, 2) << ']'
        << ",\"armor_yaw_valid\":" << (armor_yaw_valid ? 1 : 0)
        << ",\"armor_yaw_deg\":" << (armor_yaw_hint * 180.0 / M_PI)
        << ",\"vehicle_id\":" << d.class_id
        << ",\"vehicle_id_valid\":" << ((d.class_id >= 1 && d.class_id <= 5) ? 1 : 0)
        << ",\"vehicle_id_src\":\"dnn\"";
      training::g_pipeline_trace.write("observe", timestamp, f.str());
    }

    // 4. 选板
    // 类别时序投票：位置不变但 YOLO 类别抖动时，保持稳定类别。
    if (state.stable_class_id < 0)
    {
      state.stable_class_id = d.class_id;
      state.stable_class_votes = 0;
    }
    else if (d.class_id == state.stable_class_id)
    {
      state.stable_class_votes = 0;
    }
    else if (++state.stable_class_votes >= 5)
    {
      state.stable_class_id = d.class_id;
      state.stable_class_votes = 0;
    }

    // 编号会抖（实测 310 次换号里 142 次位置几乎没动），所以不能只看 class_id：
    // 位置极近时视为同一块，即使编号变了。
    const float px_shift = (state.target_px.x >= 0.0F)
                               ? static_cast<float>(cv::norm(px - state.target_px))
                               : 1e9F;
    const float box_w = std::max(d.box.width, 8.0F);
    const bool same{(state.target_px.x >= 0.0F) &&
                    (px_shift < 1.0F * box_w) &&
                    (state.target_class_id == state.stable_class_id ||
                     px_shift < 0.35F * box_w)};

    if (same)
      ++state.same_target_frames;
    else
      state.same_target_frames = 1;

    switch (state.phase)
    {
    case TrackingState::Phase::kLost:
    case TrackingState::Phase::kDetecting:
      state.phase = (state.same_target_frames >= kDetectFrames)
                        ? TrackingState::Phase::kTracking
                        : TrackingState::Phase::kDetecting;
      break;

    case TrackingState::Phase::kTempLost:
    case TrackingState::Phase::kTracking:
      state.phase = TrackingState::Phase::kTracking;
      break;
    }

    state.lost_frames = 0;
    state.target_class_id = state.stable_class_id;
    if (training::g_pipeline_trace.enabled())
    {
      std::ostringstream f;
      f << "\"selected_idx\":" << state.selected_idx
        << ",\"class_id\":" << d.class_id
        << ",\"same_frames\":" << state.same_target_frames
        << ",\"phase\":" << static_cast<int>(state.phase)
        << ",\"box_w\":" << d.box.width;
      training::g_pipeline_trace.write("select", timestamp, f.str());
    }
    state.target_px = px;
    state.target_box_px = d.box.width;
    state.distance_m = p_cam.norm();
    state.reproj_err_px = err_px;

    // 5. 匀速卡尔曼滤波
    double dt{0.0};
    if (state.last_stamp.time_since_epoch().count() != 0)
      dt = std::chrono::duration<double>(timestamp - state.last_stamp).count();
    state.last_stamp = timestamp;

    // 流水线延迟：图像时刻 -> 现在（含传输、推理、决策）。
    // 同济把这类延迟单独列出来（图像传输 + 处理 + 通信 + 控制 ≈15 ms），
    // 并指出预测时间必须把它们加在飞行时间之外，否则瞄准系统性滞后。
    {
      const auto now_tp = std::chrono::steady_clock::now();
      const double lat = std::chrono::duration<double>(now_tp - timestamp).count();
      state.pipeline_latency_s = std::clamp(lat, 0.0, 0.5);
    }

    // 用 CTRV-EKF 同时覆盖两种目标：
    //   · 直线平移：ω≈0，退化成匀速模型
    //   · 小陀螺/前哨站：ω 描述绕车体中心的圆周运动（匀速卡尔曼在这里必然跟不上）
    if (!state.ekf.initialized())
    {
      state.ekf.configure(kQAccel, kQAccelZ, kQTheta, kQOmega, kRPosInit);
      state.ekf.init(p_world);
    }
    else
    {
      state.ekf.predict(dt);
      state.ekf.update(p_world);
    }

    state.position = state.ekf.position();
    state.velocity = state.ekf.velocity();
    // 只对外报告"真的在自旋"时的 ω。CTRV 在后台的 ω 可能被噪声带大，
    // 直接写进日志会让人误以为又发散了。
    state.spin_rate = 0.0;

    // XM2.7：CTRV 接管判据；只有 |ω| 连续超过门限才 active。
    {
      const double w = state.ekf.turn_rate();
      state.ctrv_omega = w;
      if (std::abs(w) > training::g_tune.ctrv_enter_omega)
      {
        if (state.ctrv_votes < training::g_tune.ctrv_confirm_frames)
          ++state.ctrv_votes;
      }
      else if (std::abs(w) < training::g_tune.ctrv_exit_omega)
      {
        if (state.ctrv_votes > -training::g_tune.ctrv_confirm_frames)
          --state.ctrv_votes;
      }
      if (state.ctrv_votes >= training::g_tune.ctrv_confirm_frames)
        state.ctrv_active = true;
      else if (state.ctrv_votes <= -training::g_tune.ctrv_confirm_frames)
        state.ctrv_active = false;
    }

    // ================= 整车运动状态判定 =================
    //   静止：|v| < kStaticSpeed          → KalmanCV
    //   平移：其余                        → KalmanCV（匀速直线是 CV 的精确模型）
    //   自旋：|ω| > kSpinOmega（当前关闭）→ CTRV + 圆周模型
    // 用"连续 kMotionVotes 帧一致才切换"做迟滞，避免抖动。
    {
      const double speed = state.velocity.norm();
      // 改动 J2：速度先做一阶平滑。CV 的速度噪声 ±0.3 m/s，
      // 直接在阈值上比大小会让状态帧帧翻转（实测 HUD 的 mot 一直在 S/M 之间跳）。
      // 改动 M2：原实现用 `motion_t == 0` 判断"首次"，而 motion_t 只在
      // **第一次切换状态**时才被赋值 ⇒ 只要一直没切过，这里每帧都把
      // speed_ema 重置成原始 speed，平滑完全没生效。
      if (!state.speed_init)
      {
        state.speed_ema = speed;
        state.speed_init = true;
      }
      else
      {
        state.speed_ema = 0.85 * state.speed_ema + 0.15 * speed;
      }
      const double s = state.speed_ema;

      // 改动 J2：**真正的迟滞**。
      // 原实现只有一个阈值 kStaticSpeed=0.40，speed 在它附近抖就来回切；
      // 而 g_motion 直接决定 lesson05 的限速档（0.30 vs 1.00 rad/s）与俯仰冻结，
      // 所以每次切换都会让云台行为突变 —— 表现为"mot 不断切换 + 抖动"。
      TrackingState::Motion want = state.motion;
      if (state.motion == TrackingState::Motion::kStatic)
      {
        if (s > kStaticEnter)
          want = TrackingState::Motion::kMoving;
      }
      else
      {
        if (s < kStaticExit)
          want = TrackingState::Motion::kStatic;
      }

      // 最小驻留：两次切换至少间隔 kMotionDwellS，避免边缘处高频翻转
      const auto now_tp = std::chrono::steady_clock::now();
      const bool dwell_ok =
          state.motion_t.time_since_epoch().count() == 0 ||
          std::chrono::duration<double>(now_tp - state.motion_t).count() >= kMotionDwellS;

      if (want == state.motion)
      {
        state.motion_votes = 0;
      }
      else if (++state.motion_votes >= kMotionVotes && dwell_ok)
      {
        state.motion_t = now_tp;
        state.motion = want;
        state.motion_votes = 0;
        if (state.motion_t.time_since_epoch().count() == 0)
          state.motion_t = std::chrono::steady_clock::now();
        // 静止靶用 CV 滤波器的输出；其余用 CTRV
        if (want == TrackingState::Motion::kStatic)
        {
          if (!state.kf.initialized())
          {
            state.kf.configure(kQAccel, kRPosInit);
            state.kf.init(state.position);
          }
          else
          {
            state.kf.init(state.position); // 以 CTRV 的结果为起点，避免跳变
          }
        }
      }
    }

    // 静止 / 平移：都用匀速卡尔曼（CV）。
    // 理由：平移是匀速直线运动的**精确**模型；CTRV 多出的 ω 在"只测位置"下
    // 几乎不可观测，目标一平移就被噪声推到 kMaxOmega(±12)，250 ms 外推把速度方向
    // 转 3 rad，预测直接飞几米（见 172001 那轮：spin ±12、pz 偏到 −13 m）。
    // 只有"自旋"才需要 ω，那时改用 CTRV。
    const bool use_cv{state.motion != TrackingState::Motion::kSpinning};
    if (use_cv)
    {
      if (!state.kf.initialized())
      {
        state.kf.configure(kQAccel, kRPosInit);
        state.kf.init(state.position); // 以 CTRV 当前估计为起点，避免跳变
      }
      state.kf.predict(dt);
      state.kf.update(p_world);
      state.cv_position = state.kf.position();
      state.cv_velocity = state.kf.velocity();
      state.cv_valid = true;
      state.position = state.kf.position();
      // 改动 E3（对齐讲义 E 组）：位置 KF 的速度噪声经 250 ms 外推被放大 4 倍
      // （实测预测框二阶差分 p95≈400 mm，pred 误差 158→300 mm）。
      // 做 EMA（α=0.25）+ 幅值钳位（平移靶峰值 0.785 m/s，钳 1.2 m/s 足够）
      // 供绘制/固定点使用；伺服参考走角度 KF，不受影响。
      {
        Eigen::Vector3d v_kf{state.kf.velocity()};
        const double sp{v_kf.norm()};
        if (sp > 1.2 && sp > 1e-9)
          v_kf *= 1.2 / sp;
        if (!state.vel_ema_init)
        {
          state.vel_ema = v_kf;
          state.vel_ema_init = true;
        }
        else
          state.vel_ema = 0.75 * state.vel_ema + 0.25 * v_kf;
        state.velocity = state.vel_ema;
      }
    }

    // P1：整车 9 状态跟踪器（单板 freeze；feature flag）
    // P1.1：update/健康检查失败时不覆盖 CV，避免速度尖峰进准星。
    bool p1_applied = false;
    if (training::g_tune.use_vehicle_tracker && armor_yaw_valid)
    {
      bool p1_ok = false;
      if (!state.vehicle.initialized())
      {
        p1_ok = state.vehicle.init(p_world, armor_yaw_hint,
                                   training::g_tune.vehicle_radius, R_meas);
      }
      else
      {
        state.vehicle.predict(dt);
        p1_ok = state.vehicle.update(p_world, R_meas);
      }
      if (p1_ok && state.vehicle.healthy())
      {
        p1_applied = true;
        state.position = state.vehicle.best_armor_position();
        state.velocity = state.vehicle.best_armor_velocity();
        static int p1_log_n = 0;
        if (++p1_log_n % 15 == 0)
        {
          const Eigen::Vector3d c = state.vehicle.center();
          const Eigen::Vector3d v = state.vehicle.velocity();
          std::printf("[p1] c=(%+.2f,%+.2f,%+.2f) v=(%+.2f,%+.2f,%+.2f) yaw=%+.1f w=%+.2f r=%.2f idx=%d\n",
                      c.x(), c.y(), c.z(), v.x(), v.y(), v.z(),
                      state.vehicle.yaw() * 180.0 / M_PI,
                      state.vehicle.omega(), state.vehicle.radius(),
                      state.vehicle.last_index());
          std::fflush(stdout);
        }
      }
    }

    // XM2.7：CTRV active 时接管输出；P1 仍更新但不再覆盖位置/速度
    if (state.ctrv_active)
    {
      state.position = state.ekf.position();
      state.velocity = state.ekf.velocity();
      state.spin_rate = state.ekf.turn_rate();
    }

    // XM2.4：PnP 双解/P1 center 量化（只记录，不改变选择）
    {
      state.pnp_solutions = static_cast<int>(pnp_dbg.sols.size());
      state.pnp_chosen = pnp_dbg.chosen;
      state.pnp_alt_flip = state.pnp_prev_chosen >= 0 &&
                           state.pnp_chosen >= 0 &&
                           state.pnp_chosen != state.pnp_prev_chosen;
      state.pnp_prev_chosen = state.pnp_chosen;
      if (pnp_dbg.sols.size() > 0)
      {
        state.pnp_err0 = pnp_dbg.sols[0].err_px;
        state.pnp_dist0 = pnp_dbg.sols[0].tvec[2];
      }
      if (pnp_dbg.sols.size() > 1)
      {
        state.pnp_err1 = pnp_dbg.sols[1].err_px;
        state.pnp_dist1 = pnp_dbg.sols[1].tvec[2];
      }
      if (p1_applied)
      {
        const Eigen::Vector3d c = state.vehicle.center();
        if (state.p1_prev_center_valid)
          state.p1_center_delta = (c - state.p1_prev_center).norm();
        state.p1_prev_center = c;
        state.p1_prev_center_valid = true;
      }
    }

    // M2：世界系 CA 用 P1 车心（不是单板 p_world，避免换板跳变）
    state.ca_valid = false;
    if (dt > 1e-5 && !state.ctrv_active &&
        state.motion == TrackingState::Motion::kMoving && p1_applied)
    {
      const Eigen::Vector3d ca_meas = state.vehicle.center();
      const double ca_innov = state.ca.initialized()
                                  ? (ca_meas - state.ca.position()).norm()
                                  : 1e9;
      if (!state.ca.initialized() || ca_innov > 0.10)
      {
        // P1 车心跳变（换板/freeze/切换目标）时直接重置，避免加速度被拉飞。
        state.ca.configure(0.5, 0.01);
        state.ca.init(ca_meas);
        state.ca_updates = 0;
        state.ca_rnorm = 0.0;
        state.ca_prev_pred_valid = false;
        state.ca_pred_residual_ema = 0.0;
        state.ca_vel_scale_used = training::g_tune.ca_vel_scale;
      }
      else
      {
        state.ca.predict(dt);
        Eigen::Matrix3d R_ca = Eigen::Matrix3d::Identity() * 0.01;
        if (training::g_runtime.ca_adaptive_r)
        {
          // 几何 R + P1 车心不确定度；再按重投影/innovation 放大。
          const double reproj = std::clamp(state.reproj_err_px / 1.5, 0.0, 3.0);
          const double r_inflate = 1.0 + reproj * reproj;
          const double i_inflate = 1.0 + std::pow(std::clamp(ca_innov / 0.05, 0.0, 3.0), 2);
          R_ca = R_meas * (2.0 * r_inflate * i_inflate) +
                 Eigen::Matrix3d::Identity() * (0.03 * 0.03) * i_inflate;
        }
        state.ca.update(ca_meas, R_ca);
        state.ca_rnorm = R_ca.norm();
        ++state.ca_updates;
      }
      // 刚 reset 的几帧不可信，不发布给 M3。
      state.ca_valid = state.ca_updates >= 5;
      state.ca_innovation = ca_innov;
      state.ca_position = state.ca.position();
      state.ca_velocity = state.ca.velocity();
      state.ca_acceleration = state.ca.acceleration();

      const double now_s =
          std::chrono::duration<double>(timestamp.time_since_epoch()).count();
      state.ca_pred_residual = 0.0;

      // 先处理已经到达目标时刻的 pending 预测；不要每帧覆盖它。
      if (state.ca_prev_pred_valid)
      {
        const double age = now_s - state.ca_prev_pred_target_s;
        if (age >= 0.0 && age < 0.10)
        {
          state.ca_pred_residual = (state.ca_prev_pred - ca_meas).norm();
          state.ca_pred_residual_ema =
              state.ca_pred_residual_ema > 0.0
                  ? 0.9 * state.ca_pred_residual_ema + 0.1 * state.ca_pred_residual
                  : state.ca_pred_residual;
          state.ca_prev_pred_valid = false;
          if (training::g_runtime.ca_adaptive_vel_scale &&
              state.ca_pred_residual_ema > 0.0)
          {
            const double ref = std::max(training::g_tune.ca_residual_ref, 1e-3);
            const double target = std::clamp(
                0.75 - 0.6 * (state.ca_pred_residual_ema - ref), 0.45, 0.85);
            state.ca_vel_scale_used =
                0.9 * state.ca_vel_scale_used + 0.1 * target;
          }
        }
        else if (age >= 0.10)
        {
          state.ca_prev_pred_valid = false; // 错过比较窗口，丢弃
        }
      }
      if (!training::g_runtime.ca_adaptive_vel_scale)
        state.ca_vel_scale_used = training::g_tune.ca_vel_scale;

      state.ca_pred = state.ca.predict_future(
          0.25, state.ca_vel_scale_used, training::g_tune.ca_acc_scale);
      if (state.ca_valid && !state.ca_prev_pred_valid)
      {
        // 只在没有 pending 时采样，保证每 250ms 才有一个可比较样本。
        state.ca_prev_pred = state.ca_pred;
        state.ca_prev_pred_target_s = now_s + 0.25;
        state.ca_prev_pred_valid = true;
      }
    }

    // XM3.2：Singer 与 CA 并列，使用相同 P1 车心/门控/自适应 R
    state.singer_valid = false;
    if (dt > 1e-5 && !state.ctrv_active &&
        state.motion == TrackingState::Motion::kMoving && p1_applied)
    {
      const Eigen::Vector3d m = state.vehicle.center();
      const double innov = state.singer.initialized()
                               ? (m - state.singer.position()).norm()
                               : 1e9;
      if (!state.singer.initialized() || innov > 0.10)
      {
        state.singer.configure(training::g_tune.singer_tau,
                               training::g_tune.singer_sigma_a, 0.01);
        state.singer.init(m);
        state.singer_updates = 0;
        state.singer_rnorm = 0.0;
      }
      else
      {
        state.singer.predict(dt);
        Eigen::Matrix3d R_s = Eigen::Matrix3d::Identity() * 0.01;
        if (training::g_runtime.ca_adaptive_r)
        {
          const double reproj = std::clamp(state.reproj_err_px / 1.5, 0.0, 3.0);
          const double r_inflate = 1.0 + reproj * reproj;
          const double i_inflate = 1.0 + std::pow(std::clamp(innov / 0.05, 0.0, 3.0), 2);
          R_s = R_meas * (2.0 * r_inflate * i_inflate) +
                Eigen::Matrix3d::Identity() * (0.03 * 0.03) * i_inflate;
        }
        state.singer.update(m, R_s);
        state.singer_rnorm = R_s.norm();
        ++state.singer_updates;
      }
      state.singer_valid = state.singer_updates >= 5;
      state.singer_innovation = innov;
      state.singer_position = state.singer.position();
      state.singer_velocity = state.singer.velocity();
      state.singer_acceleration = state.singer.acceleration();
      state.singer_pred = state.singer.predict_future(
          0.25, training::g_tune.singer_vel_scale,
          training::g_tune.singer_acc_scale);
    }

    if (training::g_pipeline_trace.enabled())
    {
      std::ostringstream f;
      f << "\"phase\":" << static_cast<int>(state.phase)
        << ",\"selected_idx\":" << state.selected_idx
        << ",\"motion\":" << static_cast<int>(state.motion)
        << ",\"position\":" << training::PipelineTrace::v3(state.position)
        << ",\"velocity\":" << training::PipelineTrace::v3(state.velocity)
        << ",\"vehicle_valid\":" << (state.vehicle.initialized() ? 1 : 0)
        << ",\"vehicle_healthy\":" << (state.vehicle.healthy() ? 1 : 0)
        << ",\"p1_last_update_ok\":" << (state.vehicle.last_update_ok() ? 1 : 0)
        << ",\"p1_reject_count\":" << state.vehicle.reject_count()
        << ",\"p1_reject_reason\":\"" << state.vehicle.last_reject_reason_name() << "\""
        << ",\"p1_reject_value\":" << state.vehicle.last_reject_value()
        << ",\"p1_applied\":" << (p1_applied ? 1 : 0)
        << ",\"vehicle_id_raw\":" << state.vehicle_id_raw
        << ",\"vehicle_id_confirmed\":" << state.vehicle_id_confirmed
        << ",\"vehicle_id_conf\":" << state.vehicle_id_conf
        << ",\"vehicle_id_ms\":" << state.vehicle_id_ms
        << ",\"vehicle_id_confirmed_valid\":" << (state.vehicle_id_confirmed_valid ? 1 : 0)
        << ",\"vehicle_id_unknown\":" << (state.vehicle_id_unknown ? 1 : 0)
        << ",\"ca_valid\":" << (state.ca_valid ? 1 : 0)
        << ",\"ca_position\":" << training::PipelineTrace::v3(state.ca_position)
        << ",\"ca_velocity\":" << training::PipelineTrace::v3(state.ca_velocity)
        << ",\"ca_acceleration\":" << training::PipelineTrace::v3(state.ca_acceleration)
        << ",\"ca_pred_world\":" << training::PipelineTrace::v3(state.ca_pred)
        << ",\"ca_innovation\":" << state.ca_innovation
        << ",\"ca_updates\":" << state.ca_updates
        << ",\"ca_rnorm\":" << state.ca_rnorm
        << ",\"ca_vel_scale\":" << state.ca_vel_scale_used
        << ",\"ca_pred_residual\":" << state.ca_pred_residual
        << ",\"ca_pred_residual_ema\":" << state.ca_pred_residual_ema
        << ",\"ca_acc_scale\":" << training::g_tune.ca_acc_scale
        << ",\"pnp_solutions\":" << state.pnp_solutions
        << ",\"pnp_chosen\":" << state.pnp_chosen
        << ",\"pnp_alt_flip\":" << (state.pnp_alt_flip ? 1 : 0)
        << ",\"pnp_err0\":" << state.pnp_err0
        << ",\"pnp_err1\":" << state.pnp_err1
        << ",\"pnp_dist0\":" << state.pnp_dist0
        << ",\"pnp_dist1\":" << state.pnp_dist1
        << ",\"p1_center_delta\":" << state.p1_center_delta
        << ",\"ctrv_active\":" << (state.ctrv_active ? 1 : 0)
        << ",\"ctrv_omega\":" << state.ctrv_omega
        << ",\"ctrv_votes\":" << state.ctrv_votes
        << ",\"singer_valid\":" << (state.singer_valid ? 1 : 0)
        << ",\"singer_position\":" << training::PipelineTrace::v3(state.singer_position)
        << ",\"singer_velocity\":" << training::PipelineTrace::v3(state.singer_velocity)
        << ",\"singer_acceleration\":" << training::PipelineTrace::v3(state.singer_acceleration)
        << ",\"singer_pred_world\":" << training::PipelineTrace::v3(state.singer_pred)
        << ",\"singer_innovation\":" << state.singer_innovation
        << ",\"singer_updates\":" << state.singer_updates
        << ",\"cv_valid\":" << (state.cv_valid ? 1 : 0)
        << ",\"cv_position\":" << training::PipelineTrace::v3(state.cv_position)
        << ",\"cv_velocity\":" << training::PipelineTrace::v3(state.cv_velocity)
        << ",\"ekf_init\":" << (state.ekf.initialized() ? 1 : 0)
        << ",\"ekf_position\":" << training::PipelineTrace::v3(state.ekf.position());
      if (state.vehicle.initialized())
        f << ",\"vehicle_center\":" << training::PipelineTrace::v3(state.vehicle.center())
          << ",\"vehicle_yaw_deg\":" << (state.vehicle.yaw() * 180.0 / M_PI)
          << ",\"vehicle_radius\":" << state.vehicle.radius();
      training::g_pipeline_trace.write("track", timestamp, f.str());
    }

    // 把判定结果广播给 lesson05（选限速档位/冻结策略）
    training::g_motion = state.ctrv_active ? 2 : static_cast<int>(state.motion);

    // ---- 对比开关：同时跑匀速卡尔曼，供离线对比（不影响主链路）----
    // use_cv 为 true 时 CV 已经跑过，再跑一次会让它一帧预测两次。
    if (training::dbg::cv_filter && !use_cv)
    {
      if (!state.kf.initialized())
      {
        state.kf.configure(kQAccel, kRPosInit);
        state.kf.init(p_world);
      }
      else
      {
        state.kf.predict(dt);
        state.kf.update(p_world);
      }
      state.cv_position = state.kf.position();
      state.cv_velocity = state.kf.velocity();
      state.cv_valid = true;
    }

    // 非 tracking 模式下不发送目标数据
    if (state.phase != TrackingState::Phase::kTracking)
    {
      state.has_pred = false;
      return std::nullopt;
    }

    // 6. 返回预测框 & 250ms历史数据
    // 旋转模型**默认关闭**。实测（outputs/history）旋转段位移 90 分位：
    //   仅 CTRV        ：87~177 mm   ← 最好
    //   + 旋转 EKF     ：672~845 mm  ← 更差
    // 所以统一用 CTRV 出预测；旋转 EKF 代码保留，改开关即可对比。
    // 改动 G1：ekf_spin 已关闭并从主链路移除（见 docs/改动G-清理-说明.md）
    state.spin_active = false;
    state.spin_rate = 0.0;

    // 改动 H3：显示用预测改用**角度 KF**（与伺服同一信号源），
    // 不再用位置 KF 的速度外推（位置速度噪声/EMA 滞后会让框拖后或乱跳）。
    //   az_f = az_kf + d·T + ½·scale·c·T²（世界方位，CA）
    //   el_f = el_now + bel_kf.d·T          （世界仰角；俯仰相对角速度来自仰角 KF）
    // 距离用当前位置的模长（慢深度）。
    Eigen::Vector3d p_pred;
    {
      // ★ 20261130_220302 的教训：kf_yaw.a 是"云台 yaw 约定"下的世界方位
      // （gy 以 −90° 为基准），而 p_world 来自 IMU 世界系，两者相差一个固定旋转；
      // 直接把 az_kf 当 atan2(p_world) 的方位去重构，预测框会被转到天上。
      // 正确做法：只用**角度增量**（与坐标系无关）绕 z 轴旋转当前位置。
      const double T = training::g_pred_lead_s;
      double daz = 0.0, del = 0.0;
      if (training::g_aim.kf_yaw.init)
        daz = training::g_tune.lead_yaw_rate_scale * training::g_aim.kf_yaw.d * T +
              0.5 * training::g_tune.lead_acc_scale * training::g_aim.kf_yaw.c * T * T;
      if (training::g_aim.kf_pitch.init)
        del = training::g_tune.lead_pitch_rate_scale * training::g_aim.kf_pitch.d * T +
              0.5 * training::g_tune.lead_pitch_acc_scale * training::g_aim.kf_pitch.c * T * T;
      const double h = std::hypot(p_world.x(), p_world.y());
      const double r = p_world.norm();
      const double el_now = std::atan2(p_world.z(), h);
      const double el_f = el_now + del;
      const double ca = std::cos(daz), sa = std::sin(daz);
      const double ux = (h > 1e-6) ? (p_world.x() * ca - p_world.y() * sa) / h : 1.0;
      const double uy = (h > 1e-6) ? (p_world.x() * sa + p_world.y() * ca) / h : 0.0;
      const double rh = r * std::cos(el_f);
      p_pred = Eigen::Vector3d{rh * ux, rh * uy, r * std::sin(el_f)};
    }
    {
      // 速度估计不准时，250 ms 外推会把位置放大成米级跳变；限幅后最坏只是"提前量不足"
      // 旋转模型走的是圆周，位移本来就可能接近直径，不做限幅
      // ⚠ 限幅的**基准**必须与产生 p_pred 的模型一致。
      // 旧代码一律用 state.ekf.position()，而 use_cv 时 p_pred 来自 state.kf：
      // 后台那个 CTRV 一旦发散（ω 被噪声带到 ±12），它的 position 可以跑到几十米，
      // 于是限幅把 p_pred 硬拽到那个错误位置 —— 实测出现 |p_pred| = 59 m 的尖峰。
      const Eigen::Vector3d base_pos{use_cv ? state.kf.position() : state.ekf.position()};
      const Eigen::Vector3d shift{p_pred - base_pos};
      const double n{shift.norm()};
      if (n > kPredMaxShift)
        p_pred = base_pos + shift * (kPredMaxShift / n);
    }
    if (training::g_pipeline_trace.enabled())
    {
      std::ostringstream f;
      f << "\"p_pred_world\":" << training::PipelineTrace::v3(p_pred)
        << ",\"p_world\":" << training::PipelineTrace::v3(p_world)
        << ",\"T\":" << training::g_pred_lead_s
        << ",\"kf_yaw_d\":" << training::g_aim.kf_yaw.d
        << ",\"kf_yaw_c\":" << training::g_aim.kf_yaw.c
        << ",\"kf_pitch_d\":" << training::g_aim.kf_pitch.d
        << ",\"kf_pitch_c\":" << training::g_aim.kf_pitch.c
        << ",\"has_pred\":1";
      training::g_pipeline_trace.write("predict", timestamp, f.str());
    }
    const Eigen::Vector3d p_pred_cam{l4_frames::to_camera(p_pred, calibration, imu_q)};
    // 此处沿用当前姿态绘制预测框
    const auto obj{l4_observe::object_points(d.large_armor)};
    std::vector<cv::Point3f> obj_pred;
    for (const auto &o : obj)
    {
      obj_pred.emplace_back(o.x + static_cast<float>(p_pred_cam.x()),
                            o.y + static_cast<float>(p_pred_cam.y()),
                            o.z + static_cast<float>(p_pred_cam.z()));
    }
    std::vector<cv::Point2f> proj;
    cv::projectPoints(obj_pred, cv::Vec3d(0, 0, 0),
                      cv::Vec3d(p_pred_cam.x(), p_pred_cam.y(), p_pred_cam.z()),
                      calibration.matrix, calibration.distortion, proj);

    if (proj.size() == 4)
    {
      for (int i{0}; i < 4; ++i)
      {
        state.pred_corners[i] = proj[static_cast<size_t>(i)];
      }
      state.has_pred = true;
    }

    // ---- 对比开关：CV 的预测框（品红）----
    if (training::dbg::cv_filter && state.cv_valid)
    {
      const Eigen::Vector3d p_cv = state.kf.predict_future(training::g_pred_lead_s);
      const Eigen::Vector3d p_cv_cam = l4_frames::to_camera(p_cv, calibration, imu_q);
      std::vector<cv::Point3f> obj_cv;
      for (const auto &o : obj)
        obj_cv.emplace_back(o.x + static_cast<float>(p_cv_cam.x()),
                            o.y + static_cast<float>(p_cv_cam.y()),
                            o.z + static_cast<float>(p_cv_cam.z()));
      std::vector<cv::Point2f> proj_cv;
      cv::projectPoints(obj_cv, cv::Vec3d(0, 0, 0),
                        cv::Vec3d(p_cv_cam.x(), p_cv_cam.y(), p_cv_cam.z()),
                        calibration.matrix, calibration.distortion, proj_cv);
      if (proj_cv.size() == 4)
      {
        for (int i{0}; i < 4; ++i)
          state.cv_pred_corners[i] = proj_cv[static_cast<size_t>(i)];
        state.cv_has_pred = true;
      }
    }
    else
    {
      state.cv_has_pred = false;
    }

    // 把目标在云台系下的位置/速度暴露给 lesson05（与坐标系约定无关）
    {
      const Eigen::Matrix3d R_c2g_e =
          (calibration.camera_to_gimbal.rows() == 3 &&
           calibration.camera_to_gimbal.cols() == 3)
              ? calibration.camera_to_gimbal
              : Eigen::Matrix3d::Identity();
      training::g_target_cam = p_cam;
      training::g_target_cam_valid = true;

      const Eigen::Matrix3d R_g2w = l4_frames::r_gimbal_to_world(imu_q);

      // ---- 改动 A：瞄准位置用「原始 PnP」还是「滤波器输出」 ----
      //   raw  = R_c2g·p_cam + t                （旧行为，含单目深度噪声）
      //   filt = R_gimbal2world^T · state.position （CV/CTRV 输出，平滑）
      // 两种都算出来打点，实际用哪个由 training::g_aim_use_filtered 决定。
      const Eigen::Vector3d p_raw =
          R_c2g_e * p_cam + calibration.camera_to_gimbal_translation;
      const Eigen::Vector3d p_filt = R_g2w.transpose() * state.position;
      training::g_aim_pos_raw = p_raw;
      training::g_aim_pos_filt = p_filt;

      const bool filt_ok = p_filt.allFinite() && p_filt.norm() > 0.3 &&
                           p_filt.norm() < 12.0;
      const bool use_filt = training::g_aim_use_filtered && filt_ok;
      training::g_target_gimbal = use_filt ? p_filt : p_raw;
      training::g_aim_pos_used = training::g_target_gimbal;

      const Eigen::Vector3d v_world = state.velocity;
      training::g_target_gimbal_vel = R_g2w.transpose() * v_world;
      training::g_target_gimbal_valid = state.phase == TrackingState::Phase::kTracking;

      // ==================== 改动 U1/U2：角度优先 ====================
      // bearing 只由四角中心与内参决定，PnP 的深度噪声进不来；
      // 深度单独慢 EMA（α=0.05 ≈ 0.6 s），只用于 drop / 飞行时间。
      {
        const double fx = calibration.matrix.at<double>(0, 0);
        const double fy = calibration.matrix.at<double>(1, 1);
        const double cx = calibration.matrix.at<double>(0, 2);
        const double cy = calibration.matrix.at<double>(1, 2);
        const cv::Point2f c = center_of(d.corners.data());
        training::g_bearing_az = -std::atan2(c.x - cx, fx);
        training::g_bearing_el = -std::atan2(c.y - cy, fy);
        training::g_bearing_valid = true;

        const double d_now = p_cam.norm();
        if (!state.depth_slow_init)
        {
          state.depth_slow = d_now;
          state.depth_slow_init = true;
        }
        else
        {
          state.depth_slow += 0.05 * (d_now - state.depth_slow);
        }
        training::g_depth_slow = state.depth_slow;
        training::g_depth_valid = state.depth_slow > 0.1;

        // 用 bearing + 慢深度重建相机系点（z=1 的单位方向 × 距离），再转云台系
        const double az = training::g_bearing_az;
        const double el = training::g_bearing_el;
        Eigen::Vector3d n(-std::tan(az), -std::tan(el), 1.0);
        n.normalize();
        const Eigen::Vector3d p_cam_clean = state.depth_slow * n;
        training::g_target_clean_gimbal =
            R_c2g_e * p_cam_clean + calibration.camera_to_gimbal_translation;
        training::g_target_clean_valid =
            training::g_target_clean_gimbal.allFinite() &&
            training::g_target_clean_gimbal.norm() > 0.3 &&
            training::g_target_clean_gimbal.norm() < 12.0;
      }
    }

    // XM3：CA 预测装甲点，仅暴露给独立控制链；不覆盖原 l5 的全局量。
    training::g_ca_control_valid = false;
    {
      const bool use_singer =
          training::g_runtime.ca_use_singer && state.singer_valid;
      const bool source_valid = use_singer ? state.singer_valid : state.ca_valid;
      if (source_valid)
      {
        const Eigen::Vector3d pred = use_singer ? state.singer_pred : state.ca_pred;
        const Eigen::Vector3d cur = use_singer ? state.singer_position : state.ca_position;
        const Eigen::Vector3d vel = use_singer ? state.singer_velocity : state.ca_velocity;
        const Eigen::Vector3d delta_w = pred - cur;
        const Eigen::Vector3d delta_g =
            l4_frames::r_gimbal_to_world(imu_q).transpose() * delta_w;
        const Eigen::Vector3d base_g = training::g_target_clean_valid
                                           ? training::g_target_clean_gimbal
                                           : training::g_target_gimbal;
        Eigen::Vector3d p_ca_g = base_g;
        p_ca_g += delta_g;

        const Eigen::Matrix3d R_c2g =
            calibration.camera_to_gimbal.rows() == 3 &&
                    calibration.camera_to_gimbal.cols() == 3
                ? calibration.camera_to_gimbal
                : Eigen::Matrix3d::Identity();
        const Eigen::Vector3d p_ca_cam =
            R_c2g.transpose() * (p_ca_g - calibration.camera_to_gimbal_translation);
        if (p_ca_cam.z() > 0.1 && p_ca_g.allFinite())
        {
          training::g_ca_armor_current_gimbal = base_g;
          training::g_ca_armor_pred_gimbal = p_ca_g;
          training::g_ca_armor_pred_cam = p_ca_cam;
          training::g_ca_armor_vel_gimbal =
              l4_frames::r_gimbal_to_world(imu_q).transpose() * vel;
          training::g_ca_control_delta = delta_g;
          training::g_ca_control_valid = true;
        }
      }
    }

    // ---- 弹道解算（北工大《弹道解算及云台角度求解算法》）----
    // 目标世界状态转到云台系 → Newton 解 (yaw, pitch, τ) → 输出击打点
    {
      ProjectileParams pp;
      pp.v0 = 25.0; // 先用仿真默认弹速
      pp.rho = 1.225;
      pp.drag = g_ballistics_drag;           // 空气阻力开关
      pp.latency = state.pipeline_latency_s; // 处理+开火延迟
      // 用 PnP 直接得到的云台系位置，避免世界系换算误差污染瞄准
      const Eigen::Matrix3d R_c2g_b =
          (calibration.camera_to_gimbal.rows() == 3 &&
           calibration.camera_to_gimbal.cols() == 3)
              ? calibration.camera_to_gimbal
              : Eigen::Matrix3d::Identity();
      const Eigen::Vector3d p_g =
          R_c2g_b * p_cam + calibration.camera_to_gimbal_translation;
      // 准星速度：以**位置速度**为主（20261130_230410 实测：换成 ω×r 后
      // 准星误差 3.64°→6.32°，四个象限都朝运动方向偏 5~7.5° = 系统性超前）。
      // 位置速度有 EMA 滞后但误差小；角度速率只做小幅修正（0=纯位置速度）。
      Eigen::Vector3d v_g = l4_frames::r_gimbal_to_world(imu_q).transpose() * state.velocity;
      const double aim_angle_blend = 0.0; // 0..1，可调；准星仅为显示
      if (aim_angle_blend > 1e-3 && training::g_aim.kf_yaw.init)
      {
        const double daz = training::g_aim.kf_yaw.d;
        Eigen::Vector3d v_ang(-daz * p_g.y(), daz * p_g.x(), 0.0);
        if (training::g_aim.kf_pitch.init)
          v_ang.z() = training::g_aim.kf_pitch.d * p_g.norm();
        v_g = (1.0 - aim_angle_blend) * v_g + aim_angle_blend * v_ang;
      }

      const AimSolution aim = solve_aim(p_g, v_g, pp);
      state.aim_valid = aim.ok;
      if (aim.ok)
      {
        state.aim_yaw = aim.yaw;
        state.aim_pitch = aim.pitch;
        state.aim_tau = aim.tau;
        state.aim_point = l4_frames::r_gimbal_to_world(imu_q) * aim.hit; // 击打点转回世界系
      }
    }

    state.pred_hist.push_back({timestamp, p_pred,
                               d.class_id, static_cast<float>(d.confidence), d.box.width,
                               static_cast<float>(state.distance_m),
                               static_cast<float>(err_px),
                               state.phase,
                               state.same_target_frames,
                               state.lost_frames,
                               static_cast<float>(state.spin_rate),
                               static_cast<float>(state.velocity.z()),
                               0.0F, // spin_r（ekf_spin 已移除）
                               state.spin_active ? 1 : 0,
                               static_cast<float>(state.pipeline_latency_s * 1000.0),
                               static_cast<float>(state.aim_point.x()),
                               static_cast<float>(state.aim_point.y()),
                               static_cast<float>(state.aim_point.z()),
                               static_cast<float>(state.aim_tau)});
    while (state.pred_hist.size() > 64)
    {
      state.pred_hist.pop_front();
    }
    Target t;
    t.position = state.position;
    t.velocity = state.velocity;
    return t;

    // ===== 实现区 END =====
  }

  // 由 lesson3 的观测更新跨帧状态
  // main 不直接写入 TrackingState 字段
  RoiPlan lesson04_roi_plan(const TrackingState &state,
                            const CameraCalibration &calibration,
                            int img_width, int img_height,
                            float target_width_m)
  {
    RoiPlan plan;
    if (img_width <= 0 || img_height <= 0)
      return plan;

    // XM2.9：丢失/切换/刚重捕获时回全图；稳定 tracking 才用 ROI。
    if (state.phase != TrackingState::Phase::kTracking ||
        state.lost_frames >= training::g_tune.roi_lost_frames ||
        state.same_target_frames < training::g_tune.roi_reacquire_frames)
      return plan;

    const int short_side = std::min(img_width, img_height);
    // 1. 预期像素尺寸：优先用 PnP 距离，退化为上一帧框宽
    float pred_px{0.0F};
    if (state.distance_m > 0.1 && target_width_m > 1e-4F && calibration.valid())
    {
      const double fx = calibration.matrix.at<double>(0, 0);
      pred_px = static_cast<float>(fx * target_width_m / state.distance_m);
    }
    else if (state.target_box_px > 4.0F)
    {
      pred_px = state.target_box_px;
    }
    else
    {
      return plan; // 没有先验时，不作ROI
    }

    // 2. 预测本帧的目标位置：ROI 在检测之前算，只能用上一帧状态外推
    //    延迟 = 一帧间隔（约 28 ms）+ 传输/推理，取 40 ms
    const cv::Point2f pred_c{state.target_px.x + state.px_velocity.x * kLatencyS,
                             state.target_px.y + state.px_velocity.y * kLatencyS};
    const float drift = cv::norm(state.px_velocity) * kLatencyS;

    // 3. 目标太大（太近）/目标太快不裁
    const bool ctrv = state.ctrv_active;
    const float max_ratio = ctrv ? 0.85F : 0.55F;
    if (pred_px > max_ratio * static_cast<float>(short_side) || drift > 0.5F * pred_px)
      return plan;

    // 4. 裁剪边长：
    //   normal: 3.0×（旧2.5稍大）
    //   CTRV  : 4.5×，且至少覆盖旋转环直径的1.5倍
    float side = (ctrv ? training::g_tune.roi_ctrv_factor
                       : training::g_tune.roi_normal_factor) *
                     pred_px +
                 2.0F * drift;
    if (ctrv && state.vehicle.radius() > 0.05 && state.distance_m > 0.1 &&
        calibration.valid())
    {
      const double fx = calibration.matrix.at<double>(0, 0);
      const double ring_px = 2.0 * state.vehicle.radius() / state.distance_m * fx;
      side = std::max(side, static_cast<float>(
                               training::g_tune.roi_ctrv_ring_factor * ring_px +
                               2.0 * drift));
    }
    side = std::clamp(side, 128.0F, static_cast<float>(short_side));
    if (side >= (ctrv ? 0.95F : 0.85F) * static_cast<float>(short_side))
      return plan;
    // 5. 中心：优先预测中心，否则画面中心
    cv::Point2f c{pred_c};
    if (c.x < 0.0F || c.y < 0.0F)
      c = cv::Point2f(img_width * 0.5F, img_height * 0.5F);
    // 6. 裁剪框贴边时把中心拉回画面内，确保裁减完整
    const float half = side * 0.5F;
    c.x = std::clamp(c.x, half, static_cast<float>(img_width) - half);
    c.y = std::clamp(c.y, half, static_cast<float>(img_height) - half);

    plan.use = true;
    plan.center = c;
    plan.side = side;

    return plan;
  }

} // namespace training
