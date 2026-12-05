#pragma once

#include <opencv2/core.hpp>
#include <Eigen/Dense>

#include <deque>

#include "types.hpp"
#include "kalman_cv.hpp"
#include "ekf_ctrv.hpp"
#include "vehicle_tracker.hpp"
#include "kalman_ca.hpp"
#include "kalman_singer.hpp"

namespace training
{
  // 仅第四讲使用；由学员设计跨帧状态，其余讲不接收它。
  //
  // 下面几个字段是**初值**，为 lesson04_roi_plan()（决定是否进行 ROI）提供输入。
  // 实现 ROI 判断时使用 PnP 距离
  struct TrackingState
  {

    // 选板状态机
    enum class Phase
    {
      kLost,
      kDetecting,
      kTracking,
      kTempLost
    };
    // 整车运动状态：由速度大小与角速度判定，决定用哪个滤波器
    enum class Motion
    {
      kStatic,  // 静止：匀速卡尔曼（CV）最稳
      kMoving,  // 平移：CTRV 扩展卡尔曼
      kSpinning // 自旋：CTRV + 圆周模型
    };
    Motion motion = Motion::kStatic;
    int motion_votes{0};      // 状态切换的连续票数（迟滞用）
    double speed_ema{0.0};    // 改动 J2：速度估计的一阶平滑（运动判别用）
    bool   speed_init{false}; // 改动 M2：与 motion_t 解耦的初始化标志
    TimePoint motion_t{};     // 改动 J2：上次运动状态切换的时刻（最小驻留）
    int pitch_lock_frames{0}; // 静止靶俯仰锁定计数

    Phase phase = Phase::kLost;
    int same_target_frames{0}; // 同一装甲板连续命中帧数
    int lost_frames{0};        // 连续丢帧数

    // 当前目标
    int target_class_id{-1};
    int stable_class_id{-1};   // 选板类别的时序稳定值
    int stable_class_votes{0}; // 新类别连续票数
    cv::Point2f target_px{-1.0F, -1.0F}; // 上一帧图像的位置（单位：px）
    float target_box_px{0.0F};           // 最近一次目标的框宽（px）
    float locked_face{0.0F};             // 锁定装甲板的正面度 cos，用于切板死区
    int selected_idx{-1};                // 选中目标的id

    // X3.1：selected plate 的 4 类车辆编号识别
    int vehicle_id_raw{0};               // 0=unknown, 2/3/4
    int vehicle_id_confirmed{0};         // 5 帧投票确认；0=unknown
    float vehicle_id_conf{0.0F};
    float vehicle_id_ms{0.0F};
    bool vehicle_id_confirmed_valid{false};
    bool vehicle_id_unknown{true};

    // ---- 改动 D：选板锁（治 4.9~9.4 次/秒的换板）----
    // class_id 是**装甲板编号**（B1~B5/BS/BO），即"车的哪一面"，
    // 所以在单目标场景下它本身就是"这块板"的身份。
    // 之前选板只看 frontality，而 frontality 恒等于 1.0（见 lesson04 的注释），
    // 从而"选板"退化成为"取检测列表里第一个"，换板频率高达 9 次/秒。
    int lock_class_id{-1};             // 当前锁定的板编号
    int lock_miss{0};                  // 连续没找到锁定板的帧数
    int cand_class_id{-1};             // 候选新板编号（只用于打点）
    int cand_frames{0};                // 候选连续胜出的帧数（连续 3 帧才允许切换）
    cv::Point2f cand_px{-1.0F, -1.0F}; // 候选新板的像素中心（位置才是身份）

    // Kalman
    KalmanCV kf;
    VehicleTracker vehicle;   // P1: 9-state whole-vehicle tracker
    // M2：世界系 CA（目标1平移先用）
    KalmanCA ca;
    // XM3.2：Singer 中心运动模型（与 CA 并列，先 trace/AB）
    KalmanSinger singer;
    bool singer_valid{false};
    Eigen::Vector3d singer_position{Eigen::Vector3d::Zero()};
    Eigen::Vector3d singer_velocity{Eigen::Vector3d::Zero()};
    Eigen::Vector3d singer_acceleration{Eigen::Vector3d::Zero()};
    Eigen::Vector3d singer_pred{Eigen::Vector3d::Zero()};
    double singer_innovation{0.0};
    int singer_updates{0};
    double singer_rnorm{0.0};
    bool ca_valid{false};
    Eigen::Vector3d ca_position{Eigen::Vector3d::Zero()};
    Eigen::Vector3d ca_velocity{Eigen::Vector3d::Zero()};
    Eigen::Vector3d ca_acceleration{Eigen::Vector3d::Zero()};
    Eigen::Vector3d ca_pred{Eigen::Vector3d::Zero()};
    double ca_innovation{0.0};
    int ca_updates{0};
    double ca_rnorm{0.0};
    // XM2.6：预测残差自适应
    Eigen::Vector3d ca_prev_pred{Eigen::Vector3d::Zero()};
    double ca_prev_pred_target_s{0.0};
    bool ca_prev_pred_valid{false};
    double ca_pred_residual{0.0};
    double ca_pred_residual_ema{0.0};
    double ca_vel_scale_used{0.75};

    // XM2.4：PnP 双解 / P1 center 量化
    int pnp_solutions{0};
    int pnp_chosen{-1};
    int pnp_prev_chosen{-1};
    bool pnp_alt_flip{false};
    double pnp_err0{0.0}, pnp_err1{0.0};
    double pnp_dist0{0.0}, pnp_dist1{0.0};
    double p1_center_delta{0.0};
    Eigen::Vector3d p1_prev_center{Eigen::Vector3d::Zero()};
    bool p1_prev_center_valid{false};
    // 旋转目标（小陀螺/前哨站）用 CTRV-EKF：状态含角速度 ω，能描述绕车体中心的圆周运动
    EkfCtrv ekf;
    // 旋转目标模型：中心 + 半径 + 相位 + 角速度，换板不影响中心估计
    bool spin_active{false}; // 改动 G1：ekf_spin 已移除，恒为 false（字段保留供日志兼容）
    // XM2.7：CTRV 接管（不是 EKF-spin）
    bool ctrv_active{false};
    double ctrv_omega{0.0};
    int ctrv_votes{0};

    // ---- 对比用：匀速卡尔曼（CV）的结果 ----
    // 只在 dbg::cv_filter 打开时更新；关闭时这些字段保持默认值，不参与任何逻辑。
    Eigen::Vector3d cv_position{Eigen::Vector3d::Zero()};
    Eigen::Vector3d cv_velocity{Eigen::Vector3d::Zero()};
    cv::Point2f cv_pred_corners[4]{};
    bool cv_valid{false};
    bool cv_has_pred{false};
    TimePoint last_stamp{};
    // 上一帧云台姿态：用于估计云台角速度（快速转动时放大量测噪声）
    Eigen::Quaterniond prev_q{Eigen::Quaterniond::Identity()};
    bool has_prev_q{false};
    TimePoint prev_q_stamp{};
    double spin_rate{0.0}; // rad/s，目标自转角速度（EKF 的 ω 状态）
    // 图像时刻 -> 本帧决策完成的延迟（s）。lesson05 预测时应把它加到飞行时间上。
    double pipeline_latency_s{0.0};

    // 弹道解算结果（云台系角度 + 击打点世界坐标）
    bool aim_valid{false};
    double aim_yaw{0.0};                                // rad
    double aim_pitch{0.0};                              // rad
    double aim_tau{0.0};                                // s，飞行时间
    Eigen::Vector3d aim_point{Eigen::Vector3d::Zero()}; // 世界系击打点

    // 最近一次解算结果（世界系，单位：m）
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
    Eigen::Vector3d vel_ema{Eigen::Vector3d::Zero()}; // 改动 E3：速度 EMA（预测/固定点用）
    bool vel_ema_init{false};
    double distance_m{0.0}; // 最近一次解算得到的目标距离，0 表示未测得
    // 距离的滑动平均：用于"时间维度的门 2"，拒绝突然变成 5 m 的误检
    double dist_ema{0.0};
    // 改动 U2：慢 EMA 深度（α=0.05 ≈ 0.6 s），只用于 drop / 飞行时间
    double depth_slow{0.0};
    bool depth_slow_init{false};
    int dist_reject{0}; // 门 2b 连续拒绝次数（用于逃生）
    double reproj_err_px{0.0};

    // 像素速度（单位：px/s）：用于 ROI 预测，不需要 imu 和外参即可外推
    cv::Point2f px_velocity{0.0F, 0.0F};

    // 预测框及其误差
    cv::Point2f pred_corners[4]{};
    bool has_pred{false};
    double pnp_err_mm{0.0}; // 静止靶：PnP 位置与真值的误差
    bool has_pnp_err{false};
    double pred_err_mm{0.0};
    bool has_pred_err{false};

    // 预测历史
    struct PredSample
    {
      TimePoint t;       // 时刻
      Eigen::Vector3d p; // 预测坐标（世界系）

      // 探测到的目标（预测帧选中的板）
      int class_id{-1};
      float confidence{0.0F};
      float box_w{0.0F};
      float dist_m{0.0F};
      float reproj_px{0.0F};

      // 锁定状态
      Phase phase{Phase::kLost};
      int same_frames{0};
      int lost_frames{0};

      // 运动状态（诊断旋转/上下抖动用）
      float spin_rate{0.0F};  // rad/s，EKF/圆周模型的 ω
      float vz{0.0F};         // m/s，EKF 的垂直速度
      float spin_r{0.0F};     // m，圆周模型的半径估计
      int spin_on{0};         // 1 = 本帧使用圆周模型
      float latency_ms{0.0F}; // 图像时刻 -> 决策完成的延迟（ms）
      // 击打点（世界系）
      float aim_x{0.0F};
      float aim_y{0.0F};
      float aim_z{0.0F};
      float aim_tau{0.0F}; // 飞行时间 s
    };
    std::deque<PredSample> pred_hist;
  };
} // namespace training
