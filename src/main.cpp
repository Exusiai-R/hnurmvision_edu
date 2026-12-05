#include "lessons.hpp"
#include "io_context.hpp"

#include "ballistics.hpp" // g_ballistics_drag / g_gimbal_yaw
#include "debug_flags.hpp"
#include "sim_truth.hpp"
#include "vehicle_id_capture.hpp"
#include "vehicle_id_deploy.hpp"
#include "runtime_config.hpp"
#include "pipeline_trace.hpp"

#include <opencv2/calib3d.hpp> // cv::projectPoints（画蓝准星要用）
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <optional>
#include <deque>
#include <fstream>

namespace
{
  volatile std::sig_atomic_t interrupted = 0;
  void on_signal(int) { interrupted = 1; }

  // 统一画法：四边 + 编号角点 1~4 + 标签
  //   armor 点序 左上、右上、右下、左下（顺时针）
  //   rune  点序 左上、左下、右下、右上（逆时针）
  void draw_quad(cv::Mat &canvas,
                 const std::array<cv::Point2f, 4> &corners,
                 const cv::Scalar &edge, const cv::Scalar &dot,
                 const std::string &tag)
  {
    for (int i = 0; i < 4; ++i)
      cv::line(canvas, corners[i], corners[(i + 1) % 4], edge, 2, cv::LINE_AA);

    for (int i = 0; i < 4; ++i)
    {
      const cv::Point pt(cvRound(corners[i].x), cvRound(corners[i].y));
      cv::circle(canvas, pt, 3, dot, -1, cv::LINE_AA);
      cv::putText(canvas, std::to_string(i + 1), pt + cv::Point(5, -5),
                  cv::FONT_HERSHEY_SIMPLEX, 0.5, dot, 2, cv::LINE_AA);
    }

    if (!tag.empty())
      cv::putText(canvas, tag,
                  cv::Point(cvRound(corners[0].x), cvRound(corners[0].y) - 10),
                  cv::FONT_HERSHEY_SIMPLEX, 0.6, edge, 2, cv::LINE_AA);
  }

  double armor_frontality(const training::Detection &d);

  void draw_armors(cv::Mat &canvas, const std::vector<training::Detection> &dets,
                   bool show_vid)
  {
    for (const auto &d : dets)
    {
      char text[96];
      std::snprintf(text, sizeof(text), "id=%d %.2f f=%.2f",
                    d.class_id, d.confidence, armor_frontality(d));
      draw_quad(canvas, d.corners, cv::Scalar(0, 255, 0), cv::Scalar(0, 0, 255), text);
      if (show_vid)
      {
        char vtext[96];
        if (d.vehicle_id_valid)
          std::snprintf(vtext, sizeof(vtext), "vid=%d %.2f", d.vehicle_id,
                        static_cast<double>(d.vehicle_id_conf));
        else
          std::snprintf(vtext, sizeof(vtext), "vid=unk");
        cv::putText(canvas, vtext,
                    cv::Point(cvRound(d.corners[0].x), cvRound(d.corners[0].y) - 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
      }
    }
  }

  // 250 ms 后的预测框（黄色）
  void draw_prediction(cv::Mat &canvas, const training::TrackingState &st)
  {
    if (!st.has_pred)
      return;

    for (int i = 0; i < 4; ++i)
      cv::line(canvas, st.pred_corners[i], st.pred_corners[(i + 1) % 4],
               cv::Scalar(0, 255, 255), 2, cv::LINE_AA);

    cv::putText(canvas, "pred 250ms",
                cv::Point(cvRound(st.pred_corners[0].x), cvRound(st.pred_corners[0].y) - 8),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
  }

  // 对比用：匀速卡尔曼(CV)的预测框（品红）。仅 dbg::cv_filter 打开时有内容。
  void draw_cv_prediction(cv::Mat &canvas, const training::TrackingState &st)
  {
    if (!st.cv_has_pred)
      return;
    for (int i = 0; i < 4; ++i)
      cv::line(canvas, st.cv_pred_corners[i], st.cv_pred_corners[(i + 1) % 4],
               cv::Scalar(255, 0, 255), 2, cv::LINE_AA);
    cv::putText(canvas, "cv 250ms",
                cv::Point(cvRound(st.cv_pred_corners[0].x), cvRound(st.cv_pred_corners[0].y) - 24),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 0, 255), 1, cv::LINE_AA);
  }

  // 云台系 -> 世界系（模式见 training::g_g2w_mode，k 键切换）
  Eigen::Matrix3d r_gimbal_to_world(const Eigen::Quaterniond &imu_q)
  {
    const Eigen::Matrix3d R = imu_q.toRotationMatrix();
    switch (training::g_g2w_mode)
    {
    case 0:
      return R;
    case 2:
    case 3:
    {
      const double off = (training::g_g2w_mode == 2 ? 1.0 : -1.0) * M_PI / 2;
      Eigen::Matrix3d Rz = Eigen::Matrix3d::Identity();
      Rz(0, 0) = std::cos(off);
      Rz(0, 1) = -std::sin(off);
      Rz(1, 0) = std::sin(off);
      Rz(1, 1) = std::cos(off);
      return Rz * R;
    }
    case 1:
    default:
      return R.transpose();
    }
  }

  // 装甲板正面度：投影宽/高比 / 名义宽高比；越接近0越斜。
  double armor_frontality(const training::Detection &d)
  {
    const cv::Point2f *c = d.corners.data();
    const double w = 0.5 * (cv::norm(c[1] - c[0]) + cv::norm(c[2] - c[3]));
    const double h = 0.5 * (cv::norm(c[3] - c[0]) + cv::norm(c[2] - c[1]));
    if (h < 1e-6 || w < 1e-6)
      return 0.0;
    const double W = d.large_armor ? training::tune::kLargeW
                                   : training::tune::kSmallW;
    const double nominal = W / training::tune::kArmorH;
    return std::clamp((w / h) / nominal, 0.0, 1.0);
  }

  // 世界系点 -> 像素。用于把弹道解算出的击打点画到画面上。
  bool world_to_pixel(const Eigen::Vector3d &p_world,
                      const Eigen::Quaterniond &imu_q,
                      const training::CameraCalibration &cal,
                      cv::Point2f &px)
  {
    if (!cal.valid())
      return false;
    const Eigen::Matrix3d R_g2w = r_gimbal_to_world(imu_q);
    const Eigen::Vector3d p_g = R_g2w.transpose() * p_world; // -> 云台系
    const Eigen::Vector3d p_c = cal.camera_to_gimbal.transpose() *
                                (p_g - cal.camera_to_gimbal_translation); // -> 相机系
    if (p_c.z() <= 0.1)
      return false; // 在相机后方

    std::vector<cv::Point3f> obj{cv::Point3f(static_cast<float>(p_c.x()),
                                             static_cast<float>(p_c.y()),
                                             static_cast<float>(p_c.z()))};
    std::vector<cv::Point2f> img;
    cv::projectPoints(obj, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0),
                      cal.matrix, cal.distortion, img);
    if (img.empty())
      return false;
    px = img[0];
    return true;
  }

  // 击打点：蓝色准星 + yaw/pitch/τ 文字
  void draw_aim_point(cv::Mat &canvas, const training::TrackingState &st,
                      const Eigen::Quaterniond &imu_q,
                      const training::CameraCalibration &cal)
  {
    if (!st.aim_valid)
      return;

    cv::Point2f px;
    if (!world_to_pixel(st.aim_point, imu_q, cal, px))
      return;
    if (px.x < 0 || px.y < 0 || px.x >= canvas.cols || px.y >= canvas.rows)
      return;

    const cv::Scalar kBlue(255, 128, 0); // BGR
    const cv::Point c(cvRound(px.x), cvRound(px.y));
    cv::drawMarker(canvas, c, kBlue, cv::MARKER_CROSS, 26, 2, cv::LINE_AA);
    cv::circle(canvas, c, 11, kBlue, 2, cv::LINE_AA);

    char buf[96];
    std::snprintf(buf, sizeof(buf), "AIM %.2f %.2f %.0fms",
                  st.aim_yaw * 180.0 / M_PI,
                  st.aim_pitch * 180.0 / M_PI,
                  st.aim_tau * 1000.0);
    cv::putText(canvas, buf, c + cv::Point(16, -14),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, kBlue, 2, cv::LINE_AA);
  }

  // 打符：叶片四角 + 靶心 + 圆心
  void draw_runes(cv::Mat &canvas, const std::vector<training::Detection> &dets)
  {
    const cv::Scalar kLogo(255, 200, 0); // 青
    const cv::Scalar kAim(0, 0, 255);    // 红

    for (size_t i = 0; i < dets.size(); ++i)
    {
      char text[64];
      std::snprintf(text, sizeof(text), "RUNE%zu %.2f", i + 1, dets[i].confidence);
      draw_quad(canvas, dets[i].corners, cv::Scalar(0, 255, 0), cv::Scalar(0, 165, 255), text);
    }
    if (dets.empty())
      return;

    const auto &center = dets.front().center;

    // 标注圆心
    if (center)
    {
      const cv::Point c(cvRound(center->x), cvRound(center->y));
      cv::drawMarker(canvas, c, kLogo, cv::MARKER_CROSS, 18, 2, cv::LINE_AA);
      cv::circle(canvas, c, 10, kLogo, 2, cv::LINE_AA);
      cv::putText(canvas, "R", c + cv::Point(12, -12),
                  cv::FONT_HERSHEY_SIMPLEX, 0.6, kLogo, 2, cv::LINE_AA);
    }

    // 靶心（每片叶子的中心）
    for (const auto &d : dets)
    {
      const cv::Point2f t = (d.corners[0] + d.corners[1] + d.corners[2] + d.corners[3]) * 0.25F;
      const cv::Point c(cvRound(t.x), cvRound(t.y));
      cv::drawMarker(canvas, c, kAim, cv::MARKER_TILTED_CROSS, 22, 2, cv::LINE_AA);
      cv::circle(canvas, c, 12, kAim, 2, cv::LINE_AA);

      if (center)
      {
        const double r = cv::norm(t - *center);
        cv::line(canvas, c, cv::Point(cvRound(center->x), cvRound(center->y)),
                 kAim, 1, cv::LINE_AA);
        char text[64];
        std::snprintf(text, sizeof(text), "r=%.0fpx", r);
        cv::putText(canvas, text, c + cv::Point(14, 18),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, kAim, 2, cv::LINE_AA);
      }
    }
  }

  // 圆心时序滤波：在原图坐标里做，避免与 ROI 裁剪坐标混用
  // 连续 kEscape 次都判为"跳变"就认为旧值错了，接受新值（否则会永久锁死）
  struct RuneCenterFilter
  {
    static constexpr int kLostMax{training::tune::kRuneLostMax};
    static constexpr int kEscape{training::tune::kRuneEscape};

    cv::Point2f last{-1.F, -1.F};
    int lost{0};
    int rejects{0};

    std::optional<cv::Point2f> apply(const std::optional<cv::Point2f> &in, float limit)
    {
      if (in)
      {
        if (last.x >= 0.0F && cv::norm(*in - last) > limit)
        {
          if (++rejects < kEscape)
            return last;
          rejects = 0;
        }
        else
        {
          rejects = 0;
        }
        last = *in;
        lost = 0;
        return last;
      }
      if (last.x >= 0.0F && ++lost <= kLostMax)
        return last;
      last = cv::Point2f(-1.0F, -1.0F);
      lost = 0;
      return std::nullopt;
    }

    void reset()
    {
      last = cv::Point2f(-1.0F, -1.0F);
      lost = 0;
      rejects = 0;
    }
  };

  // 按键切换事件日志：写 stdout + gui_events.log，便于事后回溯"当时开的哪个开关"
  std::ofstream &gui_event_log()
  {
    static std::ofstream ofs;
    if (!ofs.is_open())
      ofs.open("simulation/outputs/gui_events.log", std::ios::app);
    return ofs;
  }

  void log_gui(const char *key, const char *name, const char *state)
  {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch())
                        .count();
    std::printf("[gui] %s -> %s\n", name, state);
    std::fflush(stdout);
    auto &ofs = gui_event_log();
    if (ofs.is_open())
    {
      ofs << ms << ',' << key << ',' << name << ',' << state << '\n';
      ofs.flush();
    }
  }


  enum class RefineMode
  {
    kOff,
    kSubpix,
    kLines
  };

  const char *refine_name(RefineMode m)
  {
    switch (m)
    {
    case RefineMode::kSubpix:
      return "subpix";
    case RefineMode::kLines:
      return "lines";
    default:
      return "off";
    }
  }
  // 右上角：所有按键 + 当前开关状态（避免只显示一部分）
  void draw_switch_panel(cv::Mat &canvas, const training::TrackingState &st,
                         RefineMode refine)
  {
    const int panel_w = 430;
    const int panel_h = 190;
    const int x = std::max(10, canvas.cols - panel_w - 10);
    const int y = 10;
    cv::Mat roi = canvas(cv::Rect(x, y, panel_w, panel_h));
    roi.convertTo(roi, -1, 0.45, 0.0);

    const char *g2w[] = {"R", "R^T", "Rz(+90)R", "Rz(-90)R"};
    const int g2w_i = std::clamp(training::g_g2w_mode, 0, 3);
    const bool ca = training::dbg::ca_control_chain;
    const char *model = training::g_runtime.ca_use_singer ? "Singer" : "CA";
    const char *motion = training::g_motion == 0 ? "S" : (training::g_motion == 1 ? "M" : "R");

    char lines[7][160];
    std::snprintf(lines[0], sizeof(lines[0]), "CHAIN=%s MODEL=%s P=%s ROI=%s",
                  ca ? "CA" : "legacy", ca ? model : "-",
                  training::g_runtime.ca_use_future_p ? "future" : "current",
                  training::roi_mode_name(training::g_runtime.roi_mode));
    std::snprintf(lines[1], sizeof(lines[1]), "REFINE=%s  DRAG=%d  TRACE=%d",
                  refine_name(refine), training::g_ballistics_drag ? 1 : 0,
                  training::g_pipeline_trace.enabled() ? 1 : 0);
    std::snprintf(lines[2], sizeof(lines[2]), "VIDHUD=%d  CALIB=%d  G2W=%s",
                  training::g_runtime.vehicle_id_hud_all ? 1 : 0,
                  training::g_calib ? 1 : 0, g2w[g2w_i]);
    std::snprintf(lines[3], sizeof(lines[3]), "POFF=%+.1f YOFF=%+.1f GYOFF=%+.1f YH=%.1f",
                  training::g_pitch_offset * 180.0 / M_PI,
                  training::g_yaw_offset * 180.0 / M_PI,
                  training::g_gimbal_yaw_offset * 180.0 / M_PI,
                  training::g_yaw_rate_high);
    std::snprintf(lines[4], sizeof(lines[4]), "LEAD=%dms  MOT=%s  P1=%d  CTRV=%d",
                  static_cast<int>(training::g_pred_lead_s * 1000.0 + 0.5), motion,
                  st.vehicle.initialized() ? 1 : 0, st.ctrv_active ? 1 : 0);
    std::snprintf(lines[5], sizeof(lines[5]), "m:mode z:ROI v:chain g:model d:drag h:VID");
    std::snprintf(lines[6], sizeof(lines[6]), "t:trace c:calib p:refine j:yaw n:lead k:g2w");
    for (int i = 0; i < 7; ++i)
      cv::putText(canvas, lines[i], cv::Point(x + 8, y + 20 + i * 18),
                  cv::FONT_HERSHEY_SIMPLEX, 0.42,
                  i < 5 ? cv::Scalar(0, 255, 180) : cv::Scalar(210, 210, 210), 1, cv::LINE_AA);
    cv::putText(canvas, "u/i:pitch  [/]:yaw  \\:reset  o:reset  ?:opts  q:quit",
                cv::Point(x + 8, y + 20 + 7 * 18), cv::FONT_HERSHEY_SIMPLEX, 0.38,
                cv::Scalar(210, 210, 210), 1, cv::LINE_AA);
  }

  // 左下角：预测误差 + 距离 + 状态
  void draw_error_panel(cv::Mat &canvas, const training::TrackingState &st)
  {
    char line1[160];
    char line2[160];

    const int n_ms = static_cast<int>(training::g_pred_lead_s * 1000.0 + 0.5);

    if (st.has_pred_err)
      std::snprintf(line1, sizeof(line1),
                    "pred_err(%dms) = %6.1f mm   pnp_err = %6.1f mm",
                    n_ms, st.pred_err_mm,
                    st.has_pnp_err ? st.pnp_err_mm : std::nanf(""));
    else
      std::snprintf(line1, sizeof(line1),
                    "pred_err(%dms) =    ---      pnp_err = %6.1f mm",
                    n_ms, st.has_pnp_err ? st.pnp_err_mm : std::nanf(""));

    const char *ph{(st.phase == training::TrackingState::Phase::kTracking)    ? "TRACK"
                   : (st.phase == training::TrackingState::Phase::kDetecting) ? "DETECT"
                   : (st.phase == training::TrackingState::Phase::kTempLost)  ? "TEMP_LOST"
                                                                              : "LOST"};

    std::snprintf(line2, sizeof(line2), "dist=%5.2f m  reproj=%4.1f px  %s",
                  st.distance_m, st.reproj_err_px, ph);

    const int y{canvas.rows - 46};
    cv::putText(canvas, line1, cv::Point(12, y),
                cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
    cv::putText(canvas, line2, cv::Point(12, y + 26),
                cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(220, 220, 220), 2, cv::LINE_AA);
  }
}

// 真值采样：按预测的目标时刻回查
struct TruthSample
{
  training::TimePoint t;
  Eigen::Vector3d p;
  float yaw{0.F};
  int label{0};
};
constexpr double kBaselineMm{training::tune::kPredBaselineMm};

// 预测值 / 真值 CSV 日志
// 与 dbg::pred_log 配合：关闭时不打开文件、不产生任何 IO
class PredLog
{
public:
  bool open(const char *path)
  {
    fs_.open(path, std::ios::out | std::ios::trunc);
    if (!fs_.is_open())
      return false;
    fs_ << "time_ms,pred_t_ms,px,py,pz,tx,ty,tz,err_mm,label,"
           "dist_m,reproj_px,phase,class_id,conf,box_w,same_frames,lost_frames,"
           "spin_rate,vz,spin_r,spin_on,latency_ms,aim_x,aim_y,aim_z,aim_tau\n";
    return true;
  }

  void write(const training::TrackingState::PredSample &rec,
             const Eigen::Vector3d *truth, double err_mm, int label,
             long long now_ms, long long pred_t_ms)
  {
    if (!fs_.is_open())
      return;

    fs_ << now_ms
        << ','
        << pred_t_ms
        << ','
        << rec.p.x()
        << ','
        << rec.p.y()
        << ','
        << rec.p.z()
        << ',';

    if (truth)
      fs_ << truth->x()
          << ','
          << truth->y()
          << ','
          << truth->z()
          << ','
          << err_mm
          << ','
          << label
          << ',';
    else
      fs_ << ",,,NaN,-1,";

    fs_ << rec.dist_m
        << ','
        << rec.reproj_px
        << ','
        << phase_name(rec.phase)
        << ','
        << rec.class_id
        << ','
        << rec.confidence
        << ','
        << rec.box_w
        << ','
        << rec.same_frames
        << ','
        << rec.lost_frames
        << ','
        << rec.spin_rate
        << ','
        << rec.vz
        << ','
        << rec.spin_r
        << ','
        << rec.spin_on
        << ','
        << rec.latency_ms
        << ','
        << rec.aim_x
        << ','
        << rec.aim_y
        << ','
        << rec.aim_z
        << ','
        << rec.aim_tau
        << '\n';

    if (++count_ % 64 == 0)
      fs_.flush();
  }

  void close()
  {
    if (fs_.is_open())
    {
      fs_.flush();
      fs_.close();
    }
  }

private:
  static const char *phase_name(training::TrackingState::Phase p)
  {
    switch (p)
    {
    case training::TrackingState::Phase::kTracking:
      return "TRACK";
    case training::TrackingState::Phase::kDetecting:
      return "DETECT";
    case training::TrackingState::Phase::kTempLost:
      return "TEMP_LOST";
    default:
      return "LOST";
    }
  }

  std::ofstream fs_;
  int count_{0};
};

// 每帧每个检测输出一行日志
class DetLog
{
public:
  bool open(const char *path)
  {
    fs_.open(path, std::ios::out | std::ios::trunc);
    if (!fs_.is_open())
      return false;
    fs_ << "time_ms,n_det,idx,class_id,conf,box_w,cx,cy,est_dist,selected\n";
    return true;
  }

  void write(long long now_ms, int idx, int n_det,
             const training::Detection &d, double est_dist, bool selected)
  {
    if (!fs_.is_open())
      return;
    const cv::Point2f c{(d.corners[0] + d.corners[1] + d.corners[2] + d.corners[3]) * 0.25F};
    fs_ << now_ms
        << ','
        << n_det
        << ','
        << idx
        << ','
        << d.class_id
        << ','
        << d.confidence
        << ','
        << d.box.width
        << ','
        << c.x
        << ','
        << c.y
        << ','
        << est_dist
        << ','
        << (selected ? 1 : 0)
        << '\n';
    if (++count_ % 256 == 0)
      fs_.flush();
  }

  void close()
  {
    if (fs_.is_open())
    {
      fs_.flush();
      fs_.close();
    }
  }

private:
  std::ofstream fs_;
  int count_{0};
};

// 改动 G4：所有日志门控集中在这里定义（声明见 include/debug_flags.hpp）
namespace training::dbg
{
  bool init{true};        // [init] 启动配置
  bool io{true};          // [IO] / [read] / [Write]
  bool det{false};        // [det] 检测耗时、模型/模板加载
  bool rune{true};        // [rune] 圆心 r/w、模板分数
  bool gui{true};         // [gui] 按键切换提示（默认关，按键时不需要刷屏）
  bool aim{true};         // [aim] 云台角/偏差/指令（每 15 帧）
  bool trace{true};       // [trace] 抖动诊断
  bool sel{true};         // [sel] 选板事件
  bool calib{true};       // [calib] 标定与真值比对
  bool drop{false};       // [drop] 弹道补偿拆解
  bool truth{true};       // 真值
  bool tf{false};         // [tf] 世界系离散度（每 60 帧，噪声大，默认关）
  bool pred_log{true};    // 预测/检测日志
  bool cv_filter{false};  // 实验：CV 对比
  bool demo_write{false}; // 实验：正弦指令
  bool ca_control_chain{false}; // 实验：CA 独立控制链
} // namespace training::dbg

int main(int argc, char **argv)
{
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  // XN11：可选命令行预设（不依赖环境变量；默认值在 runtime_config.hpp）
  std::string config_path = "configs/simulation.yaml";
  for (int i = 1; i < argc; ++i)
  {
    const std::string arg{argv[i]};
    if (arg == "--singer")
      training::g_runtime.ca_use_singer = true;
    else if (arg == "--ca")
      training::g_runtime.ca_use_singer = false;
    else if (arg == "--ca-chain")
      training::g_runtime.ca_control_chain = true;
    else if (arg == "--legacy-chain")
      training::g_runtime.ca_control_chain = false;
    else if (arg == "--trace")
      training::g_runtime.pipeline_trace = true;
    else if (arg == "--no-trace")
      training::g_runtime.pipeline_trace = false;
    else if (arg == "--hud-all")
      training::g_runtime.vehicle_id_hud_all = true;
    else if (arg == "--no-hud-all")
      training::g_runtime.vehicle_id_hud_all = false;
    else if (arg.rfind("--roi=", 0) == 0)
    {
      const std::string v = arg.substr(6);
      if (v == "off")
        training::g_runtime.roi_mode = training::RoiMode::kOff;
      else if (v == "manual")
        training::g_runtime.roi_mode = training::RoiMode::kManual;
      else
        training::g_runtime.roi_mode = training::RoiMode::kAuto;
    }
    else if (arg.rfind("--", 0) != 0)
      config_path = arg;
  }
  // XN11：行为开关统一来自 runtime_config.hpp，不再读环境变量。
  training::dbg::ca_control_chain = training::g_runtime.ca_control_chain;
  training::g_ballistics_drag = training::g_runtime.ballistic_drag;
  training::g_pipeline_trace.configure(training::g_runtime.pipeline_trace,
                                       training::g_runtime.pipeline_trace_dir);

  const auto config = training::load_config(config_path);
  const auto calibration = training::load_calibration(config);
  training::io::IoContext devices{config};
  training::TrackingState tracking;

  training::truth::SimTruth truth;
  // 真值改用 ROS 话题 /simulator/marker（旧的 /tmp/talos_ipc_meta 在本机不存在）。
  // ⚠ 订阅必须在 devices.open() **之后**建立：
  //   IoContext 的 node_ 是在 open() 里创建的，之前 devices.node() 返回 nullptr，
  //   SimTruth::open 会直接失败 —— 那就是"面板仍然没有数据"的原因。
  bool truth_ok{false};
  std::vector<training::truth::Target> truth_targets;
  std::vector<training::truth::Rune> truth_runes;
  std::deque<TruthSample> truth_hist;

  PredLog pred_log;
  const bool pred_log_ok{training::dbg::pred_log && pred_log.open("simulation/outputs/pred_log.csv")};
  DetLog det_log;
  const bool det_log_ok{training::dbg::pred_log && det_log.open("simulation/outputs/det_log.csv")};

  devices.open();

  // 节点已就绪，此时才能挂真值订阅
  truth_ok = training::dbg::truth && truth.open(devices.node());
  if (training::dbg::truth)
  {
    std::printf("[truth] 真值源 = /simulator/marker  %s（node=%s）\n",
                truth_ok ? "订阅成功" : "订阅失败",
                devices.node() ? "已创建" : "**空指针**");
    std::fflush(stdout);
  }

  // 把启动默认值写进事件日志（这样日志里总能找到"本次运行是什么配置"）
  {
    auto &ofs = gui_event_log();
    if (!ofs.is_open())
      ofs.open("simulation/outputs/gui_events.log", std::ios::app);
    if (ofs.is_open())
    {
      const auto now = std::chrono::system_clock::now();
      const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          now.time_since_epoch())
                          .count();
      ofs << ms << ",start,默认配置," << "ROI=off,refine=subpix,drag="
          << (training::g_ballistics_drag ? "on" : "off") << '\n';
      ofs.flush();
    }
    if (training::dbg::init)
      std::printf("[init] 默认配置: ROI=auto(default), refine=subpix, drag=%s\n",
                  training::g_ballistics_drag ? "on" : "off");
    std::fflush(stdout);
  }

  // XN11：数值调参统一在 tuning.hpp 的 training::g_tune；无环境变量覆盖。
  training::DetMode mode{training::DetMode::kArmor}; // 默认自瞄；按 m 切换
  training::VehicleIdDeploy vehicle_id_deploy;
  bool vid_hud_all = training::g_runtime.vehicle_id_hud_all;
  const double vid_min_frontality = training::g_runtime.vehicle_id_min_frontality;
  {
    const std::string model_path = training::g_runtime.vehicle_id_model;
    std::ifstream model_file(model_path);
    if (model_file.good())
    {
      if (vehicle_id_deploy.load(model_path))
        std::printf("[vid] loaded %s\n", model_path.c_str());
      else
        std::printf("[vid] load failed: %s\n", model_path.c_str());
    }
    else
    {
      std::printf("[vid] model not found: %s\n", model_path.c_str());
    }
  }

  training::RoiMode roi_mode = training::g_runtime.roi_mode;
  const float manual_zoom = 2.0F;
  RefineMode refine_mode = RefineMode::kSubpix; // 默认开启亚像素精修
  RuneCenterFilter rune_filter;
  const int subpix_win = 5;
  double last_ms = 0.0;

  while (!interrupted)
  {
    const auto input = devices.read();

    training::Command command{};
    std::vector<training::Detection> detections;
    bool has_logo = false;

    if (input)
    {

      // ROI
      const auto t0 = std::chrono::steady_clock::now();

      bool used_roi = false;
      if (roi_mode == training::RoiMode::kAuto)
      {
        const float w_m = (mode == training::DetMode::kArmor) ? 0.225F : 0.0F;
        const auto plan = training::lesson04_roi_plan(
            tracking, calibration, input->image.cols, input->image.rows, w_m);
        if (plan.use)
        {
          detections = training::lesson03_detection_roi(
              input->image, plan.center,
              static_cast<float>(input->image.cols) / plan.side, mode);
          used_roi = true;
        }
      }
      else if (roi_mode == training::RoiMode::kManual)
      {
        const cv::Point2f c{(tracking.target_px.x >= 0.F)
                                ? tracking.target_px
                                : cv::Point2f(input->image.cols * 0.5F,
                                              input->image.rows * 0.5F)};
        detections = training::lesson03_detection_roi(input->image, c, manual_zoom, mode);
        used_roi = true;
      }

      if (!used_roi)
        detections = training::lesson03_detection(input->image, mode);

      // 亚像素精修
      if (!detections.empty())
      {
        if (refine_mode == RefineMode::kSubpix)
          training::lesson03_refine_subpix(input->image, detections, subpix_win);
        else if (refine_mode == RefineMode::kLines)
          training::lesson03_refine_quad_lines(input->image, detections);
      }

      // 能量机关圆心：在原图坐标里做时序滤波
      // lesson03 只负责单帧
      // 若把时序放进 lesson03，ROI 裁剪坐标会和原图坐标混用
      // 表现为圆心被锁到画面角落无法归位
      if (mode == training::DetMode::kRune && !detections.empty())
      {
        const float w = std::max(detections.front().box.width, 4.F);
        const auto filtered = rune_filter.apply(detections.front().center,
                                                std::max(0.6F * w, 12.F));
        for (auto &d : detections)
          d.center = filtered;
      }

      // 坐标系诊断：目标静止时，正确模式下 p_world 的抖动应最小
      {
        static std::deque<Eigen::Vector3d> recent;
        static int diag_n = 0;
        if (tracking.phase == training::TrackingState::Phase::kTracking)
        {
          recent.push_back(tracking.position);
          while (recent.size() > 60)
            recent.pop_front();
        }
        if (++diag_n % 60 == 0 && recent.size() == 60)
        {
          Eigen::Vector3d mean = Eigen::Vector3d::Zero();
          for (const auto &p : recent)
            mean += p;
          mean /= static_cast<double>(recent.size());
          double var = 0.0;
          for (const auto &p : recent)
            var += (p - mean).squaredNorm();
          const double sd = std::sqrt(var / static_cast<double>(recent.size()));
          if (training::dbg::tf)
            std::printf("[tf] mode=%d  p_world=(%+.2f,%+.2f,%+.2f)  std=%.0f mm\n",
                        training::g_g2w_mode, mean.x(), mean.y(), mean.z(), sd * 1000.0);
          std::fflush(stdout);
        }
      }

      // 计时
      last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      // 真值采集，供 250 ms 后按目标时刻回查
      if (truth_ok)
      {
        truth.poll(truth_targets, truth_runes);
        // poll() 给的是**相机光学系**位置，这里换算到我们自己的世界系，
        // 好和 p_pred 同一约定比较（用的就是我们自己的 R，不加任何假设）。
        if (!truth_targets.empty())
        {
          const Eigen::Matrix3d Rc2g =
              (calibration.camera_to_gimbal.rows() == 3 &&
               calibration.camera_to_gimbal.cols() == 3)
                  ? calibration.camera_to_gimbal
                  : Eigen::Matrix3d::Identity();
          const Eigen::Matrix3d Rg2w = r_gimbal_to_world(input->imu_q);
          for (auto &t : truth_targets)
          {
            const Eigen::Vector3d pc(t.position[0], t.position[1], t.position[2]);
            const Eigen::Vector3d pw = Rg2w * (Rc2g * pc);
            t.position[0] = static_cast<float>(pw.x());
            t.position[1] = static_cast<float>(pw.y());
            t.position[2] = static_cast<float>(pw.z());
          }
        }
        if (truth_targets.empty())
        {
          static int warn = 0;
          if (++warn == 60 && training::dbg::truth)
            std::printf("[truth] /simulator/marker 上还没有装甲板（仿真器可能暂停或未生成靶车）\n");
        }
        else
        {
          // 只打一次：确认收到真值，并给出它的坐标系取值，
          // 便于和 [calib] 的 p_world 对比，确认两套坐标是否同一个约定。
          // 只打一次：把自己和**所有**装甲板列出来，用来标定两套坐标的关系。
          // 光看"选中的那块"没用 —— 选错了会让人以为真值本身错。
          static bool first = true;
          if (first && training::dbg::truth)
          {
            first = false;
            std::printf("[truth] 收到 %zu 块装甲板（已减去原点）\n", truth_targets.size());
            std::printf("[truth] /tf 里的帧数 = %zu\n", truth.frame_count());
            std::printf("[truth] 我们的估计 p_world=(%+.2f,%+.2f,%+.2f) |p|=%.2f  "
                        "p_gimbal=(%+.2f,%+.2f,%+.2f)\n",
                        tracking.position.x(), tracking.position.y(), tracking.position.z(),
                        tracking.position.norm(),
                        training::g_target_gimbal.x(),
                        training::g_target_gimbal.y(),
                        training::g_target_gimbal.z());
            // **全部打印**（22 块也不多），按 id 排序。
            // 按 id 排是为了多次运行之间能逐行对比；d 只是参考，不参与挑选。
            std::vector<const training::truth::Target *> v;
            v.reserve(truth_targets.size());
            for (const auto &t : truth_targets)
              v.push_back(&t);
            std::sort(v.begin(), v.end(), [](const auto *a, const auto *b)
                      { return a->armor_label < b->armor_label; });
            for (const auto *t : v)
            {
              const Eigen::Vector3d tp(t->position[0], t->position[1], t->position[2]);
              std::printf("[truth]   id=%2u  d=%6.2f  (%+7.3f,%+7.3f,%+7.3f)  "
                          "|t|=%6.3f  yaw=%+7.1f\u00b0\n",
                          static_cast<unsigned>(t->armor_label),
                          (tp - tracking.position).norm(),
                          t->position[0], t->position[1], t->position[2],
                          tp.norm(), t->yaw * 180.0 / 3.14159265358979);
            }
            std::fflush(stdout);
          }
        }
        if (!truth_targets.empty())
        {
          // 选离我们当前估计最近的靶车（防止拿错车）
          const training::truth::Target *pick = &truth_targets[0];
          double best = 1e9;
          for (const auto &t : truth_targets)
          {
            const Eigen::Vector3d tp(t.position[0], t.position[1], t.position[2]);
            const double d = (tp - tracking.position).squaredNorm();
            if (d < best)
            {
              best = d;
              pick = &t;
            }
          }
          truth_hist.push_back({input->timestamp,
                                Eigen::Vector3d(pick->position[0],
                                                pick->position[1],
                                                pick->position[2]),
                                pick->yaw,
                                static_cast<int>(pick->armor_label)});
          while (truth_hist.size() > 120)
            truth_hist.pop_front();
        }
      }

      // 静止靶验收：PnP 位置与该时刻真值比对
      tracking.has_pnp_err = false;
      if (truth_ok && !truth_targets.empty() &&
          tracking.phase == training::TrackingState::Phase::kTracking)
      {
        double best = 1e9;
        Eigen::Vector3d tp;
        for (const auto &t : truth_targets)
        {
          const Eigen::Vector3d p(t.position[0], t.position[1], t.position[2]);
          const double d = (p - tracking.position).squaredNorm();
          if (d < best)
          {
            best = d;
            tp = p;
          }
        }
        if (best < 25.0) // 5 m 以内才算同一块板
        {
          tracking.pnp_err_mm = (tp - tracking.position).norm() * 1000.0;
          tracking.has_pnp_err = true;
        }
      }

      // 写回
      // 状态只由 lesson4 更新
      // main 不直接写入 TrackingState 字段
      // X3.3：TEMP_LOST 时给候选板做无状态车辆编号分类，供 l4 重捕获门使用
      if (mode == training::DetMode::kArmor &&
          tracking.phase == training::TrackingState::Phase::kTempLost &&
          vehicle_id_deploy.ready())
      {
        for (auto &dd : detections)
        {
          if (armor_frontality(dd) < vid_min_frontality)
          {
            dd.vehicle_id = 0;
            dd.vehicle_id_conf = 0.F;
            dd.vehicle_id_valid = false;
            continue;
          }
          const auto cr = vehicle_id_deploy.classify(input->image, dd);
          dd.vehicle_id = cr.raw_id;
          dd.vehicle_id_conf = cr.conf;
          dd.vehicle_id_valid = cr.raw_id != 0 && cr.conf >= 0.5F;
        }
      }

      // lesson4 目标跟踪
      const auto target{training::lesson04_tracking(detections,
                                                    mode,
                                                    input->timestamp,
                                                    input->imu_q,
                                                    calibration,
                                                    tracking)};

      // X1：车辆编号数据采集（默认关闭；设 ARMOR_ID_DATASET_DIR 开启）
      if (training::g_runtime.armor_id_capture && tracking.selected_idx >= 0 &&
          tracking.selected_idx < static_cast<int>(detections.size()))
      {
        training::vehicle_id::save_sample(
            input->image, detections[static_cast<size_t>(tracking.selected_idx)],
            input->timestamp, tracking.selected_idx,
            training::g_runtime.armor_id_dataset_dir);
      }

      // X3.1：车辆编号 4 类推理 + 5 帧投票
      // TEMP_LOST/unknown 时保留上一 confirmed id，不把身份清空。
      if (tracking.phase == training::TrackingState::Phase::kLost)
      {
        vehicle_id_deploy.reset();
        tracking.vehicle_id_raw = 0;
        tracking.vehicle_id_confirmed = 0;
        tracking.vehicle_id_conf = 0.F;
        tracking.vehicle_id_ms = 0.F;
        tracking.vehicle_id_confirmed_valid = false;
        tracking.vehicle_id_unknown = true;
      }

      const int prev_id = tracking.vehicle_id_confirmed;
      const float prev_conf = tracking.vehicle_id_conf;
      const bool hold_valid = tracking.vehicle_id_confirmed_valid;

      if (vehicle_id_deploy.ready() && tracking.selected_idx >= 0 &&
          tracking.selected_idx < static_cast<int>(detections.size()))
      {
        const auto &sel_det = detections[static_cast<size_t>(tracking.selected_idx)];
        const double sel_front = armor_frontality(sel_det);
        const auto vr = (sel_front < vid_min_frontality)
                            ? vehicle_id_deploy.mark_unknown()
                            : vehicle_id_deploy.update(input->image, sel_det);
        tracking.vehicle_id_raw = vr.raw_id;
        tracking.vehicle_id_conf = vr.conf;
        tracking.vehicle_id_ms = static_cast<float>(vr.ms);
        static int vid_dbg_n = 0;
        if (training::g_runtime.vehicle_id_debug && ++vid_dbg_n % 30 == 0)
        {
          std::printf("[vid] raw=%d conf=%.3f confirmed=%d id=%d unk=%d ms=%.2f\n",
                      vr.raw_id, vr.conf, vr.confirmed ? 1 : 0, vr.confirmed_id,
                      vr.unknown ? 1 : 0, vr.ms);
          std::fflush(stdout);
        }
        if (vr.unknown && hold_valid)
        {
          // 分类器暂时 unknown：保留上一 confirmed 身份
          tracking.vehicle_id_confirmed = prev_id;
          tracking.vehicle_id_conf = prev_conf;
          tracking.vehicle_id_confirmed_valid = true;
          tracking.vehicle_id_unknown = true;
        }
        else
        {
          tracking.vehicle_id_confirmed = vr.confirmed_id;
          tracking.vehicle_id_confirmed_valid = vr.confirmed;
          tracking.vehicle_id_unknown = vr.unknown;
        }
      }
      else
      {
        tracking.vehicle_id_raw = 0;
        tracking.vehicle_id_ms = 0.F;
        tracking.vehicle_id_confirmed = hold_valid ? prev_id : 0;
        tracking.vehicle_id_conf = hold_valid ? prev_conf : 0.F;
        tracking.vehicle_id_confirmed_valid = hold_valid;
        tracking.vehicle_id_unknown = true;
      }

      // 写入det_log
      if (det_log_ok)
      {
        const long long now_ms{std::chrono::duration_cast<std::chrono::milliseconds>(
                                   input->timestamp.time_since_epoch())
                                   .count()};
        const int n_det{static_cast<int>(detections.size())};
        for (int i = 0; i < n_det; ++i)
        {
          const auto &dd{detections[static_cast<size_t>(i)]};
          const double est{(calibration.valid() && dd.box.width > 1.F)
                               ? calibration.matrix.at<double>(0, 0) * (dd.large_armor ? 0.225 : 0.135) / dd.box.width
                               : 0.0};
          det_log.write(now_ms, i, n_det, dd, est, /*selected=*/i == tracking.selected_idx);
        }
      }

      // lesson5 开火
      // 丢目标时续发用的"最后一条有效指令"
      static training::Command last_cmd{};
      static bool has_last{false};
      static training::TimePoint last_t{};

      if (target)
      {
        // 把当前云台角同步给 lesson05（开火门控用）
        // imu_q = Rz(yaw)·Ry(−pitch)·Rx(roll)，所以反解：
        {
          const Eigen::Matrix3d R = input->imu_q.toRotationMatrix();
          training::g_gimbal_yaw = std::atan2(R(1, 0), R(0, 0));
          // imu_q = Rz(yaw)·Ry(−pitch)·Rx(roll)  ⇒  R(2,0) = sin(pitch)
          // 所以直接 asin 就得到 pitch。之前多了一个负号，导致
          // g_gimbal_pitch 与 [IO] 打印的 pitch 反号 -> 伺服环越跑越抬头。
          training::g_gimbal_pitch = std::asin(std::clamp(R(2, 0), -1.0, 1.0));
        }

        // 改动 J1：云台角速度（°/s）——由反馈角差分 + 一阶低通
        // 用途：HUD 显示 + 判断"指令在转但反馈没跟上"（滞后）还是"反馈自己在抖"
        {
          static double prev_yaw{0.0}, prev_pitch{0.0};
          static training::TimePoint prev_t{};
          static bool has_prev{false};
          const auto now_tp = std::chrono::steady_clock::now();
          if (has_prev)
          {
            const double dt = std::chrono::duration<double>(now_tp - prev_t).count();
            if (dt > 1e-4 && dt < 0.5)
            {
              const double wy =
                  std::remainder(training::g_gimbal_yaw - prev_yaw, 2.0 * M_PI) / dt;
              const double wp = (training::g_gimbal_pitch - prev_pitch) / dt;
              training::g_gimbal_yaw_rate = 0.8 * training::g_gimbal_yaw_rate + 0.2 * wy;
              training::g_gimbal_pitch_rate = 0.8 * training::g_gimbal_pitch_rate + 0.2 * wp;
            }
          }
          prev_yaw = training::g_gimbal_yaw;
          prev_pitch = training::g_gimbal_pitch;
          prev_t = now_tp;
          has_prev = true;
        }

        // 标定打印：目标在云台系/世界系的方位，以及解算出来的瞄准角
        {
          static int calib_n = 0;
          if (++calib_n % 30 == 0)
          {
            const Eigen::Matrix3d R = r_gimbal_to_world(input->imu_q);
            const Eigen::Vector3d pg = R.transpose() * target->position;
            if (training::dbg::calib)
              std::printf("[calib] off=%.0f°  p_gimbal=(%+.2f,%+.2f,%+.2f) "
                          "p_world=(%+.2f,%+.2f,%+.2f)  yaw_g=%+.1f° yaw_w=%+.1f°\n",
                          training::g_gimbal_yaw_offset * 180.0 / M_PI,
                          pg.x(), pg.y(), pg.z(),
                          target->position.x(), target->position.y(), target->position.z(),
                          std::atan2(pg.y(), pg.x()) * 180.0 / M_PI,
                          std::atan2(target->position.y(), target->position.x()) * 180.0 / M_PI);
            std::fflush(stdout);
          }
        }

        command = training::lesson05_aiming(*target,
                                            input->timestamp,
                                            input->bullet_speed);

        // 记录最后一条有效指令，供丢目标时续发
        if (command.control && std::isfinite(command.yaw) && std::isfinite(command.pitch))
        {
          last_cmd = command;
          has_last = true;
          last_t = std::chrono::steady_clock::now();
        }
      }
      else if (has_last &&
               std::chrono::duration<double>(std::chrono::steady_clock::now() - last_t)
                       .count() < 0.5)
      {
        // ---- 丢目标时的指令保持（通讯层，关键）----
        // 仿真器收到 target_state == 0 会把 target_angles 置空 -> 云台**停在原地**，
        // 于是"有目标->无目标->有目标"会让云台走走停停、永远收敛不到位。
        // 这里在丢目标 0.5 s 内继续发送上一条有效指令（control=true），把动作走完。
        command = last_cmd;
        command.shoot = false;
      }

      // 250 ms 前对当前状态的预测值与当前测量值的对比
      //   dbg::truth  开：与真值比，写完整行（仿真器中）
      //   dbg::truth  关：只记预测值（实车）
      while (!tracking.pred_hist.empty())
      {
        const auto &rec{tracking.pred_hist.front()};
        const auto age{input->timestamp - rec.t};

        if (age < std::chrono::milliseconds(250))
          break; // 没到 250 ms

        if (age > std::chrono::milliseconds(310))
        {
          tracking.pred_hist.pop_front(); // 丢弃过期样本
          continue;
        }

        const auto t_target{rec.t + std::chrono::duration_cast<training::TimePoint::duration>(
                                        std::chrono::duration<double>(training::g_pred_lead_s))};

        const TruthSample *best{nullptr};
        double best_dt{1e9};
        if (truth_ok)
        {
          for (const auto &s : truth_hist)
          {
            const double dt_ms{std::abs(std::chrono::duration<double, std::milli>(
                                            s.t - t_target)
                                            .count())};
            if (dt_ms < best_dt)
            {
              best_dt = dt_ms;
              best = &s;
            }
          }
          if (best && best_dt >= 60.0)
            best = nullptr; // 真值离目标时刻太远
        }

        if (best)
        {
          tracking.pred_err_mm = (best->p - rec.p).norm() * 1000.0 - kBaselineMm;
          tracking.has_pred_err = true;
        }

        if (pred_log_ok)
        {
          const auto ms = [](const training::TimePoint &t)
          {
            return static_cast<long long>(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    t.time_since_epoch())
                    .count());
          };
          pred_log.write(rec,
                         best ? &best->p : nullptr,
                         tracking.pred_err_mm,
                         best ? best->label : -1,
                         ms(input->timestamp),
                         ms(t_target));
        }

        tracking.pred_hist.pop_front();
      }

      if (mode == training::DetMode::kRune && !detections.empty())
        has_logo = detections.front().center.has_value();
    }
    if (interrupted)
      break;

    if (training::dbg::demo_write)
    {
      const double t{std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()};

      command.control = true;
      command.shoot = false;
      command.yaw = -1.5708 + 0.6 * std::sin(t * 0.5);
      command.pitch = 0.4363 + 0.10 + 0.05 * std::sin(t * 0.3);
    }

    devices.write(command);

    // HUD：给所有检测框补车辆编号（无状态分类，不投票）
    if (devices.config.display && vid_hud_all && mode == training::DetMode::kArmor &&
        input && vehicle_id_deploy.ready())
    {
      for (auto &dd : detections)
      {
        if (armor_frontality(dd) < vid_min_frontality)
        {
          dd.vehicle_id = 0;
          dd.vehicle_id_conf = 0.F;
          dd.vehicle_id_valid = false;
          continue;
        }
        const auto cr = vehicle_id_deploy.classify(input->image, dd);
        dd.vehicle_id = cr.raw_id;
        dd.vehicle_id_conf = cr.conf;
        dd.vehicle_id_valid = cr.raw_id != 0 && cr.conf >= 0.5F;
      }
    }

    if (devices.config.display)
    {
      // 没有新帧时也刷新窗口，否则窗口会假死、按键无响应
      cv::Mat canvas;
      if (input)
      {
        canvas = input->image.clone();
        if (mode == training::DetMode::kArmor)
        {
          draw_armors(canvas, detections, vid_hud_all);
          draw_prediction(canvas, tracking);
          draw_cv_prediction(canvas, tracking);
          draw_aim_point(canvas, tracking, input->imu_q, calibration);
        }
        else
        {
          draw_runes(canvas, detections);
        }
      }
      else
      {
        canvas = cv::Mat(240, 640, CV_8UC3, cv::Scalar(30, 30, 30));
        cv::putText(canvas, "waiting for /image_raw ...", cv::Point(20, 130),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 200, 255), 2);
      }

      {
        const char *roi_txt = (roi_mode == training::RoiMode::kAuto)     ? "auto"
                              : (roi_mode == training::RoiMode::kManual) ? "manual"
                                                               : "off";
        // 状态分两行显示：一行放"检测/IO"状态，一行放"瞄准参数"。
        // 原来挤成一行约 110 字符，1280 宽也要溢出。
        const cv::Scalar hud_col = (mode == training::DetMode::kArmor)
                                       ? cv::Scalar(0, 255, 0)
                                       : cv::Scalar(0, 128, 255);
        char hud1[128];
        std::snprintf(hud1, sizeof(hud1), "%s  %zu  %.1fms  ROI:%s  %s  drag:%s",
                      mode == training::DetMode::kArmor ? "ARMOR" : "RUNE",
                      detections.size(), last_ms, roi_txt, refine_name(refine_mode),
                      training::g_ballistics_drag ? "on" : "off");
        char hud2[128];
        std::snprintf(hud2, sizeof(hud2), "n:%dms  poff:%+.1f  mot:%s  gy%+.0f gp%+.0f°/s",
                      static_cast<int>(training::g_pred_lead_s * 1000.0 + 0.5),
                      training::g_pitch_offset * 180.0 / M_PI,
                      training::g_motion == 0 ? "S" : (training::g_motion == 1 ? "M" : "R"),
                      training::g_gimbal_yaw_rate * 180.0 / M_PI,
                      training::g_gimbal_pitch_rate * 180.0 / M_PI);
        cv::putText(canvas, hud1, cv::Point(10, 22), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    hud_col, 1);
        cv::putText(canvas, hud2, cv::Point(10, 44), cv::FONT_HERSHEY_SIMPLEX, 0.55,
                    hud_col, 1);

        char hud3[160];
        std::snprintf(hud3, sizeof(hud3),
                      "VID raw=%d %.2f  confirmed=%d valid=%d unk=%d",
                      tracking.vehicle_id_raw,
                      static_cast<double>(tracking.vehicle_id_conf),
                      tracking.vehicle_id_confirmed,
                      tracking.vehicle_id_confirmed_valid ? 1 : 0,
                      tracking.vehicle_id_unknown ? 1 : 0);
        cv::putText(canvas, hud3, cv::Point(10, 66), cv::FONT_HERSHEY_SIMPLEX, 0.48,
                    tracking.vehicle_id_unknown ? cv::Scalar(0, 200, 255) : hud_col, 1);
      }

      draw_switch_panel(canvas, tracking, refine_mode);

      if (mode == training::DetMode::kArmor)
        draw_error_panel(canvas, tracking);

      cv::imshow("RoboMaster training", canvas);
      const int key = cv::waitKey(1);
      if (key == 27 || key == 'q')
        break;
      if (key == 'm' || key == 'M' || key == '\t')
      {
        mode = (mode == training::DetMode::kArmor) ? training::DetMode::kRune
                                                   : training::DetMode::kArmor;
        tracking = training::TrackingState{};
        rune_filter.reset();
        log_gui("m", "检测模式",
                mode == training::DetMode::kArmor ? "装甲板" : "能量机关");
      }
      else if (key == 'z' || key == 'Z')
      {
        roi_mode = (roi_mode == training::RoiMode::kOff)    ? training::RoiMode::kAuto
                   : (roi_mode == training::RoiMode::kAuto) ? training::RoiMode::kManual
                                                  : training::RoiMode::kOff;
        training::g_runtime.roi_mode = roi_mode;
        log_gui("z", "ROI",
                roi_mode == training::RoiMode::kAuto     ? "自动(PnP)"
                : roi_mode == training::RoiMode::kManual ? "手动 2.0x"
                                               : "关闭");
      }
      else if (key == '[' || key == ']')
      {
        training::g_gimbal_yaw_offset +=
            (key == '[' ? -5.0 : 5.0) * M_PI / 180.0;
        char buf[48];
        std::snprintf(buf, sizeof(buf), "%.0f°",
                      training::g_gimbal_yaw_offset * 180.0 / M_PI);
        log_gui(key == '[' ? "[" : "]", "云台偏置", buf);
      }
      else if (key == '\\')
      {
        training::g_gimbal_yaw_offset = 0.0;
        log_gui("\\", "云台偏置", "复位 0°");
      }
      else if (key == 'c' || key == 'C')
      {
        training::g_calib = !training::g_calib;
        log_gui("c", "静态标定", training::g_calib ? "开始（±3° 台阶）" : "结束");
      }
      else if (key == 'u' || key == 'U' || key == 'i' || key == 'I')
      {
        const double step = (key == 'u' || key == 'U') ? -1.0 : 1.0;
        training::g_pitch_offset += step * M_PI / 180.0;
        char buf[40];
        std::snprintf(buf, sizeof(buf), "%+.1f°",
                      training::g_pitch_offset * 180.0 / M_PI);
        log_gui(key == 'u' ? "u" : "i", "pitch 偏置", buf);
      }
      else if (key == 'o' || key == 'O')
      {
        training::g_pitch_offset = 0.0;
        training::g_yaw_offset = 0.0;
        log_gui("o", "瞄准偏置", "复位 0°");
      }
      else if (key == 'j' || key == 'J')
      {
        // 偏航"高档"（平移靶用）分档；俯仰固定 0.15 rad/s 不在这里调
        static const double steps[] = {0.3, 0.6, 1.0, 1.5};
        static int idx = 2; // 默认 1.0 rad/s
        idx = (idx + 1) % 4;
        training::g_yaw_rate_high = steps[idx];
        char buf[40];
        std::snprintf(buf, sizeof(buf), "yaw高 %.1f（低 %.1f）",
                      steps[idx], training::g_yaw_rate_low);
        log_gui("j", "偏航限速", buf);
      }
      else if (key == 'v' || key == 'V')
      {
        training::dbg::ca_control_chain = !training::dbg::ca_control_chain;
        training::g_runtime.ca_control_chain = training::dbg::ca_control_chain;
        log_gui("v", "控制链",
                training::dbg::ca_control_chain ? "CA" : "angle-KF");
      }
      else if (key == 'g' || key == 'G')
      {
        training::g_runtime.ca_use_singer = !training::g_runtime.ca_use_singer;
        log_gui("g", "CA链模型",
                training::g_runtime.ca_use_singer ? "Singer" : "CA");
      }
      else if (key == 'h' || key == 'H')
      {
        training::g_runtime.vehicle_id_hud_all = !training::g_runtime.vehicle_id_hud_all;
        vid_hud_all = training::g_runtime.vehicle_id_hud_all;
        log_gui("h", "全板VID", training::g_runtime.vehicle_id_hud_all ? "开" : "关");
      }
      else if (key == '?' || key == '/')
      {
        std::printf("[opts] ROI=%s chain=%s model=%s p=%s drag=%d vidHUD=%d trace=%d calib=%d poff=%+.1f yoff=%+.1f gyoff=%+.1f yawHi=%.1f lead=%dms\n",
                    training::roi_mode_name(training::g_runtime.roi_mode),
                    training::g_runtime.ca_control_chain ? "CA" : "legacy",
                    training::g_runtime.ca_use_singer ? "singer" : "ca",
                    training::g_runtime.ca_use_future_p ? "future" : "current",
                    training::g_runtime.ballistic_drag ? 1 : 0,
                    training::g_runtime.vehicle_id_hud_all ? 1 : 0,
                    training::g_pipeline_trace.enabled() ? 1 : 0,
                    training::g_calib ? 1 : 0,
                    training::g_pitch_offset * 180.0 / M_PI,
                    training::g_yaw_offset * 180.0 / M_PI,
                    training::g_gimbal_yaw_offset * 180.0 / M_PI,
                    training::g_yaw_rate_high,
                    static_cast<int>(training::g_pred_lead_s * 1000.0 + 0.5));
        std::fflush(stdout);
        log_gui("?", "opts", "see terminal");
      }
      else if (key == 't' || key == 'T')
      {
        training::g_runtime.pipeline_trace = !training::g_runtime.pipeline_trace;
        training::g_pipeline_trace.configure(training::g_runtime.pipeline_trace,
                                             training::g_runtime.pipeline_trace_dir);
        log_gui("t", "pipeline trace",
                training::g_runtime.pipeline_trace ? "开" : "关");
      }
      else if (key == 'k' || key == 'K')
      {
        training::g_g2w_mode = (training::g_g2w_mode + 1) % 4;
        static const char *nm[] = {"R", "R^T", "Rz(+90)R", "Rz(-90)R"};
        log_gui("k", "云台->世界 模式", nm[training::g_g2w_mode]);
      }
      else if (key == 'n' || key == 'N')
      {
        static const double steps[] = {0.0, 0.10, 0.25, 0.50};
        static int idx = 2; // 默认 250 ms
        idx = (idx + 1) % 4;
        training::g_pred_lead_s = steps[idx];
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.0f ms", steps[idx] * 1000.0);
        log_gui("n", "预测提前量", buf);
      }
      else if (key == 'd' || key == 'D')
      {
        training::g_ballistics_drag = !training::g_ballistics_drag;
        training::g_runtime.ballistic_drag = training::g_ballistics_drag;
        log_gui("d", "空气阻力",
                training::g_ballistics_drag ? "开" : "关（抛体模型）");
      }
      else if (key == 'p' || key == 'P')
      {
        refine_mode = (refine_mode == RefineMode::kOff)      ? RefineMode::kSubpix
                      : (refine_mode == RefineMode::kSubpix) ? RefineMode::kLines
                                                             : RefineMode::kOff;
        log_gui("p", "亚像素精修", refine_name(refine_mode));
      }
    }
  }

  pred_log.close();
  det_log.close();
  devices.close();
}
