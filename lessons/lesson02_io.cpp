#include "io_context.hpp"

#include "debug_flags.hpp"

#include <cstdio>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <thread>
#include <utility>

#include <opencv2/imgproc.hpp>

namespace training::io
{

  namespace
  {

    constexpr double kDeg2Rad{kPi / 180.0}; // 角度制->弧度制
    constexpr double kRad2Deg{180.0 / kPi}; // 弧度制->角度制
    // 与 simulation/simulator/config.toml 的 gimbal_pitch_limit 一致
    constexpr double kMaxPitch{45.0 * kDeg2Rad};
    // 反馈与图像时间差超过设定值默认认反馈过期
    constexpr int64_t kFeedbackStaleNs{100'000'000}; // 100 ms
    // read() 一帧等待的最长时间，超时返回 nullopt（使主循环发出停止指令）
    constexpr auto kFrameTimeout{std::chrono::milliseconds(50)};

    // 姿态角（deg，pitch 抬头为正）-> 四元数（x前 y左 z上）
    Eigen::Quaterniond to_quaternion(double yaw_deg, double pitch_deg, double roll_deg)
    {
      const Eigen::AngleAxisd yaw(yaw_deg * kDeg2Rad, Eigen::Vector3d::UnitZ());
      const Eigen::AngleAxisd pitch(-pitch_deg * kDeg2Rad, Eigen::Vector3d::UnitY());
      const Eigen::AngleAxisd roll(roll_deg * kDeg2Rad, Eigen::Vector3d::UnitX());
      Eigen::Quaterniond q = yaw * pitch * roll;
      q.normalize();
      return q;
    }

    // sensor_msgs/Image -> 私有的 BGR CV_8UC3
    bool to_bgr(const sensor_msgs::msg::Image &msg, cv::Mat &out)
    {
      if (msg.width == 0 || msg.height == 0 || msg.data.empty())
        return false;
      const int width = static_cast<int>(msg.width);
      const int height = static_cast<int>(msg.height);
      auto *data = const_cast<unsigned char *>(msg.data.data()); // 只读视图，随后立刻 clone

      int type = 0;
      int code = -1;
      if (msg.encoding == "bgr8")
      {
        type = CV_8UC3;
      }
      else if (msg.encoding == "rgb8")
      {
        type = CV_8UC3;
        code = cv::COLOR_RGB2BGR;
      }
      else if (msg.encoding == "mono8")
      {
        type = CV_8UC1;
        code = cv::COLOR_GRAY2BGR;
      }
      else
      {
        return false;
      }

      const cv::Mat view(height, width, type, data, msg.step);
      out = view.clone(); // 一次分配
      if (code >= 0)
        cv::cvtColor(out, out, code); // 原地转换节约一次分配
      return !out.empty();
    }
    // 改动 G3：原先是函数级 static，现在放文件作用域（可见、可 reset）
    TimePoint g_log_next{};
    uint8_t g_last_write_state{255};

    // read() 返回 nullopt 时的限流日志
    void log_nullopt(const char *why)
    {
      auto &next = g_log_next;
      const auto now = Clock::now();
      if (now < next)
        return;
      next = now + std::chrono::seconds(1);
      if (training::dbg::io)
        std::printf("[read] -> nullopt (%s)\n", why);
      std::fflush(stdout);
    }

  } // namespace

  void IoContext::open()
  {
    if (!rclcpp::ok())
    {
      rclcpp::init(0, nullptr, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
    }
    node_ = std::make_shared<rclcpp::Node>("training_io");

    auto qos = rclcpp::SensorDataQoS();
    qos.keep_last(5);

    image_sub_ = node_->create_subscription<sensor_msgs::msg::Image>("/image_raw", qos, [this](sensor_msgs::msg::Image::SharedPtr msg)
                                                                     { latest_image_ = std::move(msg); });

    recv_sub_ = node_->create_subscription<hnurm_interfaces::msg::VisionRecvData>("/vision_receive_data", qos, [this](hnurm_interfaces::msg::VisionRecvData::SharedPtr msg)
                                                                                  {
                                                                                    latest_recv_ = msg;
                                                                                    // 改动 E1：按时间戳缓存姿态，供 attitude_at() 取用
                                                                                    AttSample a;
                                                                                    a.stamp = rclcpp::Time(msg->header.stamp);
                                                                                    a.yaw_deg = msg->yaw;
                                                                                    a.pitch_deg = msg->pitch;
                                                                                    a.roll_deg = msg->roll;
                                                                                    if (att_hist_.empty() || a.stamp > att_hist_.back().stamp)
                                                                                      att_hist_.push_back(a);
                                                                                    else
                                                                                      att_hist_.push_back(a); // 乱序也收，取用时按时间找
                                                                                    const rclcpp::Time cutoff =
                                                                                        a.stamp - rclcpp::Duration::from_seconds(0.6);
                                                                                    while (att_hist_.size() > 2 && att_hist_.front().stamp < cutoff)
                                                                                      att_hist_.pop_front();
                                                                                    if (att_hist_.size() > 400)
                                                                                      att_hist_.pop_front(); });

    send_pub_ = node_->create_publisher<hnurm_interfaces::msg::VisionSendData>("/vision_send_data", qos);

    executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
    executor_->add_node(node_);

    base_ros_ = node_->now();
    base_steady_ = Clock::now();
  }

  // 改动 E1：取**图像时刻**的姿态。
  //   区间内：线性插值（yaw 用 shortest-angle 展开，避免 ±180° 跳变）
  //   晚于最新样本：用最后两点线性外推，但最多外推 kMaxExtrapMs
  //   早于最早样本：用最早那个
  bool IoContext::attitude_at(const rclcpp::Time &stamp, double &yaw, double &pitch,
                              double &roll)
  {
    constexpr double kMaxExtrapMs = 50.0;

    last_att_interp_ = false;
    last_att_span_ms_ = 0.0;
    if (att_hist_.empty())
      return false;

    // 找第一个 >= stamp 的样本
    std::size_t hi = 0;
    while (hi < att_hist_.size() && att_hist_[hi].stamp < stamp)
      ++hi;

    auto to_ms = [](const rclcpp::Duration &d)
    { return d.nanoseconds() / 1e6; };

    if (hi == 0) // 早于最早样本：就用最早
    {
      yaw = att_hist_.front().yaw_deg;
      pitch = att_hist_.front().pitch_deg;
      roll = att_hist_.front().roll_deg;
      last_att_dt_ms_ = -to_ms(stamp - att_hist_.front().stamp);
      return true;
    }
    if (hi >= att_hist_.size()) // 晚于最新样本：外推
    {
      const AttSample &b = att_hist_[att_hist_.size() - 1];
      const double dt = to_ms(stamp - b.stamp);
      last_att_dt_ms_ = dt;
      if (att_hist_.size() < 2 || dt > kMaxExtrapMs || dt <= 0.0)
      {
        yaw = b.yaw_deg;
        pitch = b.pitch_deg;
        roll = b.roll_deg;
        return true;
      }
      const AttSample &a = att_hist_[att_hist_.size() - 2];
      const double span = to_ms(b.stamp - a.stamp);
      if (span <= 0.0)
      {
        yaw = b.yaw_deg;
        pitch = b.pitch_deg;
        roll = b.roll_deg;
        return true;
      }
      const double k = std::clamp(dt / span, 0.0, 1.0);
      const double dyaw = std::remainder(b.yaw_deg - a.yaw_deg, 360.0);
      yaw = b.yaw_deg + dyaw * k;
      pitch = b.pitch_deg + (b.pitch_deg - a.pitch_deg) * k;
      roll = b.roll_deg + (b.roll_deg - a.roll_deg) * k;
      last_att_interp_ = true;
      last_att_span_ms_ = span;
      return true;
    }

    // 正常区间：在 hi-1 与 hi 之间插值
    const AttSample &a = att_hist_[hi - 1];
    const AttSample &b = att_hist_[hi];
    const double span = to_ms(b.stamp - a.stamp);
    const double off = to_ms(stamp - a.stamp);
    if (span <= 0.0)
    {
      yaw = b.yaw_deg;
      pitch = b.pitch_deg;
      roll = b.roll_deg;
      return true;
    }
    last_att_dt_ms_ = std::min(off, span - off); // 到最近样本的距离
    const double k = std::clamp(off / span, 0.0, 1.0);
    const double dyaw = std::remainder(b.yaw_deg - a.yaw_deg, 360.0);
    yaw = a.yaw_deg + dyaw * k;
    pitch = a.pitch_deg + (b.pitch_deg - a.pitch_deg) * k;
    roll = a.roll_deg + (b.roll_deg - a.roll_deg) * k;
    last_att_interp_ = true;
    last_att_span_ms_ = span;
    return true;
  }

  std::optional<SensorData> IoContext::read()
  {
    if (!executor_)
      return std::nullopt;

    const auto ddl = Clock::now() + kFrameTimeout;

    while (Clock::now() < ddl)
    {
      // 直接用剩余时间：有消息立刻返回，无消息则睡到截止，避免 2 ms 空转
      const auto remain = std::chrono::duration_cast<std::chrono::nanoseconds>(ddl - Clock::now());
      if (remain.count() <= 0)
        break;
      executor_->spin_once(remain);
      if (!latest_image_)
        continue;
      const rclcpp::Time stamp(latest_image_->header.stamp);
      if (!have_frame_ || stamp != last_frame_stamp_)
        break;
    }

    if (!latest_image_)
    {
      log_nullopt("No image!");
      return std::nullopt;
    }
    const rclcpp::Time stamp(latest_image_->header.stamp);
    if (have_frame_ && stamp == last_frame_stamp_)
    {
      log_nullopt("Duplicate!");
      return std::nullopt; // 同一帧不重复
    }
    if (!latest_recv_)
    {
      log_nullopt("No feedback!");
      return std::nullopt; // 没有姿态
    }
    // 检查图像与反馈的同步性
    const rclcpp::Time feedback_stamp(latest_recv_->header.stamp);
    if (std::llabs((stamp - feedback_stamp).nanoseconds()) > kFeedbackStaleNs)
    {
      log_nullopt("TLE");
      return std::nullopt;
    }

    SensorData data;
    if (!to_bgr(*latest_image_, data.image))
    {
      log_nullopt("Bad bgr!");
      return std::nullopt;
    }

    data.timestamp = base_steady_ +
                     std::chrono::nanoseconds((stamp - base_ros_).nanoseconds());
    // 改动 E1：姿态取**图像时刻**，而不是"最新一帧反馈"。
    // 取不到历史（例如刚启动）才退回最新一帧。
    {
      double y = latest_recv_->yaw, p = latest_recv_->pitch, r = latest_recv_->roll;
      if (!attitude_at(stamp, y, p, r))
      {
        last_att_interp_ = false;
        last_att_dt_ms_ = 999.0; // 打点：说明退化了
      }
      data.imu_q = to_quaternion(y, p, r);
    }

    if (latest_recv_->bullet_speed.data > 0)
    {
      bullet_speed_ = static_cast<double>(latest_recv_->bullet_speed.data);
    }
    data.bullet_speed = bullet_speed_;

    have_frame_ = true;
    last_frame_stamp_ = stamp;

    // 演示用
    ++frame_count_;
    const auto now = Clock::now();
    if (now >= next_log_)
    {
      next_log_ = now + std::chrono::milliseconds(500); // 2 行/秒，视频里更"活"
      if (training::dbg::io)
        // att= 距离最近姿态样本多远（改动 E1 前这个值是「图像与最新反馈之差」，
        // 最坏 100 ms；现在应在半个反馈周期内，约 5~15 ms）
        std::printf("[IO] yaw=%7.2f  pitch=%6.2f  bullet=%5.1f m/s  frames=%d  "
                    "att=%+5.1fms interp=%d\n",
                    latest_recv_->yaw, latest_recv_->pitch, data.bullet_speed, frame_count_,
                    last_att_dt_ms_, last_att_interp_ ? 1 : 0);
      std::fflush(stdout);
    }

    return data;
  }

  void IoContext::write(const Command &command)
  {

    if (!send_pub_ || !node_ || !rclcpp::ok())
      return;
    hnurm_interfaces::msg::VisionSendData msg;

    msg.header.stamp = node_->now();     // 打时间戳(计算结束的时间)
    msg.header.frame_id = "gimbal_link"; // 云台系

    const bool feedback_ok{latest_recv_ && latest_recv_->work_mode.data == hnurm_interfaces::msg::WorkMode::AUTO_AIM};
    const bool angle_ok{std::isfinite(command.yaw) && std::isfinite(command.pitch) && std::abs(command.pitch) <= kMaxPitch};

    const bool active{command.control && feedback_ok && angle_ok};

    if (!active)
    {
      msg.target_state.data = hnurm_interfaces::msg::TargetState::LOST_TARGET;
      msg.yaw = -25.0F;
      msg.pitch = 0.0F;
      msg.target_distance = 0.0F;
    }

    else
    {
      msg.target_state.data = (command.shoot && config.allow_fire)
                                  ? hnurm_interfaces::msg::TargetState::FIRE
                                  : hnurm_interfaces::msg::TargetState::CONVERGING;

      // 转为角度制
      msg.yaw = static_cast<float>(command.yaw * kRad2Deg);
      msg.pitch = static_cast<float>(command.pitch * kRad2Deg);

      msg.target_distance = 0.0F;
    }

    send_pub_->publish(msg);

    // 演示用（改动 G3：原 static 提到文件作用域）
    auto &last_state = g_last_write_state;
    if (msg.target_state.data != last_state)
    {
      last_state = msg.target_state.data;
      if (training::dbg::io)
        std::printf("[Write] target_state -> %u (yaw=%.2f pitch=%.2f)\n",
                    msg.target_state.data, msg.yaw, msg.pitch);
      std::fflush(stdout);
    }
    return;
  }

  void IoContext::close()
  {
    if (node_ && rclcpp::ok())
    {
      Command stop{};
      write(stop);

      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    if (executor_)
    {
      executor_->cancel();
      if (node_)
        executor_->remove_node(node_);
      executor_.reset();
    }

    image_sub_.reset();
    recv_sub_.reset();
    send_pub_.reset();

    node_.reset();

    if (rclcpp::ok())
      rclcpp::shutdown();

    return;
  }
} // namespace training::io
