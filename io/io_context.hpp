#include "config.hpp"
#include "types.hpp"
#include <memory>
#include <optional>
#include <deque>

#include <hnurm_interfaces/msg/vision_recv_data.hpp>
#include <hnurm_interfaces/msg/vision_send_data.hpp>
#include <rclcpp/executors/single_threaded_executor.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace training::io
{
  struct IoContext
  {
    IoContext() = default;
    explicit IoContext(const Config &c) : config(c) {}

    Config config;
    void open();
    // 暴露内部节点，供额外的话题订阅（如 /simulator/marker 真值）复用。
    // 这些订阅由 read() 里的 spin_once 顺带驱动，不需要另开线程。
    rclcpp::Node::SharedPtr node() const { return node_; }
    std::optional<SensorData> read();
    void write(const Command &command);
    void close();

  private:
    // ---- 改动 E1：姿态历史（用于按**图像时间戳**取姿态）----
    // 原来 data.imu_q 直接取"最新一帧反馈"，与最多差 100 ms (kFeedbackStaleNs) 
    // 云台以 57°/s 转动时，100 ms 就是 5.7° 的姿态误差，
    // 这一步的误差会被 p_world = R·p_gimbal 直接放大成位置误差 (实测世界系 std 250~590 mm)
    // 现在将反馈按时间戳缓存，取**图像时刻**的一个（线性插值 + 限幅外推）。
    struct AttSample
    {
      rclcpp::Time stamp;
      double yaw_deg{0.0};
      double pitch_deg{0.0};
      double roll_deg{0.0};
    };
    std::deque<AttSample> att_hist_;
    // 最近一次取姿态用到的插值信息（打点用）
    double last_att_dt_ms_{0.0};   // 图像时刻 − 最近样本时刻（ms）
    bool last_att_interp_{false};  // 是否用了插值/外推
    double last_att_span_ms_{0.0}; // 插值跨度（ms），越大越不可信

    // 取图像时刻的姿态；返回 false 表示历史里没有可用的样本
    bool attitude_at(const rclcpp::Time &stamp, double &yaw, double &pitch, double &roll);

    rclcpp::Node::SharedPtr node_;
    rclcpp::executors::SingleThreadedExecutor::SharedPtr executor_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Subscription<hnurm_interfaces::msg::VisionRecvData>::SharedPtr recv_sub_;
    rclcpp::Publisher<hnurm_interfaces::msg::VisionSendData>::SharedPtr send_pub_;

    sensor_msgs::msg::Image::SharedPtr latest_image_;
    hnurm_interfaces::msg::VisionRecvData::SharedPtr latest_recv_;

    rclcpp::Time base_ros_{0, 0, RCL_ROS_TIME};
    rclcpp::Time last_frame_stamp_{0, 0, RCL_ROS_TIME};

    TimePoint base_steady_;

    bool have_frame_{false};

    double bullet_speed_{25.0};

    // 演示用
    int frame_count_ = 0;  // 已处理帧数
    TimePoint next_log_{}; // TimePoint = std::chrono::steady_clock::time_point
  };
} // namespace training::io
