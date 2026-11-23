#include "config.hpp"
#include "types.hpp"
#include <memory>
#include <optional>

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

    //演示用
    int frame_count_ = 0;  // 已处理帧数
    TimePoint next_log_{}; // TimePoint = std::chrono::steady_clock::time_point
  };
} // namespace training::io
