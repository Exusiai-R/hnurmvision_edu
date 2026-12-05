#pragma once
// 仿真器真值（第三版）：直接用 `/tf`，在**相机光学系**里给出装甲板位置
//
// 前两版为什么都不行：
//   ① /tmp/talos_ipc_meta 共享内存 —— 文件根本不存在
//   ② /simulator/marker + /odom_pose —— marker 是 map 系绝对坐标，
//      而 /odom_pose 恒为 (0,0,0)，减了等于没减；
//      再靠"选最近的板"跨坐标系挑，越挑越错（22 块里有 50 m 外的）。
//
// 这一版不再需要任何假设。仿真器把整棵树发在 /tf 上
// （simulation/simulator/src/ros2/plugin.rs:279 的 tf_tree!）：
//     map → odom → gimbal_link → camera_link → camera_optical_frame
//     map → armor_<id>                    （每块装甲板直接挂在 map 下）
// 所以
//     p_cam_truth = T(map→camera_optical_frame)^-1 · p_armor(map)
// 是**相机光学系**里的真值，和 PnP 的 p_cam 完全同一个约定，
// 既不需要 IMU，也不需要 odom，更不需要我们的世界系。
//
// 只读订阅，不发布任何东西。

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

namespace training::truth
{
  // position 这里是**相机光学系**（z 向前、x 向右、y 向下），与 PnP 的 p_cam 同系。
  struct Target
  {
    uint8_t team = 0;
    uint8_t armor_label = 0;
    uint8_t is_outpost = 0;
    float position[3]{};
    float vyaw = 0.F;
    float yaw = 0.F;

    float distance_to(const float p[3]) const
    {
      const float dx = position[0] - p[0];
      const float dy = position[1] - p[1];
      const float dz = position[2] - p[2];
      return std::sqrt(dx * dx + dy * dy + dz * dz);
    }
  };

  struct Rune
  {
    float position[3]{};
    float yaw = 0.F;
  };

  class SimTruth
  {
  public:
    bool open(const rclcpp::Node::SharedPtr &node)
    {
      if (!node)
        return false;
      sub_ = node->create_subscription<tf2_msgs::msg::TFMessage>(
          "/tf", rclcpp::QoS(128),
          [this](tf2_msgs::msg::TFMessage::SharedPtr msg)
          {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto &tr : msg->transforms)
            {
              Frame f;
              f.parent = tr.header.frame_id;
              f.t = Eigen::Vector3d(tr.transform.translation.x,
                                    tr.transform.translation.y,
                                    tr.transform.translation.z);
              Eigen::Quaterniond q(tr.transform.rotation.w,
                                   tr.transform.rotation.x,
                                   tr.transform.rotation.y,
                                   tr.transform.rotation.z);
              q.normalize();
              f.q = q;
              frames_[tr.child_frame_id] = f;
              ++recv_;
            }
          });
      ok_ = static_cast<bool>(sub_);
      return ok_;
    }

    bool ok() const { return ok_; }
    std::uint64_t received() const { return recv_; }

    std::size_t frame_count() const
    {
      std::lock_guard<std::mutex> lk(const_cast<std::mutex &>(mu_));
      return frames_.size();
    }

    // 每块装甲板在相机光学系里的位置
    void poll(std::vector<Target> &targets, std::vector<Rune> &runes)
    {
      targets.clear();
      runes.clear();
      std::lock_guard<std::mutex> lk(mu_);

      Eigen::Vector3d cam_t;
      Eigen::Quaterniond cam_q;
      if (!lookup("camera_optical_frame", cam_t, cam_q, 0))
        return;

      const Eigen::Quaterniond cam_q_inv = cam_q.conjugate();
      for (const auto &kv : frames_)
      {
        const std::string &name = kv.first;
        if (name.rfind("armor_", 0) != 0)
          continue;
        Eigen::Vector3d t;
        Eigen::Quaterniond q;
        if (!lookup(name, t, q, 0))
          continue;
        const Eigen::Vector3d p = cam_q_inv * (t - cam_t);

        Target tg;
        int id = 0;
        for (std::size_t k = 6; k < name.size() && name[k] >= '0' && name[k] <= '9'; ++k)
          id = id * 10 + (name[k] - '0');
        tg.armor_label = static_cast<uint8_t>(id & 0xFF);
        tg.position[0] = static_cast<float>(p.x());
        tg.position[1] = static_cast<float>(p.y());
        tg.position[2] = static_cast<float>(p.z());
        targets.push_back(tg);
      }
    }

  private:
    struct Frame
    {
      std::string parent;
      Eigen::Vector3d t{Eigen::Vector3d::Zero()};
      Eigen::Quaterniond q{Eigen::Quaterniond::Identity()};
    };

    bool lookup(const std::string &child, Eigen::Vector3d &t, Eigen::Quaterniond &q,
                int depth) const
    {
      if (depth > 8)
        return false;
      const auto it = frames_.find(child);
      if (it == frames_.end())
        return false;
      if (it->second.parent == "map" || it->second.parent.empty())
      {
        t = it->second.t;
        q = it->second.q;
        return true;
      }
      Eigen::Vector3d pt;
      Eigen::Quaterniond pq;
      if (!lookup(it->second.parent, pt, pq, depth + 1))
        return false;
      t = pt + pq * it->second.t;
      q = (pq * it->second.q).normalized();
      return true;
    }

    std::mutex mu_;
    std::map<std::string, Frame> frames_;
    rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr sub_;
    std::uint64_t recv_{0};
    bool ok_{false};
  };
}  // namespace training::truth
