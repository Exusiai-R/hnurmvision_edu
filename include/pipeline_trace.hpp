#pragma once
// 结构化逐级 trace：每个模块一行 JSONL，按 frame 可 join。
//
// 启用：training::g_runtime.pipeline_trace=true（默认关闭）
// 目录：training::g_runtime.pipeline_trace_dir
// 按键：t 切换。
//
// 输出：<dir>/<stage>.jsonl
// 每行：{"frame":..,"t":..,"stage":"..",<fields>}
//
// 设计约束：
//   · 模块只写数值/ID，不写图像；
//   · 默认关闭；开启后每行 flush，崩溃也能保留；
//   · frame 用图像时间戳 ms，l4/l5 共用。

#include "types.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>

namespace training
{
  class PipelineTrace
  {
  public:
    PipelineTrace() = default;

    bool enabled() const { return enabled_; }
    const std::string &dir() const { return dir_; }

    // 由 main 在启动时按 g_runtime 配置，不再读环境变量。
    void configure(bool enabled, const std::string &dir)
    {
      enabled_ = false;
      dir_ = dir;
      if (!enabled || dir_.empty())
        return;
      std::error_code ec;
      std::filesystem::create_directories(dir_, ec);
      if (ec)
        return;
      enabled_ = true;
    }

    static long long frame_id(const TimePoint &t)
    {
      return static_cast<long long>(
          std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()).count());
    }

    static double time_s(const TimePoint &t)
    {
      return std::chrono::duration<double>(t.time_since_epoch()).count();
    }

    void write(const std::string &stage, const TimePoint &t, const std::string &fields)
    {
      if (!enabled_)
        return;
      std::lock_guard<std::mutex> lock(mu_);
      auto &f = files_[stage];
      if (!f.is_open())
      {
        const auto path = std::filesystem::path(dir_) / (stage + ".jsonl");
        f.open(path, std::ios::out | std::ios::app);
        if (!f.is_open())
          return;
      }
      f << "{\"frame\":" << frame_id(t)
        << ",\"t\":" << time_s(t)
        << ",\"stage\":\"" << stage << "\"";
      if (!fields.empty())
        f << ',' << fields;
      f << "}\n";
      f.flush();
    }

    static std::string v3(const Eigen::Vector3d &v)
    {
      std::ostringstream os;
      os.precision(9);
      os << '[' << v.x() << ',' << v.y() << ',' << v.z() << ']';
      return os.str();
    }

    static std::string q(const Eigen::Quaterniond &q)
    {
      std::ostringstream os;
      os.precision(9);
      os << '[' << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << ']';
      return os.str();
    }

    template <typename T>
    static std::string num(const char *key, T value)
    {
      std::ostringstream os;
      os << '"' << key << "\":" << value;
      return os.str();
    }

  private:
    bool enabled_{false};
    std::string dir_;
    std::mutex mu_;
    std::unordered_map<std::string, std::ofstream> files_;
  };

  inline PipelineTrace g_pipeline_trace;
} // namespace training
