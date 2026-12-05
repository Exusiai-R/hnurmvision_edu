#pragma once
// ==================== 统一运行开关/路径（XN11）====================
// 所有“需要在外部设置才能生效”的行为开关集中在这里。
// 默认值就是程序内配置；不再依赖环境变量。
// 数值调参仍在 tuning.hpp 的 training::g_tune。
#include <string>

namespace training
{
  enum class RoiMode
  {
    kOff,
    kAuto,
    kManual
  };

  inline const char *roi_mode_name(RoiMode m)
  {
    switch (m)
    {
    case RoiMode::kOff:
      return "off";
    case RoiMode::kManual:
      return "manual";
    case RoiMode::kAuto:
    default:
      return "auto";
    }
  }

  struct RuntimeConfig
  {
    // ---- 行为开关 ----
    RoiMode roi_mode{RoiMode::kAuto};
    bool ca_control_chain{false}; // v
    bool ca_use_singer{false};    // g
    bool ca_use_future_p{false};  // false=current p + l5 t_hit
    bool ca_adaptive_r{true};
    bool ca_adaptive_vel_scale{true};
    bool ballistic_drag{false};   // d
    bool vehicle_id_hud_all{true}; // h
    bool vehicle_id_debug{false};

    // ---- 车辆编号 ----
    double vehicle_id_min_frontality{0.50};
    std::string vehicle_id_model{"models/vehicle_id.onnx"};

    // ---- 模型/模板路径 ----
    std::string armor_model{"models/best.onnx"};
    std::string rune_model{"models/rune.onnx"};
    std::string rune_template{"assets/rune_logo.png"};

    // ---- 数据采集 ----
    bool armor_id_capture{false};
    std::string armor_id_dataset_dir{"simulation/outputs/armor_id"};
    int armor_id_sample_every{10};
    bool armor_id_small_only{true};
    bool armor_id_crop_corners{false};
    double armor_id_px_per_mm{2.0};
    double armor_id_pad_mm{6.0};

    // ---- trace ----
    bool pipeline_trace{false};
    std::string pipeline_trace_dir{"simulation/outputs/pipeline_trace"};
  };

  inline RuntimeConfig g_runtime;
} // namespace training
