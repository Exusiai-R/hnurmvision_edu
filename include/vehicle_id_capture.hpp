#pragma once
#include <algorithm>
// X1：车辆编号数据采集接口。
//
// 注意：装甲板上的数字是**车辆/兵种编号**，不是板面编号。
// 同一辆车的 4 块板同号；数字用于多目标身份/重捕获，不用于区分 4 面。
//
// 这里只做：
//   1. 四角透视 warp；
//   2. 按采样率保存 selected/candidate 样本；
//   3. 写 samples.jsonl（class_id + 框 + 角点 + frame）。
// 不在这里做 OCR 分类。

#include "types.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <array>

namespace training::vehicle_id
{
  struct Result
  {
    int id{-1};        // 1..5, 7; 0/6 特殊
    float conf{0.0F};
    bool valid{false};
    const char *src{"none"}; // dnn / ocr / vote
  };

  // 严格物理尺寸：小板 135x125 mm，大板 225x125 mm。
  // 四角 -> 物理矩形，margin 也按 mm，不再用图像百分比。
  inline cv::Mat warp_quad(const cv::Mat &image,
                           const std::array<cv::Point2f, 4> &quad,
                           bool large_armor,
                           double px_per_mm, double pad_mm)
  {
    if (image.empty())
      return {};
    const double W_mm = large_armor ? 225.0 : 135.0;
    const double H_mm = 125.0;
    const int pw = std::max(16, static_cast<int>(std::lround(W_mm * px_per_mm)));
    const int ph = std::max(16, static_cast<int>(std::lround(H_mm * px_per_mm)));
    const int pad = std::max(0, static_cast<int>(std::lround(pad_mm * px_per_mm)));
    const cv::Point2f dst[4] = {
        {static_cast<float>(pad), static_cast<float>(pad)},
        {static_cast<float>(pad + pw), static_cast<float>(pad)},
        {static_cast<float>(pad + pw), static_cast<float>(pad + ph)},
        {static_cast<float>(pad), static_cast<float>(pad + ph)}};
    const cv::Mat M = cv::getPerspectiveTransform(quad.data(), dst);
    cv::Mat out;
    cv::warpPerspective(image, out, M, cv::Size(pw + 2 * pad, ph + 2 * pad),
                        cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return out;
  }

  // 默认 bbox：原数据/模型的关键点顺序有 mirror/start 置换，不能直接当
  // TL/TR/BR/BL；bbox 是完整的板区域，数字不会被关键点四边形切掉。
  inline cv::Mat warp_armor(const cv::Mat &image, const Detection &d,
                            double px_per_mm = 2.0, double pad_mm = 6.0,
                            bool use_box = true)
  {
    if (image.empty())
      return {};
    std::array<cv::Point2f, 4> src{};
    if (use_box)
    {
      const auto &b = d.box;
      src = {cv::Point2f(b.x, b.y),
             cv::Point2f(b.x + b.width, b.y),
             cv::Point2f(b.x + b.width, b.y + b.height),
             cv::Point2f(b.x, b.y + b.height)};
    }
    else
    {
      src = d.corners;
    }
    return warp_quad(image, src, d.large_armor, px_per_mm, pad_mm);
  }

  inline bool save_sample(const cv::Mat &image, const Detection &d,
                          const TimePoint &timestamp, int selected_idx,
                          const std::string &dir)
  {
    if (dir.empty() || image.empty() || selected_idx < 0)
      return false;
    static std::mutex mu;
    static long long last_frame = -1;
    static int saved = 0;
    const long long frame = static_cast<long long>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            timestamp.time_since_epoch())
            .count());

    int every = 10;
    if (const char *e = std::getenv("ARMOR_ID_SAMPLE_EVERY"))
      every = std::max(1, std::atoi(e));
    if (frame == last_frame || (last_frame >= 0 && frame - last_frame < every))
      return false;
    last_frame = frame;

    bool small_only = true;
    if (const char *e = std::getenv("ARMOR_ID_SMALL_ONLY"))
      small_only = std::atoi(e) != 0;
    if (small_only && d.large_armor)
      return false;

    bool use_box = true;
    if (const char *e = std::getenv("ARMOR_ID_CROP_SRC"))
      use_box = std::string(e) != "corners";

    double px_per_mm = 2.0, pad_mm = 6.0;
    if (const char *e = std::getenv("ARMOR_ID_PX_PER_MM"))
      px_per_mm = std::clamp(std::atof(e), 0.5, 10.0);
    if (const char *e = std::getenv("ARMOR_ID_PAD_MM"))
      pad_mm = std::clamp(std::atof(e), 0.0, 30.0);

    const cv::Mat warp = warp_armor(image, d, px_per_mm, pad_mm, use_box);
    if (warp.empty())
      return false;
    const double W_mm = d.large_armor ? 225.0 : 135.0;
    const double H_mm = 125.0;

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec)
      return false;

    std::ostringstream fn;
    fn << "frame_" << frame << "_cls" << d.class_id << "_idx" << selected_idx
       << ".png";
    const auto img_path = std::filesystem::path(dir) / fn.str();
    if (!cv::imwrite(img_path.string(), warp))
      return false;

    std::ostringstream js;
    js << "{\"frame\":" << frame
       << ",\"file\":\"" << fn.str() << "\""
       << ",\"class_id\":" << d.class_id
       << ",\"large\":" << (d.large_armor ? 1 : 0)
       << ",\"conf\":" << d.confidence
       << ",\"box\":[" << d.box.x << ',' << d.box.y << ',' << d.box.width << ',' << d.box.height << ']'
       << ",\"corners\":[";
    for (int i = 0; i < 4; ++i)
    {
      if (i) js << ',';
      js << '[' << d.corners[static_cast<size_t>(i)].x << ',' << d.corners[static_cast<size_t>(i)].y << ']';
    }
    js << "],\"selected_idx\":" << selected_idx
       << ",\"plate_w_mm\":" << W_mm
       << ",\"plate_h_mm\":" << H_mm
       << ",\"px_per_mm\":" << px_per_mm
       << ",\"pad_mm\":" << pad_mm
       << ",\"rect_w\":" << warp.cols
       << ",\"rect_h\":" << warp.rows
       << ",\"small_only\":" << (small_only ? 1 : 0)
       << ",\"crop_src\":\"" << (use_box ? "box" : "corners") << "\""
       << ",\"vehicle_id_src\":\"dnn\"}\n";

    std::lock_guard<std::mutex> lock(mu);
    std::ofstream meta(std::filesystem::path(dir) / "samples.jsonl",
                       std::ios::out | std::ios::app);
    if (!meta.is_open())
      return false;
    meta << js.str();
    ++saved;
    return true;
  }
} // namespace training::vehicle_id
