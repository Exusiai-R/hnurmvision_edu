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

namespace training::vehicle_id
{
  struct Result
  {
    int id{-1};        // 1..5, 7; 0/6 特殊
    float conf{0.0F};
    bool valid{false};
    const char *src{"none"}; // dnn / ocr / vote
  };

  inline cv::Mat warp_armor(const cv::Mat &image, const Detection &d,
                            int width = 128, int height = 64)
  {
    if (image.empty() || width <= 0 || height <= 0)
      return {};
    const cv::Point2f dst[4] = {
        {0.F, 0.F},
        {static_cast<float>(width - 1), 0.F},
        {static_cast<float>(width - 1), static_cast<float>(height - 1)},
        {0.F, static_cast<float>(height - 1)}};
    cv::Mat M = cv::getPerspectiveTransform(d.corners.data(), dst);
    cv::Mat out;
    cv::warpPerspective(image, out, M, cv::Size(width, height), cv::INTER_LINEAR,
                        cv::BORDER_REPLICATE);
    return out;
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

    const cv::Mat warp = warp_armor(image, d);
    if (warp.empty())
      return false;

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
