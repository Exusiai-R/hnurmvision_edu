#pragma once
// X3.1：4 类车辆编号 ONNX 部署 + 5 帧投票。
//
// 输入：BGR 图 + selected Detection（bbox）
// 输出：raw class / confirmed id / unknown
//
// 模型：1x3x128x128，输出 1x4（B2/B3/B4/unknown）。
// 训练归一化：img/127.5 - 1，BGR 顺序。
#include "types.hpp"
#include "vehicle_id_vote.hpp"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <string>

namespace training
{
  class VehicleIdDeploy
  {
  public:
    struct Result
    {
      int raw_id{0};        // 0 unknown
      int confirmed_id{0};  // 0 unknown
      float conf{0.0F};
      bool confirmed{false};
      bool unknown{true};
      double ms{0.0};
    };

    bool load(const std::string &model_path)
    {
      try
      {
        net_ = cv::dnn::readNetFromONNX(model_path);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        ready_ = true;
        vote_.clear();
        return true;
      }
      catch (const cv::Exception &e)
      {
        ready_ = false;
        return false;
      }
    }

    bool ready() const { return ready_; }
    void reset() { vote_.clear(); }

    // 给候选板做无状态分类，不污染 5 帧投票。
    Result classify(const cv::Mat &image, const Detection &d)
    {
      Result r;
      if (!ready_ || image.empty() || d.box.width < 4 || d.box.height < 4)
        return r;
      const float x0 = std::max(0.F, d.box.x);
      const float y0 = std::max(0.F, d.box.y);
      const float x1 = std::min(static_cast<float>(image.cols), d.box.x + d.box.width);
      const float y1 = std::min(static_cast<float>(image.rows), d.box.y + d.box.height);
      if (x1 - x0 < 4 || y1 - y0 < 4) return r;
      cv::Mat crop = image(cv::Rect(static_cast<int>(x0), static_cast<int>(y0),
                                    static_cast<int>(x1 - x0), static_cast<int>(y1 - y0)));
      cv::Mat in; cv::resize(crop, in, cv::Size(128, 128), 0, 0, cv::INTER_AREA);
      cv::Mat blob = cv::dnn::blobFromImage(in, 1.0 / 127.5, cv::Size(128, 128),
                                            cv::Scalar(127.5, 127.5, 127.5), false, false, CV_32F);
      net_.setInput(blob);
      cv::Mat out = net_.forward();
      if (out.total() < 4) return r;
      const float *p = out.ptr<float>();
      const int k = static_cast<int>(std::max_element(p, p + 4) - p);
      float sum = 0.F; for (int i = 0; i < 4; ++i) sum += std::exp(p[i] - p[k]);
      r.conf = 1.F / std::max(sum, 1e-9F);
      r.raw_id = (k == 3) ? 0 : (k + 2);
      r.confirmed = r.raw_id != 0;
      r.confirmed_id = r.raw_id;
      r.unknown = r.raw_id == 0;
      return r;
    }

    // 大角度/不可用板：向投票器写入 unknown，但不跑分类器。
    Result mark_unknown()
    {
      Result r;
      const auto v = vote_.update(0, 0.0F);
      r.confirmed = v.confirmed;
      r.confirmed_id = v.vehicle_id;
      r.unknown = true;
      return r;
    }

    Result update(const cv::Mat &image, const Detection &d)
    {
      Result r;
      if (!ready_ || image.empty() || d.box.width < 4 || d.box.height < 4)
        return r;

      cv::Rect2f box = d.box;
      const float x0 = std::max(0.F, box.x);
      const float y0 = std::max(0.F, box.y);
      const float x1 = std::min(static_cast<float>(image.cols), box.x + box.width);
      const float y1 = std::min(static_cast<float>(image.rows), box.y + box.height);
      if (x1 - x0 < 4 || y1 - y0 < 4)
        return r;
      cv::Mat crop = image(cv::Rect(static_cast<int>(x0), static_cast<int>(y0),
                                    static_cast<int>(x1 - x0), static_cast<int>(y1 - y0)));
      cv::Mat in;
      cv::resize(crop, in, cv::Size(128, 128), 0, 0, cv::INTER_AREA);
      cv::Mat blob = cv::dnn::blobFromImage(in, 1.0 / 127.5, cv::Size(128, 128),
                                            cv::Scalar(127.5, 127.5, 127.5),
                                            false, false, CV_32F);
      const auto t0 = std::chrono::steady_clock::now();
      net_.setInput(blob);
      cv::Mat out = net_.forward();
      const auto t1 = std::chrono::steady_clock::now();
      r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      if (out.total() < 4)
        return r;
      const float *p = out.ptr<float>();
      const int k = static_cast<int>(std::max_element(p, p + 4) - p);
      float sum = 0.F;
      for (int i = 0; i < 4; ++i) sum += std::exp(p[i] - p[k]);
      const float conf = 1.F / std::max(sum, 1e-9F);
      const int raw = (k == 3) ? 0 : (k + 2); // 0 B2,1 B3,2 B4,3 unknown
      r.raw_id = raw;
      r.conf = conf;
      const auto v = vote_.update(raw, conf);
      r.confirmed = v.confirmed;
      r.confirmed_id = v.vehicle_id;
      r.unknown = !v.confirmed || v.vehicle_id == 0;
      return r;
    }

  private:
    cv::dnn::Net net_;
    VehicleIdVote vote_;
    bool ready_{false};
  };
} // namespace training
