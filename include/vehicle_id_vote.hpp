#pragma once
// X3.0 车辆编号 5 帧投票。
//
// 输入每帧 4 类模型结果（B2/B3/B4/unknown=0），输出确认编号。
// unknown/低置信帧不参与编号投票；5 帧内 >=3 次同号才确认。
#include <array>
#include <cstddef>

namespace training
{
  struct VehicleIdVoteConfig
  {
    int window{5};
    int min_votes{3};
    float min_conf{0.5F};
    int unknown_id{0};
  };

  struct VehicleIdVoteResult
  {
    int vehicle_id{0};
    bool confirmed{false};
    int votes{0};
    float conf{0.0F};
  };

  class VehicleIdVote
  {
  public:
    explicit VehicleIdVote(const VehicleIdVoteConfig &cfg = {}) : cfg_(cfg) { clear(); }

    void clear()
    {
      for (auto &v : ids_) v = cfg_.unknown_id;
      for (auto &c : confs_) c = 0.F;
      head_ = 0;
      size_ = 0;
    }

    VehicleIdVoteResult update(int vehicle_id, float conf)
    {
      int vid = (conf >= cfg_.min_conf && vehicle_id > 0) ? vehicle_id : cfg_.unknown_id;
      ids_[head_] = vid;
      confs_[head_] = conf;
      head_ = (head_ + 1) % static_cast<int>(ids_.size());
      if (size_ < static_cast<int>(ids_.size())) ++size_;

      int best = cfg_.unknown_id, best_n = 0;
      for (int i = 0; i < size_; ++i)
      {
        const int id = ids_[i];
        if (id == cfg_.unknown_id) continue;
        int n = 0;
        for (int j = 0; j < size_; ++j) n += (ids_[j] == id);
        if (n > best_n) { best_n = n; best = id; }
      }
      VehicleIdVoteResult r;
      r.votes = best_n;
      if (best_n >= cfg_.min_votes)
      {
        float sum = 0.F; int n = 0;
        for (int i = 0; i < size_; ++i)
          if (ids_[i] == best) { sum += confs_[i]; ++n; }
        r.vehicle_id = best;
        r.confirmed = true;
        r.conf = n ? sum / n : 0.F;
      }
      return r;
    }

  private:
    VehicleIdVoteConfig cfg_;
    std::array<int, 5> ids_{};
    std::array<float, 5> confs_{};
    int head_{0};
    int size_{0};
  };
} // namespace training
