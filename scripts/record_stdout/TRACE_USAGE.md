# trace 怎么用

## 1. 先装 l4 refactor 包

```bash
/home/mm/dsh/stepF/l4_refactor/deploy/install_l4_refactor.sh /path/to/repo
cd /path/to/repo
cmake --build build --clean-first -j8
```

没装这个包，`PIPELINE_TRACE_DIR` 不会有输出。

## 2. 跑一次，打开 trace

用绝对路径，避免 `run_and_save.sh` 切 cwd 后路径变：

```bash
cd /path/to/repo
TRACE=$PWD/simulation/outputs/history/trace_$(date +%Y%m%d_%H%M%S)
PIPELINE_TRACE_DIR="$TRACE" \
LOG_QUIET=1 /home/mm/dsh/stepF/scripts/run_sim_logged.sh
```

也可以直接跑：

```bash
PIPELINE_TRACE_DIR="$TRACE" ./build/training configs/simulation.yaml
```

跑完看目录：

```text
$TRACE/observe.jsonl
$TRACE/select.jsonl
$TRACE/track.jsonl
$TRACE/predict.jsonl
$TRACE/control.jsonl
$TRACE/fire.jsonl
```

每行是一帧的一个 stage：

```json
{"frame":1780482345,"t":1780482.345,"stage":"observe",
 "class_id":10,"p_world":[1.2,2.4,0.8],"reproj_px":0.5,...}
```

## 3. 直接看单帧

```bash
python3 /home/mm/dsh/stepF/scripts/trace_report.py \
  --dir "$TRACE" --frame 1780482345
```

输出：

```text
frame=1780482345
  observe  t=... p_world=[1.2,2.4,0.8] reproj_px=0.5 class_id=10
  select   t=... selected_idx=0 same_frames=5 phase=2
  track    t=... position=[...] velocity=[...] vehicle_center=[...]
  predict  t=... p_pred_world=[...] kf_pitch_c=...
  control  t=... baz=... bel=... v_norm=...
  fire     t=... cmd... shoot=1 dir_ok=1 ...
```

没记住 frame？先看汇总：

```bash
python3 /home/mm/dsh/stepF/scripts/trace_report.py --dir "$TRACE"
```

打印前几帧：

```bash
python3 /home/mm/dsh/stepF/scripts/trace_report.py --dir "$TRACE" --sample 5
```

## 4. 对比旧/新（baseline）

```bash
# 旧版本跑一遍
OLD=/path/trace_old
# 新版本跑一遍
NEW=/path/trace_new

python3 /home/mm/dsh/stepF/scripts/trace_report.py \
  --dir "$NEW" --compare "$OLD"
```

会按 frame/stage/字段统计：

```text
observe.p_world    n=... mean=... max=...
select.selected_idx...
track.position...
predict.p_pred_world...
```

目标：

- 行为不变：`mean/max` 应接近 0；
- 若 `selected_idx` 不同，先查 `select`；
- 若 `observe.p_world` 不同，查 `frames/PnP`；
- 若 `predict` 不同但 `track` 相同，查投影/预测。

## 5. 每条 trace 是干嘛的

| stage | 说明 | 典型问题 |
|---|---|---|
| observe | 选中板的 PnP/世界位置/协方差 | p_world 跳、reproj 大、深度错 |
| select | 2D 选板/迟滞 | idx 抖、换板、锁错板 |
| track | position/velocity、P1 applied/health、CV/EKF 输出 | 状态跳、P1 是否被用、CV 污染 |
| predict | 250ms 预测世界点 + pitch d/c | 黄框上下、pitch c 未用 |
| control | l5 量测/KF/速度 | baz/bel 抖、KF 相位 |
| fire | 六条件/cmd | 为什么不开火、cmd 偏差 |

## 6. 用 trace 回答具体问题

### 黄色框上下

看 `predict`：

- `p_pred_world` 的 z 周期；
- `kf_pitch_c` 是否非零，但 `p_pred` 没吃 `½cT²`；
- `p_world` 本身是否在动。

### 蓝色准星乱飞

看 `track`：

- `velocity` 是否有尖峰；
- `vehicle_center` 是否跳；
- 对应 `select.selected_idx` 是否换板；
- 对应 `observe.p_world` 是否跳。

### 为什么没开火

看 `fire`：

- `dir_ok/pitch_ok/conf_ok/...` 哪一项 0；
- `cmd` 与反馈差。

### 为什么 PnP 差

看 `observe`：

- `reproj_px` 大不大；
- `cov_diag` 深度是否很大；
- `p_world` 与 truth 同 ID 对比。

## 7. 注意

- 不设 `PIPELINE_TRACE_DIR` 时 trace 关闭，零开销；
- 每次跑用新目录，避免混合；
- trace 是数值/ID，不含图像；需要图时另存；
- `frame` 是图像时间戳 ms，l4/l5 可 join；
- 旧/新对比时，两个目录必须同场景、同目标、同起点。

## 8. 一句话

> 设 `PIPELINE_TRACE_DIR` 跑一次 → `trace_report.py --frame` 看一帧 → `--compare` 看旧/新差异。  
> 先看 `observe`，再看 `select/track`，最后看 `predict/control/fire`。

---

## 9. 可以直接在主程序里调用

可以。`pipeline_trace.hpp` 是 header-only，`g_pipeline_trace` 是进程级单例：

```cpp
#include "pipeline_trace.hpp"

// lesson04 返回后
if (target && training::g_pipeline_trace.enabled())
{
  std::ostringstream f;
  f << "\"selected_idx\":" << tracking.selected_idx
    << ",\"phase\":" << static_cast<int>(tracking.phase)
    << ",\"target_pos\":" << training::PipelineTrace::v3(target->position)
    << ",\"target_vel\":" << training::PipelineTrace::v3(target->velocity);
  training::g_pipeline_trace.write("main_target", input->timestamp, f.str());
}

// lesson05 返回后
if (training::g_pipeline_trace.enabled())
{
  std::ostringstream f;
  f << "\"cmd_yaw_deg\":" << command.yaw * 180.0 / M_PI
    << ",\"cmd_pitch_deg\":" << command.pitch * 180.0 / M_PI
    << ",\"control\":" << (command.control ? 1 : 0)
    << ",\"shoot\":" << (command.shoot ? 1 : 0);
  training::g_pipeline_trace.write("main_command", input->timestamp, f.str());
}
```

- 不需要显式 init；设 `PIPELINE_TRACE_DIR` 即可；
- 多线程安全；
- `main_target/main_command` 会和 `observe/select/track/predict/control/fire` 用同一个 `frame` join。

### 但 main 只能看到“最终输入/输出”

main 里能抓到：

- 检测数量、selected_idx；
- lesson4 返回的 `Target.position/velocity`；
- lesson5 返回的 `Command`；
- 最终 `shoot`。

main 看不到：

- 每块板的 PnP；
- 选板候选分数；
- 滤波器 x/P、IMM 模式概率；
- 4 板关联。

这些必须留在模块里，否则 trace 只能回答“最后错了”，不能回答“哪一级错了”。

> 推荐两层：
> **模块 trace（observe/select/track/predict/control/fire）+ main final（target/command）**。  
> 只加 main 可以快速看端到端，但不能替代模块 trace。
