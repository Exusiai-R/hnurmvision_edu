# 参考 `Ran_AutoFire`：他们怎么解我们正在撞的墙

> 仓库：<https://github.com/Exusiai-R/Ran_AutoFire>（已解压到 `/home/mm/dsh/ref_ran`）
> 它 `aimer/` 目录：**46 个源文件，10843 行**；我们 `include+io+lessons+src`：**19 个文件，5976 行**
> ⇒ 它是我们的 **1.8 倍**。所以"大"本身不是问题，**分层**才是差别。

---

## 一、它的模块划分

```
aimer/
├── auto_aim/
│   ├── detector_cuda/        854   TensorRT 推理
│   ├── detector_opencv/      495   传统视觉（备选）
│   ├── predictor/
│   │   ├── enemy_predictor/ 1082   ← 总调度：数据库 / 选靶 / 多模型 / 瞄准
│   │   ├── motion/          3567   ← 5 种运动模型
│   │   ├── aim/             1025   ← 弹丸检测 + 命中点修正
│   │   ├── enemy/            752   ← 装甲板关联（cost 匹配）
│   │   └── pnp/              121
├── base/
│   ├── math/filter/          571   Kalman / EKF（ceres jet 自动求导）
│   ├── robot/                984   ← coord_converter（延迟分层）
│   └── debug/                585
```

对照我们的结构：**只有 `lessons/` 一层**，所有东西（检测/选板/滤波/弹道/伺服）都塞在 lesson04 和 lesson05 里。

---

## 二、五个可以直接借鉴的设计

### ① 数据关联在**球极坐标**里做，且**用跟踪距离替换实测距离**

```cpp
// auto_aim/predictor/enemy/armor_identifier.cpp:55
double LightThread::get_cost(const ArmorInfo& in) const {
  if (in.detected.number != this->armor_info.detected.number) cost += 1.1;   // 编号不一致罚分
  YpdCoord in_ypd  = xyz_to_ypd(this->armor_info.pos);
  YpdCoord out_ypd = xyz_to_ypd(in.pos);
  // ★ 消除 dis 过大误差的影响：用**跟踪的**距离替换实测距离
  Eigen::Vector3d out_pos = ypd_to_xyz(YpdCoord(out_ypd.yaw, out_ypd.pitch, in_ypd.dis));
  cost += (in_pos - out_pos).norm() / (板对角线/2) * 0.5;
}
```

**这正是我们花了三周才撞出来的结论**：
PnP 深度野值（`dist×box_w` 变异系数 2.6%、框宽 73→49 px 深度 2.70→4.02 m）
不能进关联代价 —— **方向可靠、距离不可靠**。

> 对我们的意义：方案 D 的打分应该改成
> `cost = 1.1·(class 不同) + 角距离/板张角`，**距离项用滤波值而不是 PnP 值**。

### ② `credit_time`：每个模型/线程有"信用期"

```cpp
FilterThread::update() { credit_clock.update(); ... }
bool FilterThread::credit() const { return credit_clock.credit(); }  // 超时即失效
```

比我们的 `lock_miss` 计数更干净：**任何一层（单板/整车）只要超过 `credit_time` 没更新就自动失效**，
不需要在业务代码里到处写"丢失 N 帧才切换"。

### ③ 延迟是**一等公民**，有分层的时间预算

```cpp
// base/robot/coord_converter.hpp
double get_img_to_prediction_latency(...) const;
double get_prediction_time(...) const;
double get_img_to_hit_latency(...) const;
double get_fire_to_hit_latency(...) const;
double get_hit_time(...) const;
void catch_predict_timestamp();  void catch_send_timestamp();
```

**我们至今只有**：一个固定的 `g_pred_lead_s = 0.25`、一个 `pp.latency = pipeline_latency`，
而且这两者从未被分开验证过（P6：实测 `latency 66 ms + tau 109 ms = 175 ms`，固定 250 ms 是错的）。

### ④ 按车型选模型（不是一套模型打天下）

```cpp
enum class ModelType { SENTRY, INFANTRY, BALANCE_INFANTRY, OUTPOST, STATUE };
std::unique_ptr<EnemyModelInterface> enemy_models[MAX_ENEMY_NUMBER + 1];
```

运动模型有 5 种：`armor_model` / `enemy_model` / `top_model` / `top4_model` / `lmtd_top_model`，
其中 `top_model` 专门处理**换板跳变**（`jump_angle`、`OrientationSignFixer`、`SimpleRotateCounter`）。

> 我们的 `EkfSpin`（426 行）是这套东西的半成品，且 `kEnableSpinEkf=false`。

### ⑤ 用**弹丸回看**做闭环修正

```cpp
class AimCorrector {           // auto_aim/predictor/aim/aim_corrector.cpp
  aim::DetectBullet bullet_detector;   // 在图像里检测弹丸
  std::list<aim::IdProj> bullets;      // 记录每发弹丸的投影轨迹
  ProjectileSimulator simulator;       // 拟合弹道圆
};
```

它不靠静态 `pitch_offset`，而是**看弹丸实际飞到哪里，反推修正量**（`IdTLatencyAimCorrection`）。

> 我们的 `g_pitch_offset = −1.25°` 是手调的常数，且从未验证过。这条是"想打准"的终局方案。

---

## 三、映射到我们当前的问题清单

| 我们的问题（P 编号） | 它怎么解 | 我们该怎么借 |
|---|---|---|
| **P1 换板 4.9~9.4 次/秒** | ① 关联代价（球极 + 替换距离）② `credit_time` | 改方案 D 的打分函数，别只看像素距离 |
| **P5 深度野值 3.9%** | ① 关联时**不用**实测距离 | 弹道/`drop` 也别用实测距离 |
| **P6 固定 250 ms** | ③ 分层延迟函数 | 把 `img→pred→hit` 拆开算 |
| **P2 `vz` 噪声** | `math/filter` 用参量化 Q（`q.x/q.v` 从 yaml 读） | 把 CV 的 `q` 分轴、可配 |
| **P10 整车观测** | ④ 5 种运动模型 + 按车型工厂 | `EkfSpin` 补多板关联，或砍掉 |
| **P9 打不准** | ⑤ 弹丸回看修正 | 远期目标 |
| **P8 GPU** | TensorRT | 远期 |
| 坐标混乱 | ③ `coord_converter` 664 行 | 把 `p_cam/p_gimbal/p_world` 的换算收进一个类 |

---

## 四、不要照抄的部分

| 不要 | 原因 |
|---|---|
| 5 种运动模型全搬 | 我们连"换板"都没稳住，先做 1 种 + 整车中心 |
| ceres 自动求导 | 增加依赖；我们的 `EkfCtrv` 手推雅可比已经能跑 |
| TensorRT | 需要 GPU 环境与 ONNX 改造，先解决 CPU 下的算法问题 |
| 32k 行的分层 | 我们的 `lessons/` 是一讲一文件的**教学结构**，硬搬会破坏讲义 |

---

## 五、一句话总结

> `Ran_AutoFire` 比我们**大 1.8 倍**，但它的每一层都在回答一个具体问题：
> **关联**（cost）、**失效**（credit）、**时间**（latency 分层）、**模型**（按车型）、**误差**（弹丸回看）。
>
> 我们的 6k 行里，**这些层一个都没有** —— 全部压在 lesson04/lesson05 两个文件里，
> 靠 69 个 `constexpr` 和一堆 `printf` 硬撑。
>
> 所以问题不是"太大"，而是**没有分层**：改一个参数要翻三个文件，
> 而且没人能说清哪一层在生效（`frontality ≡ 1.0` 就是活证据）。

---

## 六、下一步（如果借它们）

| 序 | 动作 | 来源 | 成本 |
|---|---|---|---|
| 1 | 方案 D 的打分改成**球极 + 跟踪距离** | ① | ~30 行 |
| 2 | 把 `lock_miss` 换成 `credit_time` 语义 | ② | ~20 行 |
| 3 | 延迟拆成 `img→pred`、`pred→hit` 两段 | ③ | ~40 行 |
| 4 | `KalmanCV` 的 `q` 分轴且从配置读 | 他们的 yaml 化 | ~20 行 |

---

## 七、为什么我们之前「球极」失败了（更正）

你在 2026-11-19 就提出过"解算和预测是笛卡尔、指令是角度"，方向是对的
（`Ran_AutoFire` 的 `get_cost()` 正是这么做的）。但那次**其实没有实现**。

### 7.1 台账原文：那只是诊断

> **§⑭ 2026-11-19 00:58 球极分解 + 自转补偿（诊断，用户提出的方案）**
> | 文件 | 改动 |
> |---|---|
> | `lessons/lesson05_aiming.cpp` | **只加诊断** `[sph]`：球极分解 `az_g / el_g / r`，逐帧算 `az_r`、`yaw_r`… |
> **不改任何控制逻辑。**

所以严格说，球极**从未参与过关联、滤波或控制**，谈不上"实现失败"。

### 7.2 那次诊断为什么必然给出垃圾（4 条，都能指出）

| # | 原因 |
|---|---|
| 1 | **输入是滤波器输出，不是量测**：`[sph]` 拿的是 `g_aim_gimbal`，而当时滤波器本身就在乱转（\\|p\\| 跨 1.1~3.7 m）⇒ 等于"用滤波输出评估滤波器" |
| 2 | **奇点 + 钳位**：`az = atan2(y,x)`，当 aim 点跑到 r=3.5~8 m、或 `azim` 被 ±25° 钳位后再逐帧差分，得到 **±300°/s** 的假值 |
| 3 | **缺了最关键的"用跟踪距离替换实测距离"**：深度野值直接进角度 |
| 4 | **地基没打**：当时 **E1 没做**（图像与姿态差 100 ms），而 `az_self = az_r + yaw_r` 这个补偿
本质上就是在补这个时间错位 —— 用错的量去补，越补越乱 |

⇒ 于是"球极没用"这个印象，是**诊断设计错误**造成的，不是思路错误。

### 7.3 一个必须澄清的技术细节：我们现在的**像素距离已经是角度的代理**

```
像素距离 / 框宽  ≈  角距离 / 板块张角
```

因为 `w_px = f·W/z`、`θ = f·Δx/z`，两者同除一个 `z`。
**所以把关联从"像素 + 除以框宽"换成"球极 + 除以板张角"，数学上几乎等价**，
收益有限。

**真正缺的是另外两件事**：

| 缺的 | 在哪用 | 为什么重要 |
|---|---|---|
| **用跟踪距离替换实测距离** | 3D 位置比较：距离门、`drop`、整车中心 | PnP 深度 `dist×box_w` 变异系数只有 2.6%，框宽 73→49 px 深度 2.70→4.02 m |
| **编号罚分（1.1）而不是硬锁** | 选板 | 编号会抖（310 次换号里 142 次位置没动） |

### 7.4 所以现在的正确做法

1. **不要重写关联到球极**（收益≈0）；
2. 把 `get_cost` 的**距离替换**那一步借过来，用在
   `kDistJumpRatio` 的距离门、`drop` 的弹道距离、整车中心估计；
3. 编号从"硬锁"改成"罚分"，与位置项加权。
