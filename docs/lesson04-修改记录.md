# lesson04 修改记录（2026-11-16 21:00 → 2026-11-17 17:00）

> 统计口径：本地时间（UTC+8）。数据来源 = `git log` / `git show` + 工作副本对比。
> **结论：共 4 次修改**（2 次提交 + 2 轮未提交的会话改动）。

---

## 总表

| # | 时间 | 来源 | 规模 | 一句话 |
|---:|---|---|---|---|
| 1 | 11-16 21:14 | 提交 `e9fae77` | +23 / −22 | 预测提前量改运行时变量；去掉 90° 偏置 hack；新增"云台系目标"发布 |
| 2 | 11-17 02:56 | 提交 `0426bdc` | +73 / −23 | 世界系改 4 模式；新增 p_cam 拟合速度；**`kQAccel` 0.30→0.60、`kCornerNoisePx` 3.0→5.0** |
| 3 | 11-17 白天 | 会话（未提交） | +200 左右 | **新增三态判别 + 静止时 CV 接管 + `degrade()` 清 `selected_idx`** |
| 4 | 11-17 16:56 | 会话（未提交） | 4 处 | **复原 `kQAccel`/`kCornerNoisePx`/`kEnableSpinEkf`，ω 来源改回 CTRV** |

---

## 第 1 次 · 11-16 21:14 · 提交 `e9fae77`

> 提交信息：「此前版本由于云台角度配置存在问题，无法瞄准，进行了修复」

### 改动

| 变动 | 之前 | 之后 |
|---|---|---|
| 预测提前量 | `constexpr kPredLeadS{0.250}` | `training::g_pred_lead_s`（默认 0.25，`n` 键可切） |
| 世界系偏置 | `gimbal_yaw_offset()` 函数，默认 **+90°**，可读环境变量 | 删除函数，改用 `training::g_gimbal_yaw_offset`（默认 0） |
| 输出到 lesson05 | 无 | 新增 `g_target_gimbal` / `g_target_gimbal_vel` / `g_target_gimbal_valid`（云台系位置与速度） |

### 影响

- **删掉 +90° 是重大变化**：之前靠这个偏置把世界系"摆正"，删掉后世界系整体差了约 90°
  （现在 `[calib]` 里 `yaw_w` 常在 +58°~+89°，而 `yaw_g` 在 0° 附近）。
- 瞄准链路改为"云台系位置 + 角度增量"，因此**不再依赖世界系**，90° 偏差不影响打靶，
  只影响日志与旋转模型外推。

---

## 第 2 次 · 11-17 02:56 · 提交 `0426bdc`

> 提交信息：「修复模块间通讯时世界系 ↔ 云台系转换；修复噪声导致云台左右旋转；但仍存在正反馈…计划双档限速」

### 改动

| 变动 | 之前 | 之后 |
|---|---|---|
| **`kQAccel`** | **0.30** | **0.60** ❌ |
| **`kCornerNoisePx`** | **3.0** | **5.0** ❌ |
| `r_gimbal_to_world()` | 只有 `R·Rz(偏置)` | 4 种模式（`k` 键切换：`R` / `Rᵀ` / `Rz(±90°)R`），默认 `Rᵀ` |
| 相机标定发布 | 无 | 新增 `g_camera_to_gimbal`、`g_target_cam`、`g_target_cam_valid` |
| p_cam 速度 | 无 | 新增 6 帧线性拟合 `g_target_cam_vel` |
| 追踪输出位置 | `R_g2wᵀ·state.position` | `R_c2g·p_cam + 平移`（直接来自 PnP） |
| 删掉文件头注释块 | `/* lesson4 实现 参考同济… */` | 删除 |

### 影响

- **两个参数的改动直接损伤平移靶**（见 `平移靶预测失效-根因与复原.md`）：
  - `kQAccel` 翻倍 → 过程噪声过大，250 ms 外推过冲；
  - `kCornerNoisePx` 放大 → 滤波器更信模型、响应更滞后。
- `g_target_cam_vel` 后来发现被**云台自转污染**，已弃用（改用世界系速度）。
- 4 模式世界系换算让 `[calib]` 的 `std` 可以对比着挑，但没解决 90° 本身。

---

## 第 3 次 · 11-17 白天 · 会话改动（未提交）

### 改动

| 变动 | 内容 |
|---|---|
| 整车运动状态判别 | 新增 `kStaticSpeed{0.15}`、`kSpinOmegaDetect{1.0}`、`kMotionVotes{8}`；按 \|v\| / \|ω\| 判 静止/平移/自旋，连续 8 帧一致才切换 |
| 静止时 CV 接管 | `motion == kStatic` 时用 `KalmanCV` 的输出覆盖 `state.position/velocity` |
| 广播状态 | `training::g_motion`（0/1/2）→ lesson05 选限速档位 |
| `degrade()` | 新增 `state.selected_idx = -1`（否则日志会把任意一块标成"选中"） |

### 影响

- 引入 `g_motion` 后，lesson05 的偏航限速分档、俯仰冻结才有时机。
- **但这一步用了 `spin_ekf.omega()` 作为自旋判据**，而当时 `kEnableSpinEkf = true`，
  导致平移靶被判成"自旋"（见第 4 次）。

---

## 第 4 次 · 11-17 16:56 · 会话改动（未提交）

### 改动

| 位置 | 之前 | 之后 |
|---|---|---|
| `kQAccel` | 0.60 | **0.30** |
| `kCornerNoisePx` | 5.0 | **3.0** |
| `kEnableSpinEkf` | true | **false** |
| 运动判别的 ω | `spin_ekf.omega()`（不可信） | **`state.spin_rate`（CTRV）** |

### 依据

好版本 `16296c8d` 的三个参数就是 `0.30 / 3.0 / false`，
且它的注释写着"旋转 EKF 实测比 CTRV 差，关闭"（87~177 mm vs 672~845 mm）。

---

## 一句话总结

- **主因**：`kEnableSpinEkf` 在 **11-16 18:50 的 `9e6fd6b`**（不在本窗口内）被打开；
- **恶化因素**：11-17 02:56 的 `0426bdc` 把 `kQAccel`/`kCornerNoisePx` 调大；
- 第 4 次已全部复原。

> 详细归因见 `平移靶预测失效-根因与复原.md` 第二节的更正说明。

---

## 附：如何自己核对

```bash
cd ~/RMStage2/HNU_RM_Vision

# 窗口内的提交
git log --since="2026-11-16 21:00" --date=format:'%m-%d %H:%M' \
        --pretty=format:"%h %ad %s" -- lessons/lesson04_tracking.cpp

# 某次提交到底改了什么
git show e9fae77 -- lessons/lesson04_tracking.cpp
git show 0426bdc -- lessons/lesson04_tracking.cpp

# 与好版本比
REF=/home/mm/dsh/reference/good-16296c8d \
REPO=~/RMStage2/HNU_RM_Vision \
bash /home/mm/dsh/week4/tools/diff_good.sh lesson04
```

---

## 不足

| # | 不足 |
|---|---|
| 1 | 第 3、4 次是**未提交**的会话改动，时间只能给到"白天/16:56"（文件 mtime），无 git 记录 |
| 2 | 第 3 次的"+200 行左右"是估算（三态判别 ~50 行 + 其他），未逐行计数 |
| 3 | 只统计了 `lesson04_tracking.cpp`；`tracking_state.hpp`、`ekf_ctrv.hpp` 也同期改过 |
| 4 | 11-16 21:00 之前的改动（`3d3288a` 19:51、`9e6fd6b` 18:50）不在窗口内，未列出 |
