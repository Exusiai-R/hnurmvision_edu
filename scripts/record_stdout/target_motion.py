#!/usr/bin/env python3
"""输出靶车（target kind=1 平移靶）的运动数据：世界系中心 + 观测系视线角。

数据来源（权威）：simulator `src/training.rs::pose_at`
  - target kind=1：center=(targets_x, targets_y, lane_z)
  - z += translation_amplitude * sin(2π t / translation_period)
  - yaw 固定 π/2（不旋转）
参数来自 `simulation/simulator/config.toml`。

用法：
  python3 stepF/scripts/target_motion.py \
    --repo /home/mm/RMStage2/HNU_RM_Vision \
    --pred .../20261201_171118_pred_log.csv
"""
import argparse
import csv
import json
import math
import pathlib
import re
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_cfg(repo: pathlib.Path):
    txt = (repo / "simulation/simulator/config.toml").read_text()
    def num(key, default):
        m = re.search(rf"^\s*{re.escape(key)}\s*=\s*([-+0-9.eE]+)", txt, re.M)
        return float(m.group(1)) if m else default
    def vec(key, default):
        m = re.search(rf"^\s*{re.escape(key)}\s*=\s*\[([^\]]+)\]", txt, re.M)
        return np.array([float(x) for x in m.group(1).split(",")]) if m else np.array(default)
    return {
        "amp": num("translation_amplitude", 0.5),
        "period": num("translation_period", 4.0),
        "lane": num("lane_spacing", 2.0),
        "targets_x": num("targets_x", -8.0),
        "targets_y": num("targets_y", 0.0),
        "observer": vec("observer", [-11.0, 0.01, 0.0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/home/mm/RMStage2/HNU_RM_Vision")
    ap.add_argument("--pred", default="")
    ap.add_argument("--out", default="/home/mm/dsh/stepF/work")
    args = ap.parse_args()
    repo = pathlib.Path(args.repo)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    c = read_cfg(repo)
    A, T = c["amp"], c["period"]
    w = 2.0 * math.pi / T
    obs = c["observer"]

    # 世界系中心：kind=1 的 lane_z=(1-1)*lane=0
    t = np.arange(0.0, 2.0 * T + 1e-9, 0.005)
    z = c["lane"] * 0.0 + A * np.sin(w * t)
    x = np.full_like(t, c["targets_x"])
    y = np.full_like(t, c["targets_y"])
    vz = A * w * np.cos(w * t)
    az = -A * w * w * np.sin(w * t)
    vx = np.zeros_like(t); vy = np.zeros_like(t)
    ax = np.zeros_like(t); ay = np.zeros_like(t)

    center = out / "target_center_motion.csv"
    with center.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s", "x_m", "y_m", "z_m", "vx_mps", "vy_mps", "vz_mps", "ax_mps2", "ay_mps2", "az_mps2"])
        for row in zip(t, x, y, z, vx, vy, vz, ax, ay, az):
            wr.writerow([f"{v:.6f}" for v in row])

    # 观测系：observer -> target center；x 前向，z 横向
    rx = x - obs[0]
    ry = y - obs[1]
    rz = z - obs[2]
    yaw = np.degrees(np.arctan2(rz, rx))
    pitch = np.degrees(np.arctan2(ry, np.hypot(rx, rz)))
    dist = np.sqrt(rx * rx + ry * ry + rz * rz)
    yaw_r = np.unwrap(np.radians(yaw))
    wz = np.gradient(yaw_r, t)
    aw = np.gradient(wz, t)

    los = out / "target_los_motion.csv"
    with los.open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s", "yaw_deg", "pitch_deg", "dist_m", "yaw_rate_radps", "yaw_acc_radps2"])
        for row in zip(t, yaw, pitch, dist, wz, aw):
            wr.writerow([f"{v:.8f}" for v in row])

    summary = {
        "source": "simulator src/training.rs::pose_at, config.toml",
        "target": 1,
        "translation_amplitude_m": A,
        "translation_period_s": T,
        "center": {"x": c["targets_x"], "y": c["targets_y"], "z0": 0.0},
        "yaw_deg": 90.0,
        "peak_speed_mps": A * w,
        "rms_speed_mps": A * w / math.sqrt(2),
        "peak_accel_mps2": A * w * w,
        "rms_accel_mps2": A * w * w / math.sqrt(2),
        "los_amplitude_deg": math.degrees(math.atan2(A, abs(c["targets_x"] - obs[0]))),
        "los_peak_rate_degps": math.degrees(np.max(np.abs(wz))),
        "los_peak_acc_degps2": math.degrees(np.max(np.abs(aw))),
        "observer": obs.tolist(),
    }
    (out / "target_motion_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    # 可选：pred_log 的“被选装甲板真值”（云台系；只给原始位置，不硬算速度）
    observed_note = ""
    if args.pred:
        p = pathlib.Path(args.pred)
        rows = list(csv.DictReader(p.open()))
        if rows:
            op = out / "observed_armor_truth.csv"
            with op.open("w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["t_s", "tx_m", "ty_m", "tz_m", "label", "dist_m"])
                t0 = float(rows[0]["time_ms"])
                for r in rows:
                    wr.writerow([
                        f"{(float(r['time_ms']) - t0) / 1000.0:.6f}",
                        r["tx"], r["ty"], r["tz"], r.get("label", ""), r.get("dist_m", ""),
                    ])
            observed_note = (f"\n- 被选装甲板真值（云台系，原始位置）：`{op.name}`；"
                             "它不是世界系车心，也不在脚本里硬算速度（含云台运动/量化）。")

    # 图：世界系 z/v/a + 观测系视线
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(t, z, label="z center (m)")
    axes[0].plot(t, vz, label="vz (m/s)")
    axes[0].plot(t, az, label="az (m/s²)")
    axes[0].set_ylabel("world")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[0].grid(True, alpha=.3)
    axes[1].plot(t, yaw, color="tab:orange")
    axes[1].set_ylabel("LOS yaw (deg)")
    axes[1].grid(True, alpha=.3)
    axes[2].plot(t, np.degrees(wz), label="yaw rate (deg/s)", color="tab:green")
    axes[2].plot(t, np.degrees(aw), label="yaw acc (deg/s²)", color="tab:red")
    axes[2].set_ylabel("LOS rate/acc")
    axes[2].set_xlabel("t (s)")
    axes[2].legend(loc="upper right", ncol=2, fontsize=8)
    axes[2].grid(True, alpha=.3)
    fig.suptitle("Target kind=1 translation: A=%.2f m, T=%.1f s" % (A, T))
    fig.tight_layout()
    img = out / "target_motion.png"
    fig.savefig(img, dpi=150)
    plt.close(fig)

    md = out / "target_motion_summary.md"
    md.write_text(f"""# 靶车运动数据（target kind=1，平移靶）

- 来源：simulator `src/training.rs::pose_at`；参数 `config.toml`
- 世界系中心：`x={c['targets_x']:.3f} m`, `y={c['targets_y']:.3f} m`, `z={A:.3f}·sin(2πt/{T:.1f}) m`
- 车身 yaw：`90°` 固定（平移靶不旋转）
- 峰值速度：`{A*w:.3f} m/s`；RMS：`{A*w/math.sqrt(2):.3f} m/s`
- 峰值加速度：`{A*w*w:.3f} m/s²`；RMS：`{A*w*w/math.sqrt(2):.3f} m/s²`
- 观测系视线角振幅：`{summary['los_amplitude_deg']:.2f}°`
- 视线角速度峰值：`{summary['los_peak_rate_degps']:.2f}°/s`
- 视线角加速度峰值：`{summary['los_peak_acc_degps2']:.2f}°/s²`

文件：
- `target_center_motion.csv`：t, 世界系 xyz + 速度/加速度（0.005 s）
- `target_los_motion.csv`：t, 观测系 yaw/pitch/距离 + 视线角速度/角加速度
- `target_motion.png`：三联图（世界 z/v/a、视线角、视线角速度/加速度）{observed_note}
""")
    print(f"wrote: {center}\nwrote: {los}\nwrote: {out/'target_motion_summary.md'}\nwrote: {img}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
