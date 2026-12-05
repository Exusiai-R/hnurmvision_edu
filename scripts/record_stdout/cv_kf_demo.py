#!/usr/bin/env python3
"""CV-KF 的 2D 可视化演示（Python 复刻，不是 C++ 运行结果）。

状态 x=[px,py,vx,vy]，F/Q/H/K 与 include/kalman_cv.hpp 一致；
参数量级取 l4 的 kQAccel=0.30 m/s²、量测噪声 5/15 cm。
"""
import math
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def main():
    rng = np.random.default_rng(7)
    dt = 0.02
    T = 6.0
    steps = int(T / dt)
    q = 0.30 * 0.30
    R = np.diag([0.05 ** 2, 0.15 ** 2])  # 横向小、深度大

    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    Q = np.zeros((4, 4))
    Q[:2, :2] = np.eye(2) * q * dt ** 3 / 3
    Q[:2, 2:] = np.eye(2) * q * dt ** 2 / 2
    Q[2:, :2] = np.eye(2) * q * dt ** 2 / 2
    Q[2:, 2:] = np.eye(2) * q * dt
    H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1.0

    true_v = np.array([0.80, 0.30])
    true_p = lambda t: np.array([0.80 * t, 0.30 * t])

    z0 = true_p(0.0) + rng.multivariate_normal(np.zeros(2), R)
    x = np.array([z0[0], z0[1], 0.0, 0.0])
    P = np.zeros((4, 4))
    P[:2, :2] = R
    P[2:, 2:] = np.eye(2) * 25.0

    ts, est, meas, true, sig = [], [], [], [], []
    for k in range(steps + 1):
        t = k * dt
        true_pk = true_p(t)
        z = true_pk + rng.multivariate_normal(np.zeros(2), R)
        if k:
            x = F @ x
            P = F @ P @ F.T + Q
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ (z - H @ x)
        P = (np.eye(4) - K @ H) @ P
        P = 0.5 * (P + P.T)
        ts.append(t); est.append(x.copy()); meas.append(z); true.append(true_pk)
        sig.append(np.sqrt(np.diag(P[:2, :2])))
    ts = np.array(ts); est = np.array(est); meas = np.array(meas); true = np.array(true); sig = np.array(sig)

    out = pathlib.Path("/home/mm/dsh/stepF/work")
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.plot(true[:, 0], true[:, 1], "k--", lw=1.2, label="true CV")
    ax.scatter(meas[:, 0], meas[:, 1], s=6, alpha=.25, label="PnP measurement")
    ax.plot(est[:, 0], est[:, 1], color="tab:red", lw=2, label="CV-KF estimate")
    for t0 in (1.0, 3.0, 5.0):
        i = int(t0 / dt)
        P2 = np.array([[sig[i, 0] ** 2, 0], [0, sig[i, 1] ** 2]])
        # 这里只画轴向 2σ 椭圆；真实 P 的非对角项在稳态很小
        ax.add_patch(Ellipse(est[i, :2], 2 * sig[i, 0], 2 * sig[i, 1],
                             angle=0, fill=False, color="tab:blue", lw=1.2))
        ax.text(est[i, 0], est[i, 1] + .18, f"{t0:.0f}s", color="tab:blue", fontsize=8)
    ax.set_aspect("equal"); ax.grid(alpha=.3)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("CV-KF: trajectory / 2σ position ellipses")
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    ax.plot(ts, true[:, 0], "k--", lw=1, label="true px")
    ax.plot(ts, est[:, 0], color="tab:red", lw=1.8, label="KF px")
    ax.fill_between(ts, est[:, 0] - 2 * sig[:, 0], est[:, 0] + 2 * sig[:, 0], color="tab:red", alpha=.15, label="KF ±2σ")
    ax.plot(ts, est[:, 2], color="tab:green", lw=1.4, label="KF vx")
    ax.axhline(true_v[0], color="tab:green", ls=":", lw=1)
    ax.set_xlabel("t (s)"); ax.set_ylabel("x (m) / vx (m/s)")
    ax.set_title("position ±2σ and velocity")
    ax.grid(alpha=.3); ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    img = out / "cv_kf_demo.png"
    fig.savefig(img, dpi=150)
    plt.close(fig)

    print(f"wrote {img}")
    print(f"final p=({est[-1,0]:.3f},{est[-1,1]:.3f})  v=({est[-1,2]:.3f},{est[-1,3]:.3f})  "
          f"pos_sigma=({sig[-1,0]:.4f},{sig[-1,1]:.4f})")


if __name__ == "__main__":
    main()
