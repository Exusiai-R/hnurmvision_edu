#!/usr/bin/env python3
"""从 simulator 的 [truth] marker 检查 P1 的 vehicle_radius。

vehicle_radius 的定义：车心 -> 装甲板中心的水平距离（P1 假设 4 板共圆）。
用法:
  python3 check_vehicle_radius.py --stdout <stdout.log>
  python3 check_vehicle_radius.py --stdout <stdout.log> --ids 10,11,12,13
  python3 check_vehicle_radius.py --stdout <stdout.log> --target-radius 0.20
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path

LINE = re.compile(
    r"\[truth\]\s+id=\s*(\d+)\s+d=\s*([\d.]+)\s+\(\s*([+-][\d.]+),\s*([+-][\d.]+),\s*([+-][\d.]+)\)"
)


def parse(path: Path):
    pts = []
    for line in path.read_text(errors="ignore").splitlines():
        m = LINE.search(line)
        if m:
            pts.append((int(m.group(1)), float(m.group(2)),
                        (float(m.group(3)), float(m.group(4)), float(m.group(5)))))
    return pts


def parse_glb(path: Path):
    """从 vehicle.glb 的 ARMOR_ROOT 节点直接读装甲板中心三维坐标。"""
    b = path.read_bytes()
    magic, ver, total = struct.unpack_from("<III", b, 0)
    if magic != 0x46546C67:
        raise ValueError("not a GLB")
    off = 12
    js = None
    while off < len(b):
        clen, ctype = struct.unpack_from("<II", b, off)
        off += 8
        chunk = b[off:off + clen]
        off += clen
        if ctype == 0x4E4F534A:
            js = json.loads(chunk.decode("utf-8").rstrip("\x00 "))
            break
    if js is None:
        raise ValueError("no JSON chunk")
    pts = []
    for i, n in enumerate(js.get("nodes", [])):
        name = n.get("name", "")
        if name.endswith("ARMOR_ROOT") and n.get("translation"):
            t = n["translation"]
            pts.append((i, 0.0, (float(t[0]), float(t[1]), float(t[2]))))
    return pts


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def report(name, pts, target_radius):
    if len(pts) != 4:
        print(f"{name}: 需要4块板，实际 {len(pts)}")
        return
    c = tuple(sum(p[i] for _, _, p in pts) / 4.0 for i in range(3))
    # P1 用水平半径（车心 -> 板中心，忽略高度差）；同时打印 3D 备用。
    radii = [math.hypot(p[0] - c[0], p[2] - c[2]) for _, _, p in pts]
    radii3 = [dist(p, c) for _, _, p in pts]
    print(f"\n{name}")
    print("  ids:", ",".join(str(i) for i, _, _ in pts))
    print("  center=(%+.4f,%+.4f,%+.4f)" % c)
    for (i, _, p), r, r3 in zip(pts, radii, radii3):
        print(f"  id={i:2d} p=({p[0]:+.4f},{p[1]:+.4f},{p[2]:+.4f})  r_xz={r:.4f}  r_3d={r3:.4f} m")
    mean = sum(radii) / 4
    print(f"  radius_xz: mean={mean:.4f}  min={min(radii):.4f}  max={max(radii):.4f}  spread={max(radii)-min(radii):.4f} m")
    print(f"  radius_3d: mean={sum(radii3)/4:.4f} m")
    if target_radius is not None:
        print(f"  config vehicle_radius={target_radius:.4f}  diff={mean-target_radius:+.4f} m ({(mean/target_radius-1)*100:+.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--stdout", help="simulator stdout 日志（[truth] marker）")
    src.add_argument("--glb", help="vehicle.glb（直接读 ARMOR_ROOT）")
    ap.add_argument("--ids", default="", help="指定4个 marker id，逗号分隔")
    ap.add_argument("--target-radius", type=float, default=None, help="当前配置，如0.20")
    args = ap.parse_args()
    if args.glb:
        pts = parse_glb(Path(args.glb))
        print(f"parse {len(pts)} ARMOR_ROOT nodes from {args.glb}")
    else:
        pts = parse(Path(args.stdout))
        print(f"parse {len(pts)} marker points from {args.stdout}")
    if not pts:
        print("未找到 [truth] id= ... (x,y,z) 行")
        return 1
    if args.ids:
        want = {int(x) for x in args.ids.split(",") if x.strip()}
        sel = [p for p in pts if p[0] in want]
        report("selected ids", sel, args.target_radius)
        return 0

    # 自动按 0.8 m 邻域聚成板组；每组4块
    remaining = pts[:]
    groups = []
    while remaining:
        seed = remaining.pop(0)
        g = [seed]
        keep = []
        for p in remaining:
            if dist(p[2], seed[2]) < 0.8:
                g.append(p)
            else:
                keep.append(p)
        remaining = keep
        if len(g) == 4:
            groups.append(g)
    print(f"auto clusters of 4: {len(groups)}")
    for i, g in enumerate(groups):
        # 按 id 排序，便于对照
        report(f"cluster {i}", sorted(g, key=lambda x: x[0]), args.target_radius)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
