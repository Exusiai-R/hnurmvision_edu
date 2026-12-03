#!/usr/bin/env python3
"""读取 PIPELINE_TRACE_DIR 下的 *.jsonl，按 frame 合并/查看/对比。

用法:
  python3 trace_report.py --dir /tmp/trace                 # 汇总
  python3 trace_report.py --dir /tmp/trace --frame 12345   # 看单帧所有 stage
  python3 trace_report.py --dir /tmp/trace --sample 5       # 前5个 frame
  python3 trace_report.py --dir /tmp/trace --compare /tmp/trace_old
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

STAGES = ["observe", "select", "track", "predict", "control", "fire"]
KEY_FIELDS = {
    "observe": ["p_world", "p_cam", "reproj_px", "cov_diag", "class_id"],
    "select": ["selected_idx", "class_id", "same_frames", "phase"],
    "track": ["position", "velocity", "vehicle_center", "vehicle_yaw_deg", "vehicle_radius",
              "vehicle_healthy", "p1_applied", "p1_last_update_ok", "p1_reject_count",
              "p1_reject_reason", "p1_reject_value",
              "cv_position", "cv_velocity", "ekf_position", "motion"],
    "predict": ["p_pred_world", "p_world", "T", "kf_pitch_d", "kf_pitch_c"],
    "control": ["baz", "bel", "v_norm", "kf_pitch_c"],
    "fire": ["cmd_yaw_deg", "cmd_pitch_deg", "shoot", "dir_ok", "pitch_ok", "conf_ok"],
}


def load(dir_path: Path):
    recs: dict[int, dict[str, dict]] = defaultdict(dict)
    counts = Counter()
    bad = 0
    for path in sorted(dir_path.glob("*.jsonl")):
        stage = path.stem
        for line in path.read_text(errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            frame = obj.get("frame")
            if frame is None:
                continue
            st = obj.get("stage", stage)
            recs[int(frame)][st] = obj
            counts[st] += 1
    return recs, counts, bad


def fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    if isinstance(v, list):
        return "[" + ",".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in v) + "]"
    return str(v)


def print_frame(frame: int, stages: dict[str, dict]):
    print(f"\nframe={frame}")
    for stage in STAGES:
        obj = stages.get(stage)
        if not obj:
            print(f"  {stage:8s} <missing>")
            continue
        fields = KEY_FIELDS.get(stage, [])
        parts = [f"{k}={fmt(obj[k])}" for k in fields if k in obj]
        # 兼容旧 trace：没有 KEY_FIELDS 的字段时打印所有非元数据
        if not parts:
            parts = [f"{k}={fmt(v)}" for k, v in obj.items()
                     if k not in ("frame", "t", "stage")]
        print(f"  {stage:8s} t={obj.get('t', float('nan')):.3f}  " + "  ".join(parts))


def flatten(v):
    if isinstance(v, list):
        return tuple(v)
    return v


def compare(a: dict[int, dict], b: dict[int, dict]):
    common = sorted(set(a) & set(b))
    print(f"\ncompare common frames: {len(common)}")
    for stage in STAGES:
        fields = KEY_FIELDS.get(stage, [])
        for f in fields:
            diffs = []
            missing = 0
            for fr in common:
                ra, rb = a[fr].get(stage), b[fr].get(stage)
                if not ra or not rb or f not in ra or f not in rb:
                    missing += 1
                    continue
                va, vb = flatten(ra[f]), flatten(rb[f])
                if isinstance(va, tuple) and isinstance(vb, tuple) and len(va) == len(vb):
                    for x, y in zip(va, vb):
                        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                            diffs.append(abs(x - y))
                elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    diffs.append(abs(va - vb))
                else:
                    if va != vb:
                        diffs.append(float("inf"))
            if diffs:
                fin = [d for d in diffs if math.isfinite(d)]
                maxd = max(fin) if fin else float("nan")
                meand = sum(fin) / len(fin) if fin else float("nan")
                print(f"  {stage:8s}.{f:15s} n={len(diffs):5d} mean={meand:.6g} max={maxd:.6g} missing={missing}")
            elif missing:
                print(f"  {stage:8s}.{f:15s} missing={missing}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--frame", type=int, default=None)
    ap.add_argument("--sample", type=int, default=0, help="打印前 N 个 frame")
    ap.add_argument("--compare", default=None, help="另一个 trace 目录")
    args = ap.parse_args()

    d = Path(args.dir)
    if not d.is_dir():
        raise SystemExit(f"not a directory: {d}")
    recs, counts, bad = load(d)
    print(f"dir={d}")
    print(f"files={len(list(d.glob('*.jsonl')))}, frames={len(recs)}, bad_json={bad}")
    print("stage counts:", dict(counts))
    if recs:
        fs = sorted(recs)
        print(f"frame range: {fs[0]} .. {fs[-1]}")

    if args.frame is not None:
        if args.frame not in recs:
            # 最近帧
            near = min(recs, key=lambda f: abs(f - args.frame))
            print(f"frame {args.frame} not found, nearest={near}")
            print_frame(near, recs[near])
        else:
            print_frame(args.frame, recs[args.frame])

    if args.sample > 0:
        for fr in sorted(recs)[:args.sample]:
            print_frame(fr, recs[fr])

    if args.compare:
        other = Path(args.compare)
        recs2, counts2, bad2 = load(other)
        print(f"\nother dir={other}, frames={len(recs2)}, bad_json={bad2}")
        compare(recs, recs2)


if __name__ == "__main__":
    main()
