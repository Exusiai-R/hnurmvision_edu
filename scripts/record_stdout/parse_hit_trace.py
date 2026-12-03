#!/usr/bin/env python3
"""P0：解析 simulator 的 TRAINING_HIT_LOG（JSONL），给逐发 launch/impact 统计。

仿真器不需要改代码：启动时设置
  TRAINING_HIT_LOG=/path/to/xxx_hits.jsonl ./scripts/run_simulator.sh
FlightTrace 会写：
  {"event":"launch","shot_id":..,"t":..,"selected":..}
  {"event":"segment",...}   # 每帧弹道，忽略
  {"event":"impact","shot_id":..,"t":..,"kind":"Armor"|...,"target":1,...}
  {"event":"profile"/"diagnostics",...}

用法：
  python3 stepF/scripts/parse_hit_trace.py --trace <hits.jsonl> \
    --score simulation/simulator/training_scores.json --target 1
"""
import argparse
import csv
import json
import pathlib
import sys
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--score", default="/home/mm/RMStage2/HNU_RM_Vision/simulation/simulator/training_scores.json")
    ap.add_argument("--target", type=int, default=1)
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    launches = {}
    impacts = {}
    counts = Counter()
    with pathlib.Path(args.trace).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = e.get("event")
            if ev == "launch":
                counts["launch_events"] += 1
                launches[e.get("shot_id")] = e
            elif ev == "impact":
                if e.get("shadow"):
                    counts["shadow_impacts"] += 1
                    continue
                counts["impact_events"] += 1
                impacts[e.get("shot_id")] = e
                counts[f"kind_{e.get('kind')}"] += 1
            elif ev == "segment":
                counts["segments"] += 1

    rows = []
    for sid, imp in impacts.items():
        launch = launches.get(sid, {})
        t0 = launch.get("t")
        t1 = imp.get("t")
        flight = (t1 - t0) if isinstance(t0, (int, float)) and isinstance(t1, (int, float)) else None
        rows.append({
            "shot_id": sid,
            "launch_t": t0,
            "impact_t": t1,
            "flight_s": flight,
            "kind": imp.get("kind"),
            "target": imp.get("target"),
            "local": imp.get("local"),
        })
    rows.sort(key=lambda r: (r["launch_t"] if r["launch_t"] is not None else 1e18))

    print(f"# {args.trace}")
    print(f"- launch 事件: {len(launches)}；impact 事件: {len(impacts)}；"
          f"shadow impact: {counts['shadow_impacts']}；segment: {counts['segments']}")
    print(f"- impact kind: {dict((k[5:], v) for k, v in counts.items() if k.startswith('kind_'))}")
    hits = [r for r in rows if r["kind"] == "Armor" and r["target"] == args.target]
    other = [r for r in rows if r["kind"] == "Armor" and r["target"] != args.target]
    print(f"- target={args.target}: armor hits={len(hits)}；其他靶 armor={len(other)}；"
          f"未 resolved impact={len(launches) - len(impacts)}")
    if rows:
        flights = [r["flight_s"] for r in rows if r["flight_s"] is not None]
        if flights:
            print(f"- 飞行时间: median={sorted(flights)[len(flights)//2]:.3f}s "
                  f"min={min(flights):.3f} max={max(flights):.3f}")

    score_path = pathlib.Path(args.score)
    if score_path.exists():
        score = json.loads(score_path.read_text())
        t = next((x for x in score.get("targets", []) if x.get("target") == args.target), None)
        if t:
            print(f"- score target={args.target}: shots={t.get('shots')} hits={t.get('hits')} "
                  f"accuracy={t.get('accuracy_percent'):.1f}% dps={t.get('dps'):.2f} "
                  f"seconds={t.get('test_seconds'):.2f}")
            if t.get("shots"):
                print(f"- 逐发 impact 命中率（以 score shots 为分母）: "
                      f"{100.0 * len(hits) / t['shots']:.1f}%")

    if args.csv:
        out = pathlib.Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["shot_id", "launch_t", "impact_t", "flight_s", "kind", "target", "local"])
            w.writeheader()
            w.writerows(rows)
        print(f"- 逐发 CSV: {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
