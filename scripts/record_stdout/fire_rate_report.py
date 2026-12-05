#!/usr/bin/env python3
"""量实际火力频率：视觉请求数 vs simulator 真正 shots。

用法：
  python3 stepF/scripts/fire_rate_report.py \
    --stdout .../20261201_171118_stdout.csv \
    --score .../simulation/simulator/training_scores.json \
    --target 1
"""
import argparse
import csv
import json
import pathlib
import re
import statistics


def pred_duration(stdout: pathlib.Path):
    pred = stdout.with_name(stdout.name.replace("_stdout.csv", "_pred_log.csv"))
    if not pred.exists():
        return None, None
    rows = list(csv.DictReader(pred.open()))
    if len(rows) < 2:
        return None, None
    t0 = float(rows[0]["time_ms"])
    t1 = float(rows[-1]["time_ms"])
    dur = (t1 - t0) / 1000.0
    return dur, len(rows) / dur if dur > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stdout", required=True)
    ap.add_argument("--score", default="/home/mm/RMStage2/HNU_RM_Vision/simulation/simulator/training_scores.json")
    ap.add_argument("--target", type=int, default=1)
    args = ap.parse_args()
    stdout = pathlib.Path(args.stdout)
    lines = stdout.read_text(errors="ignore").splitlines()
    req = sum("target_state -> 2" in l for l in lines)
    aim = sum("[aim]" in l for l in lines)
    dur, fps = pred_duration(stdout)
    print(f"# {stdout.name}")
    print(f"- [Write] target_state=2 行数: {req}（held FIRE 时只记状态变化，不能当请求数）")
    print(f"- [aim] 行数: {aim}")
    if aim and req < 0.5 * aim:
        print("- 注意：这是 held FIRE（fire_test_hz 高），[Write] 只记 2 的跳变；"
              "请用 simulator 的 shots/test_seconds 判实发频率")
    if dur:
        print(f"- pred 时长: {dur:.3f} s；控制帧率: {fps:.1f} fps")
        if not (aim and req < 0.5 * aim):
            print(f"- 请求频率: {req / dur:.2f} Hz")
        # 10 Hz 逻辑门 + 帧量化：第一个 >=100ms 的帧是 ceil(fps/10) 帧
        step = int(-(-fps // 10))  # ceil
        print(f"- 10 Hz 门在 {fps:.1f} fps 下的量化上限: {fps / step:.2f} Hz"
              f"（每 {step} 帧一次；{step}/{fps:.1f} = {step/fps*1000:.1f} ms）")
    score = json.loads(pathlib.Path(args.score).read_text())
    t = next((x for x in score.get("targets", []) if x.get("target") == args.target), None)
    if t:
        sec = t.get("test_seconds", 0.0)
        shots = t.get("shots", 0)
        print(f"- simulator target={args.target}: shots={shots}, hits={t.get('hits')}, "
              f"seconds={sec:.2f}, 实发频率={shots / sec:.2f} Hz, "
              f"accuracy={t.get('accuracy_percent'):.1f}%, dps={t.get('dps'):.2f}")
        rate = shots / sec if sec > 0 else 0.0
        need = 80.0 / (rate * 10.0) if rate > 0 else 1.0
        print(f"- dps80 要求：10 Hz 时 accuracy≥80%；按当前 {rate:.2f} Hz，"
              f"accuracy 需 ≥{need:.0%}（当前 {t.get('accuracy_percent'):.1f}%）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
