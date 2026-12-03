#!/usr/bin/env python3
"""统计 track.jsonl 的 p1_reject_reason。

用法:
  python3 p1_reject_report.py --trace <trace_dir>
  python3 p1_reject_report.py --trace <trace_dir> \
    --pred-log <pred_log.csv> \
    --target-map "0:10,16,17;1:14,12,13,15;2:18,19,20,21"
"""
from __future__ import annotations

import argparse
import bisect
import collections
import csv
import json
import statistics
from pathlib import Path


def load_track(path: Path):
    out = []
    with path.open(errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if o.get("stage") == "track" or "p1_reject_reason" in o:
                out.append(o)
    return sorted(out, key=lambda o: o.get("frame", 0))


def load_pred(path: Path):
    rows = []
    with path.open(errors="ignore") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((int(r["time_ms"]), r))
            except (ValueError, KeyError):
                pass
    rows.sort(key=lambda x: x[0])
    return rows, [x[0] for x in rows]


def nearest(rows, ts, t):
    i = bisect.bisect_left(ts, t)
    best = None
    for j in (i - 1, i, i + 1):
        if 0 <= j < len(rows):
            dt = abs(rows[j][0] - t)
            if best is None or dt < best[0]:
                best = (dt, rows[j][1])
    return best


def parse_map(s: str):
    m = {}
    for part in s.split(";"):
        if not part.strip():
            continue
        k, v = part.split(":", 1)
        m[k.strip()] = {int(x) for x in v.split(",") if x.strip()}
    return m


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, help="trace 目录（含 track.jsonl）")
    ap.add_argument("--pred-log", default=None)
    ap.add_argument("--target-map", default="", help='如 "0:10,16,17;1:14,12,13,15;2:18,19,20,21"')
    args = ap.parse_args()

    track = load_track(Path(args.trace) / "track.jsonl")
    if not track:
        raise SystemExit("no track records")
    print(f"track rows: {len(track)}")
    tf = [o.get("frame") for o in track if isinstance(o.get("frame"), int)]
    if tf:
        print(f"frame range: {min(tf)} .. {max(tf)}")

    reasons = collections.Counter(o.get("p1_reject_reason", "missing") for o in track)
    print("\n## reason counts")
    print("| reason | n | % |")
    print("|---|---:|---:|")
    for k, v in reasons.most_common():
        print(f"| {k} | {v} | {pct(v, len(track)):.1f}% |")

    applied = sum(int(o.get("p1_applied", 0)) for o in track)
    healthy = sum(int(o.get("vehicle_healthy", 0)) for o in track)
    update = sum(int(o.get("p1_last_update_ok", 0)) for o in track)
    print("\n## overall")
    print(f"applied={applied} ({pct(applied,len(track)):.1f}%)  "
          f"healthy={healthy} ({pct(healthy,len(track)):.1f}%)  "
          f"update_ok={update} ({pct(update,len(track)):.1f}%)")

    # value stats for rejects
    print("\n## reject_value by reason")
    print("| reason | n | p50 | p90 | max |")
    print("|---|---:|---:|---:|---:|")
    vals = collections.defaultdict(list)
    for o in track:
        r = o.get("p1_reject_reason", "missing")
        v = o.get("p1_reject_value")
        if isinstance(v, (int, float)):
            vals[r].append(float(v))
    for r, a in sorted(vals.items(), key=lambda kv: -len(kv[1])):
        a = sorted(a)
        n = len(a)
        print(f"| {r} | {n} | {statistics.median(a):.3f} | {a[int(.9*n)-1]:.3f} | {max(a):.3f} |")

    # target mapping
    if args.pred_log:
        rows, ts = load_pred(Path(args.pred_log))
        tmap = parse_map(args.target_map) if args.target_map else {}
        by = collections.defaultdict(collections.Counter)
        for o in track:
            f = o.get("frame")
            if not isinstance(f, int):
                continue
            b = nearest(rows, ts, f)
            if not b or b[0] > 20:
                continue
            target = "unknown"
            for name, labels in tmap.items():
                try:
                    if int(b[1].get("label", -1)) in labels:
                        target = name
                        break
                except (TypeError, ValueError):
                    pass
            by[target][o.get("p1_reject_reason", "missing")] += 1
        print("\n## by target")
        print("| target | track n | reason top | applied% | healthy% |")
        print("|---|---:|---|---:|---:|")
        for target in sorted(by):
            c = by[target]
            total = sum(c.values())
            applied_t = 0
            healthy_t = 0
            # second pass for applied/healthy
            for o in track:
                f = o.get("frame")
                if not isinstance(f, int):
                    continue
                b = nearest(rows, ts, f)
                if not b or b[0] > 20:
                    continue
                lab = None
                try:
                    lab = int(b[1].get("label", -1))
                except (TypeError, ValueError):
                    continue
                this = "unknown"
                for name, labels in tmap.items():
                    if lab in labels:
                        this = name
                        break
                if this == target:
                    applied_t += int(o.get("p1_applied", 0))
                    healthy_t += int(o.get("vehicle_healthy", 0))
            top = ", ".join(f"{k}:{v}" for k, v in c.most_common(3))
            print(f"| {target} | {total} | {top} | {pct(applied_t,total):.1f}% | {pct(healthy_t,total):.1f}% |")

    # time bins
    print("\n## reason by 10 s")
    bins = collections.defaultdict(collections.Counter)
    for o in track:
        f = o.get("frame")
        if isinstance(f, int):
            bins[int(f // 10000) * 10][o.get("p1_reject_reason", "missing")] += 1
    for k in sorted(bins):
        c = bins[k]
        print(f"{k:>6}s  " + "  ".join(f"{name}:{n}" for name, n in c.most_common(4)))


if __name__ == "__main__":
    main()
