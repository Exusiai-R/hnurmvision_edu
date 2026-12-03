#!/usr/bin/env bash
# P0 终端 A：启动 simulator，并打开 TRAINING_HIT_LOG（逐发 launch/impact）。
#
# 用法:
#   stepF/scripts/run_p0_simulator.sh [仓库路径] [STAMP]
# 默认仓库: /home/mm/RMStage2/HNU_RM_Vision
# 默认 STAMP: 当前时间
#
# 说明：本脚本只设置环境变量并 exec 仓库自带的 run_simulator.sh；
#       simulator 的 FlightTrace 会写 JSONL（无需改代码）。
set -euo pipefail
REPO="${1:-/home/mm/RMStage2/HNU_RM_Vision}"
STAMP="${2:-$(date +%Y%m%d_%H%M%S)}"
DIR="$REPO/simulation/outputs/hit_traces"
TRACE="$DIR/${STAMP}_hits.jsonl"

[[ -x "$REPO/scripts/run_simulator.sh" ]] || {
  echo "找不到可执行的 $REPO/scripts/run_simulator.sh" >&2
  exit 1
}
mkdir -p "$DIR"
echo "P0 simulator trace: $TRACE" >&2
echo "P0 stamp: $STAMP" >&2

TRAINING_HIT_LOG="$TRACE" exec "$REPO/scripts/run_simulator.sh"
