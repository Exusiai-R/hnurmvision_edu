#!/usr/bin/env bash
# 在仿真仓库里跑一次训练，并把完整 stdout/stderr 落到 history/。
# 用法:
#   ./run_sim_logged.sh [run_training 参数...]
#   REPO_ROOT=/path/to/repo ./run_sim_logged.sh [参数...]
#   LOG_QUIET=1 ./run_sim_logged.sh        # 不在终端刷屏，只落文件
#   LOG_MAX_MB=256 ./run_sim_logged.sh     # 单文件分片上限（0=不分片）
set -euo pipefail
REPO="${REPO_ROOT:-/home/mm/RMStage2/HNU_RM_Vision}"
LOGGER="${LOG_STDOUT_PY:-/home/mm/dsh/stepF/scripts/log_stdout.py}"
HIST="$REPO/simulation/outputs/history"
STAMP="$(date +%Y%m%d_%H%M%S)"

[[ -x "$REPO/scripts/run_and_save.sh" ]] || {
  echo "缺少 $REPO/scripts/run_and_save.sh" >&2
  exit 1
}
[[ -f "$LOGGER" ]] || { echo "缺少 $LOGGER" >&2; exit 1; }
mkdir -p "$HIST"

ARGS=("--out-dir" "$HIST" "--name" "${STAMP}_stdout" "--tag" "run_sim_logged")
[[ "${LOG_QUIET:-0}" == "1" ]] && ARGS+=("--quiet")
[[ -n "${LOG_MAX_MB:-}" ]] && ARGS+=("--max-mb" "$LOG_MAX_MB")

exec python3 "$LOGGER" "${ARGS[@]}" -- "$REPO/scripts/run_and_save.sh" "$@"
