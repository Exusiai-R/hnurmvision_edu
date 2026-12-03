# stdout 完整记录脚本

解决：终端行数/滚屏限制导致 `stdout` 开头丢失；程序崩溃时尾部也可能丢。

## 文件

| 文件 | 作用 |
|---|---|
| `log_stdout.py` | 核心：启动子进程、完整落盘 stdout/stderr、可选回显 |
| `run_sim_logged.sh` | 仿真仓库包装：跑 `scripts/run_and_save.sh`，stdout 写进 `simulation/outputs/history/` |

## 快速使用

仿真（推荐）：

```bash
/home/mm/dsh/stepF/scripts/run_sim_logged.sh
# 或
REPO_ROOT=/path/to/repo LOG_QUIET=1 /home/mm/dsh/stepF/scripts/run_sim_logged.sh
```

通用命令：

```bash
python3 /home/mm/dsh/stepF/scripts/log_stdout.py \
  --out-dir /tmp/logs --name run1 \
  -- ./build/training configs/simulation.yaml
```

**必须用 `--` 分隔脚本参数和子进程命令。**

## 输出

```text
<out-dir>/<name>.log            stdout 原始字节（默认无时间戳，可直接给现有 parser）
<out-dir>/<name>.stderr.log     stderr（默认 separate）
<out-dir>/<name>.json           meta：命令/cwd/开始结束/退出码/字节/行数/分片
<out-dir>/<name>.log.timed      可选（--timestamps）：ISO 时间 + 原文
```

`<name>` 默认 `stdout_YYYYmmdd_HHMMSS`；`run_sim_logged.sh` 用 `YYYYmmdd_HHMMSS_stdout`。

## 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--out-dir` | `stdout_logs` | 输出目录 |
| `--name` | 时间戳 | 文件名前缀 |
| `--stderr separate\|merge\|drop` | separate | stderr 单独/合并/丢弃 |
| `--max-mb` | 0 | 单文件上限；0=不分片；分片名 `.part01.log` |
| `--quiet` | 关 | 不向终端回显，只写文件 |
| `--no-line-buffer` | 关 | 不套 `stdbuf -oL -eL` |
| `--timestamps` | 关 | 额外写 `.timed`；raw 文件不变 |
| `--tag` | 空 | 写进 meta 的标签 |

## 行为

- 子进程启动**前**就打开文件，第一行起完整保存；
- 默认 `stdbuf -oL -eL`，降低崩溃时块缓冲导致尾部丢失；
- 终端回显失败（BrokenPipe）时停止回显，但**文件继续写**；
- `SIGINT/SIGTERM/SIGHUP` 转发给子进程进程组，退出后仍写 meta；
- 分片从 `.log` → `.part01.log` → `.part02.log`，meta 的 `parts` 列出全部；
- 默认 max=0，**不主动丢数据**。

## 例子

```bash
# 不刷屏跑仿真
LOG_QUIET=1 /home/mm/dsh/stepF/scripts/run_sim_logged.sh

# 分片 256MB + 带时间戳
python3 /home/mm/dsh/stepF/scripts/log_stdout.py \
  --out-dir /tmp/logs --name run2 --max-mb 256 --timestamps \
  -- ./build/training configs/simulation.yaml

# 只看 meta
python3 - <<'PY'
import json
m=json.load(open('/tmp/logs/run2.json'))
print(m['returncode'], m['duration_s'], m['stdout']['lines'])
PY
```

## 注意

- Python 3.10+（用了 `list[str]` / `|` 类型）；
- 需要 `stdbuf`（coreutils），没有会自动跳过；
- 日志会占磁盘：长跑建议 `--max-mb 256` 或 `LOG_MAX_MB=256`；
- raw `.log` 没有额外 header，保持与现有 `analyze_aim.py`、`parse_hit_trace.py` 兼容；
- 目标仓库只读时，先复制脚本或把 `REPO_ROOT` 指到可写副本。
