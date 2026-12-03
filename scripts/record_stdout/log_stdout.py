#!/usr/bin/env python3
"""把子进程的 stdout/stderr 完整落盘，同时可选回显到终端。

解决“终端行数限制/滚屏导致 stdout 开头丢失”的问题：脚本在子进程启动前就打开
文件，从头记录原始字节；终端只负责显示，不再决定日志是否保留。

用法：
  python3 log_stdout.py --out-dir sim_out --name run1 -- ./scripts/run_training.sh
  python3 log_stdout.py --stderr merge --max-mb 128 -- ./build/training configs/simulation.yaml
  python3 log_stdout.py --quiet -- cmd arg...   # 不刷屏

输出：
  <out-dir>/<name>.log             stdout 原始流
  <out-dir>/<name>.stderr.log      stderr（--stderr separate，默认）
  <out-dir>/<name>.json            命令、时间、退出码、字节/行数、分片
  <out-dir>/<name>.timed.log       可选：带 ISO 时间戳的副本（--timestamps）

默认用 stdbuf -oL -eL 让子进程行缓冲；不加时间戳时 raw log 可直接给现有
parse_hit_trace.py / analyze_aim.py 使用。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _sanitize(name: str) -> str:
    keep = []
    for ch in name:
        keep.append(ch if ch.isalnum() or ch in "-_." else "_")
    out = "".join(keep).strip("._")
    return out or "stdout"


class Sink:
    """线程安全的文件 sink；可选按字节大小分片，保留最早的数据。"""

    def __init__(self, path: Path, max_bytes: int, timestamps: bool):
        # 不覆盖/不混入已有 run：同名前缀自动加 _1/_2。
        path = path.expanduser().resolve()
        if path.exists() and path.stat().st_size > 0:
            stem, suffix = path.stem, path.suffix
            idx = 1
            while True:
                cand = path.with_name(f"{stem}_{idx}{suffix}")
                if not cand.exists() or cand.stat().st_size == 0:
                    path = cand
                    break
                idx += 1
        self.base = path
        self.max_bytes = max_bytes
        self.timestamps = timestamps
        self.lock = threading.Lock()
        self.parts: list[str] = []
        self.bytes = 0
        self.lines = 0
        self._fh = None
        self._timed = None
        self._open_part(0)

    def _part_path(self, idx: int) -> Path:
        if idx == 0:
            return self.base
        stem, suffix = self.base.stem, self.base.suffix
        return self.base.with_name(f"{stem}.part{idx:02d}{suffix}")

    def _open_part(self, idx: int) -> None:
        self._close()
        self._idx = idx
        p = self._part_path(idx)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(p, "ab", buffering=0)
        self.parts.append(str(p))
        if self.timestamps:
            self._timed = open(p.with_suffix(p.suffix + ".timed"), "ab", buffering=0)

    def _close(self) -> None:
        if self._fh:
            try: self._fh.close()
            except Exception: pass
            self._fh = None
        if self._timed:
            try: self._timed.close()
            except Exception: pass
            self._timed = None

    def write(self, data: bytes) -> None:
        if not data:
            return
        with self.lock:
            if self.max_bytes > 0 and self._fh.tell() + len(data) > self.max_bytes:
                self._open_part(self._idx + 1)
            self._fh.write(data)
            self.bytes += len(data)
            self.lines += data.count(b"\n")
            if self._timed:
                ts = _now().encode("utf-8", "replace")
                txt = data.decode("utf-8", "replace")
                for line in txt.splitlines(True):
                    self._timed.write(ts + b"\t" + line.encode("utf-8", "replace"))

    def close(self) -> None:
        with self.lock:
            self._close()


class Echo:
    def __init__(self, stream, enabled: bool):
        self.stream = stream
        self.enabled = enabled
        self.lock = threading.Lock()
        self.broken = False

    def write(self, data: bytes) -> None:
        if not self.enabled or self.broken or not data:
            return
        with self.lock:
            try:
                self.stream.write(data)
                self.stream.flush()
            except (BrokenPipeError, OSError, ValueError):
                self.broken = True


def pump(pipe, sink: Sink, echo: Echo, name: str) -> None:
    try:
        while True:
            chunk = pipe.readline()
            if not chunk:
                break
            sink.write(chunk)
            echo.write(chunk)
    finally:
        try: pipe.close()
        except Exception: pass


def main() -> int:
    ap = argparse.ArgumentParser(
        description="记录子进程 stdout/stderr 到文件（默认同时回显）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--out-dir", default="stdout_logs", help="输出目录")
    ap.add_argument("--name", default=None, help="文件名前缀；默认 stdout_<时间>")
    ap.add_argument("--tag", default="", help="写入 meta 的标签")
    ap.add_argument("--stderr", choices=["separate", "merge", "drop"], default="separate",
                    help="stderr 单独文件/合并到 stdout/丢弃")
    ap.add_argument("--max-mb", type=float, default=0.0,
                    help="单文件上限 MB；0=不分片（默认保留一个完整文件）")
    ap.add_argument("--quiet", action="store_true", help="不向终端回显")
    ap.add_argument("--no-line-buffer", action="store_true",
                    help="不套 stdbuf -oL -eL（默认套，减少崩溃时尾部丢失）")
    ap.add_argument("--timestamps", action="store_true",
                    help="额外写一份 <raw>.timed，每行前缀 ISO 时间")
    ap.add_argument("command", nargs=argparse.REMAINDER,
                    help="-- 之后的命令")
    args = ap.parse_args()

    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("缺少命令；用法: log_stdout.py [options] -- <command...>")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = _sanitize(args.name or ("stdout_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S")))
    stdout_path = out_dir / f"{name}.log"
    stderr_path = out_dir / f"{name}.stderr.log"
    meta_path = out_dir / f"{name}.json"
    max_bytes = int(args.max_mb * 1024 * 1024) if args.max_mb > 0 else 0

    stdout_sink = Sink(stdout_path, max_bytes, args.timestamps)
    meta_path = stdout_sink.base.with_suffix(".json")
    stderr_sink = stdout_sink if args.stderr == "merge" else (
        Sink(stderr_path, max_bytes, args.timestamps) if args.stderr == "separate" else None
    )
    echo_out = Echo(sys.stdout.buffer, not args.quiet)
    echo_err = Echo(sys.stderr.buffer, not args.quiet and args.stderr != "merge")

    run_cmd = list(cmd)
    if not args.no_line_buffer and shutil.which("stdbuf"):
        run_cmd = ["stdbuf", "-oL", "-eL"] + run_cmd

    start_iso = _now()
    start_mono = _dt.datetime.now().timestamp()
    interrupted = {"sig": None}
    proc: subprocess.Popen | None = None

    def on_signal(signum, _frame):
        interrupted["sig"] = signum
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signum)
            except ProcessLookupError:
                pass

    old_handlers = {}
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        old_handlers[s] = signal.getsignal(s)
        signal.signal(s, on_signal)

    rc = 127
    try:
        proc = subprocess.Popen(
            run_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if args.stderr != "drop" else subprocess.DEVNULL,
            stdin=None,
            start_new_session=True,
        )
        threads = [threading.Thread(target=pump, args=(proc.stdout, stdout_sink, echo_out, "stdout"), daemon=True)]
        if proc.stderr is not None and stderr_sink is not None:
            threads.append(threading.Thread(target=pump, args=(proc.stderr, stderr_sink, echo_err, "stderr"), daemon=True))
        for t in threads:
            t.start()
        rc = proc.wait()
        for t in threads:
            t.join(timeout=5.0)
    except FileNotFoundError as exc:
        sys.stderr.write(f"log_stdout: command not found: {exc}\n")
        rc = 127
    finally:
        for s, h in old_handlers.items():
            try: signal.signal(s, h)
            except Exception: pass
        stdout_sink.close()
        if stderr_sink is not None and stderr_sink is not stdout_sink:
            stderr_sink.close()

        end_iso = _now()
        meta = {
            "command": cmd,
            "run_command": run_cmd,
            "cwd": os.getcwd(),
            "tag": args.tag,
            "host": socket.gethostname(),
            "pid": proc.pid if proc is not None else None,
            "start": start_iso,
            "end": end_iso,
            "duration_s": round(_dt.datetime.now().timestamp() - start_mono, 3),
            "returncode": rc,
            "interrupted_signal": interrupted["sig"],
            "stdout": {
                "file": stdout_sink.parts[0] if stdout_sink.parts else str(stdout_path),
                "parts": stdout_sink.parts,
                "bytes": stdout_sink.bytes,
                "lines": stdout_sink.lines,
            },
            "stderr": None if stderr_sink is None else {
                "file": stderr_sink.parts[0] if stderr_sink.parts else str(stderr_path),
                "parts": stderr_sink.parts,
                "bytes": stderr_sink.bytes,
                "lines": stderr_sink.lines,
            },
            "line_buffered": run_cmd != cmd,
            "timestamps": bool(args.timestamps),
        }
        try:
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            sys.stderr.write(f"log_stdout: meta write failed: {exc}\n")

        sys.stderr.write(
            f"log_stdout: {stdout_sink.parts[0] if stdout_sink.parts else stdout_path} "
            f"({stdout_sink.bytes} B, {stdout_sink.lines} lines), "
            f"rc={rc}, meta={meta_path}\n"
        )
        sys.stderr.flush()

    if rc < 0:
        return 128 + (-rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
