# -*- coding: utf-8 -*-
"""
显存策略对照实验：用不同的 ComfyUI 启动参数跑同一个任务，记录用时和显存峰值。

20B 的模型放进 16GB 显卡，慢不慢主要取决于权重怎么在内存和显存之间搬运。
ComfyUI 有好几种策略（启动参数），哪一种在这台机器上最快只能实测。

    python tools/vram_trial.py -- scene --id SCN_001                         # 默认策略
    python tools/vram_trial.py --flags="--disable-dynamic-vram" -- scene --id SCN_001
    python tools/vram_trial.py --flags="--fast-disk" -- shot --shot S03

`--` 后面是 bridge/batch_runner.py 的参数。每次实验都会重启 ComfyUI，结果追加到 output/_probe/experiments.log。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 8188


def gpu_mem_mib() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out.splitlines()[0])
    except (OSError, ValueError, IndexError):
        return 0


class PeakSampler(threading.Thread):
    """每 0.5 秒记一次显存，取峰值。"""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.samples = 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.peak = max(self.peak, gpu_mem_mib())
            self.samples += 1
            self._halt.wait(0.5)

    def stop(self):
        self._halt.set()


def port_busy() -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats", timeout=2)
        return True
    except OSError:
        return False


def start_comfy(comfy_dir: Path, flags: list[str], log: Path) -> subprocess.Popen:
    out = open(log, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(comfy_dir / "python_embeded" / "python.exe"), "-s", str(comfy_dir / "ComfyUI" / "main.py"),
         "--windows-standalone-build", "--listen", "127.0.0.1", "--port", str(PORT), *flags],
        cwd=comfy_dir, stdout=out, stderr=subprocess.STDOUT)
    deadline = time.time() + 180
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI 启动失败，日志：{log}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/system_stats", timeout=2)
            return proc
        except OSError:
            time.sleep(1)
    raise RuntimeError("ComfyUI 180 秒内没有就绪")


def stop_comfy(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=15)


def step_times(log: Path) -> list[float]:
    """从 ComfyUI 日志的 tqdm 行里读每一步的秒数。"""
    text = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    return [float(s) for s in re.findall(r"\|\s*\d/4\s*\[\s*(\d+:\d+)<", text)]


def main() -> int:
    parser = argparse.ArgumentParser(description="ComfyUI 显存策略对照实验")
    parser.add_argument("--flags", default="", help="ComfyUI 启动参数，空字符串表示默认")
    parser.add_argument("--comfy-dir", default=r"D:\ComfyUI_windows_portable")
    parser.add_argument("--note", default="", help="备注，写进实验记录")
    parser.add_argument("rest", nargs=argparse.REMAINDER, help="batch_runner.py 的参数，写在 -- 之后")
    args = parser.parse_args()
    runner_args = [a for a in args.rest if a != "--"]
    if not runner_args:
        parser.error("请给出要跑的任务，例如 -- scene --id SCN_001")
    if port_busy():
        print(f"端口 {PORT} 上已经有 ComfyUI 在运行，先关掉它再跑实验")
        return 2

    flags = args.flags.split()
    probe = ROOT / "output" / "_probe"
    probe.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H%M%S")
    log = probe / f"comfy_{stamp}.log"
    label = " ".join(flags) or "(默认)"
    print(f"启动参数: {label}\nComfyUI 日志: {log}")

    sampler = PeakSampler()
    proc = start_comfy(Path(args.comfy_dir), flags, log)
    code, elapsed, tail = -1, 0.0, ""
    try:
        sampler.start()
        started = time.time()
        run = subprocess.run([sys.executable, str(ROOT / "bridge" / "batch_runner.py"), *runner_args],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        elapsed = time.time() - started
        code = run.returncode
        tail = "\n".join((run.stdout + run.stderr).strip().splitlines()[-6:])
    finally:
        sampler.stop()
        sampler.join(timeout=5)
        stop_comfy(proc)

    steps = step_times(log)
    print(tail)
    record = (f"{time.strftime('%H:%M:%S')} 参数={label} 任务={' '.join(runner_args)} "
              f"退出码={code} 总用时={elapsed:.0f}s 显存峰值={sampler.peak}MiB 每步={[f'{s:.0f}s' for s in steps]}"
              + (f" 备注={args.note}" if args.note else ""))
    print(record)
    with open(probe / "experiments.log", "a", encoding="utf-8") as fh:
        fh.write(record + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
