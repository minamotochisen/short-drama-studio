# -*- coding: utf-8 -*-
r"""
一键启动桥接服务：先开 cpolar 隧道，把拿到的公网地址写进 config.json，再启动服务。关掉窗口，隧道和服务一起停。

    python bridge/serve.py                 # 双击 bridge\start_bridge.bat 就是它；参数原样传给桥接服务

为什么要有它：cpolar 免费档每次重开隧道，域名都会变。手工流程是「开隧道 → 抄下域名 → 改 config.json →
重启桥接服务」，漏一步扣子那边就连不上。这里把前三步并成一步。域名变了之后，TRAE 轻量版那边存的还是旧地址，
要重新添加一次 MCP（python bridge/mcp_config.py --copy）——这一步只能人来，启动时会提醒。

前提：装了 cpolar，并且运行过一次 `cpolar authtoken <你的 token>`（写在 ~/.cpolar/cpolar.yml 里）。
没装也能用：那就只有本机地址，扣子接不上，但本机的命令行和冒烟测试照常。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server  # noqa: E402


def cpolar_exe() -> str | None:
    found = shutil.which("cpolar")
    if found:
        return found
    for base in (os.environ.get("ProgramFiles"), "C:/Program Files"):
        if base and (Path(base) / "cpolar" / "cpolar.exe").exists():
            return str(Path(base) / "cpolar" / "cpolar.exe")
    return None


def listening(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(1.0)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def alive(url: str) -> bool:
    """这个公网地址后面还接着一条隧道吗？本机服务没开的时候隧道会回 502，那也算通着。"""
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/drama/v1/health", timeout=10):
            return True
    except urllib.error.HTTPError as exc:
        return exc.code == 502
    except (urllib.error.URLError, OSError, ValueError):
        return False


def wait_for_url(proc: subprocess.Popen, log: Path, seconds: float = 40.0) -> str | None:
    """等 cpolar 报出隧道地址。它把日志写进文件，这里每秒看一眼。"""
    pattern, deadline = re.compile(r"Tunnel established at (https://[\w.-]+)"), time.time() + seconds
    while time.time() < deadline:
        if proc.poll() is not None:  # cpolar 自己退出了（多半是没配 authtoken）
            return None
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        found = pattern.search(text)
        if found:
            return found.group(1)
        time.sleep(1)
    return None


def save_public_url(config_path: Path, url: str) -> None:
    raw = config_path.read_bytes()
    config = json.loads(raw.decode("utf-8-sig"))
    config["public_base_url"] = url
    text = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    if b"\r\n" in raw:
        text = text.replace("\n", "\r\n")
    config_path.write_bytes((("\ufeff" + text) if raw.startswith(b"\xef\xbb\xbf") else text).encode("utf-8"))


def open_tunnel(port: int) -> tuple[str | None, subprocess.Popen | None, Path | None]:
    """开一条指向本机 port 的隧道，返回（https 地址，cpolar 进程，日志文件）。"""
    exe = cpolar_exe()
    if not exe:
        return None, None, None
    log = Path(tempfile.gettempdir()) / f"drama-cpolar-{port}.log"
    with open(log, "w", encoding="utf-8") as stream:  # 子进程拿着自己那份句柄，这里启动完就可以关
        proc = subprocess.Popen([exe, "http", str(port), "-log", "stdout", "-log-level", "INFO"],
                                stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0)
    return wait_for_url(proc, log), proc, log


def tail(path: Path, lines: int = 6) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def main() -> int:
    argv = sys.argv[1:]
    config_path = Path(argv[argv.index("--config") + 1]) if "--config" in argv else HERE / "config.json"
    config = server.load_config(config_path)
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else int(config["port"])
    if listening(port):
        print(f"端口 {port} 上已经有服务在跑：桥接服务已经启动过了，不用再开一次。")
        return 0

    old = (config.get("public_base_url") or "").rstrip("/")
    proc = log = None
    url, note = old, "隧道还通着，沿用上次的地址"
    if not (old and alive(old)):
        url, proc, log = open_tunnel(port)
        if url:
            note = "新开了一条隧道"
        elif proc is not None:
            print("隧道没有开起来。cpolar 最后的几行输出：\n" + tail(log))
            proc.kill()
            proc.wait(timeout=10)
            proc = None
        else:
            note = "没找到 cpolar，这次只有本机地址（扣子接不上；本机的命令行和冒烟测试照常）"

    if url:
        if url != old:
            save_public_url(config_path, url)
        print(f"公网地址：{url}   （{note}）")
        if old and url != old:
            print("域名变了。TRAE 轻量版里存的还是旧地址：运行 python bridge\\mcp_config.py --copy，"
                  "到「扩展 → MCP → 添加自定义 MCP」里重新添加（docs/04 第 5 节）。")
    else:
        print(note)

    try:
        return server.main()
    finally:
        if proc is not None:  # 窗口关了 / Ctrl+C：隧道一起停，不留一个占着域名的进程
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
