# -*- coding: utf-8 -*-
"""
生成要粘贴进 TRAE 轻量版「扩展 → MCP → 添加自定义 MCP」的 JSON。里面带着 api_key，所以不预置在仓库里。

    python bridge/mcp_config.py            # 打印
    python bridge/mcp_config.py --copy     # 放进剪贴板，去网页里直接粘贴

公网地址取 config.json 的 public_base_url（隧道重开后地址会变：把新地址填进去，重启桥接服务，再跑一次本脚本）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mcp  # noqa: E402


def copy_to_clipboard(text: str) -> None:
    """只用标准库把文本放进 Windows 剪贴板（CF_UNICODETEXT）。"""
    import ctypes
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = kernel32.GlobalUnlock.argtypes = kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    data = text.encode("utf-16-le") + b"\x00\x00"
    handle = kernel32.GlobalAlloc(0x0042, len(data))  # GMEM_MOVEABLE | GMEM_ZEROINIT
    if not handle:
        raise OSError("GlobalAlloc 失败")
    try:
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            raise OSError("GlobalLock 失败")
        try:
            ctypes.memmove(pointer, data, len(data))
        finally:
            kernel32.GlobalUnlock(handle)
        if not user32.OpenClipboard(None):
            raise OSError("打不开剪贴板（别的程序正占着它？稍后再试）")
        try:
            user32.EmptyClipboard()
            if not user32.SetClipboardData(13, handle):  # CF_UNICODETEXT；放进去之后这块内存归系统管
                raise OSError("SetClipboardData 失败")
            handle = None
        finally:
            user32.CloseClipboard()
    finally:
        if handle:
            kernel32.GlobalFree(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 TRAE 轻量版的 MCP JSON")
    parser.add_argument("--config", default=str(HERE / "config.json"))
    parser.add_argument("--base", help="公网地址，不填就用 config.json 里的 public_base_url")
    parser.add_argument("--copy", action="store_true", help="放进剪贴板而不是打印")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not config.get("api_key"):
        print("config.json 里还没有 api_key：先把桥接服务跑起来（它会自动生成），再来。")
        return 1
    base = (args.base or config.get("public_base_url") or "").rstrip("/")
    if not base.startswith("https://"):
        print("还没有公网地址：先开隧道（cpolar http 8190），把得到的 https 地址填进 config.json 的 public_base_url，"
              "或者用 --base 传进来。")
        return 1
    text = json.dumps(mcp.mcp_json(base, config["api_key"]), ensure_ascii=False, indent=2)
    if args.copy:
        copy_to_clipboard(text)
        print("MCP JSON 已放进剪贴板（里面有 api_key，别转发给别人）。到「扩展 → MCP → 添加自定义 MCP」里粘贴即可。")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
