# -*- coding: utf-8 -*-
"""
查询正在运行的 ComfyUI 的节点定义（/object_info），用来在动手写工作流之前确认
「节点叫什么、有哪些输入、可选值是什么」。结果缓存在 output/_cache/ 下，避免反复拉取。

用法:
    python tools/comfy_inspect.py --search qwen              # 按关键字列节点名
    python tools/comfy_inspect.py TextEncodeQwenImageEditPlus # 打印某节点的完整输入定义
    python tools/comfy_inspect.py --refresh KSampler          # 强制重新拉取
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
from comfy_client import ComfyClient, ComfyError  # noqa: E402

CACHE = ROOT / "output" / "_cache" / "object_info.json"


def load_object_info(base_url: str, refresh: bool = False) -> dict:
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    info = ComfyClient(base_url).object_info()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return info


def print_node(info: dict, name: str) -> None:
    node = info.get(name)
    if not node:
        print(f"[缺失] 节点 {name} 不存在")
        return
    print(f"== {name}  ({node.get('display_name', '')})  category={node.get('category', '')}")
    print(f"   output: {node.get('output', [])}  {node.get('output_name', [])}")
    for section in ("required", "optional"):
        for key, spec in (node.get("input", {}).get(section) or {}).items():
            typ = spec[0]
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            detail = ""
            if isinstance(typ, list):
                detail = f" 可选值({len(typ)})={typ[:6]}{'...' if len(typ) > 6 else ''}"
            if opts:
                detail += " " + json.dumps(opts, ensure_ascii=False)
            print(f"   [{section[:3]}] {key}: {typ if not isinstance(typ, list) else 'COMBO'}{detail}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="节点类名；留空则只做缓存")
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--search", help="按子串（不区分大小写）搜索节点名")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    try:
        info = load_object_info(args.url, args.refresh)
    except ComfyError as exc:
        print(f"连接失败: {exc}")
        return 2
    print(f"共 {len(info)} 个节点类 (缓存: {CACHE})")

    if args.search:
        needle = args.search.lower()
        hits = sorted(n for n in info
                      if needle in n.lower() or needle in (info[n].get("display_name") or "").lower())
        for name in hits:
            print(f"  {name}  ({info[name].get('display_name') or ''})")
        print(f"匹配 {len(hits)} 个")

    for name in args.names:
        print_node(info, name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
