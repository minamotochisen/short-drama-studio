# -*- coding: utf-8 -*-
"""
校验工作流：对照正在运行的 ComfyUI 的节点定义，检查每个节点是否存在、输入名对不对、
枚举值是否合法、连线两端类型是否匹配。界面格式会先转成 API 格式再校验。

    python tools/validate_workflow.py comfyui/workflows/03-分镜关键帧.json
    python tools/validate_workflow.py --graphs            # 校验桥接服务用到的全部图
    python tools/validate_workflow.py --roundtrip 文件.json   # 额外做「界面→API→界面」往返一致性检查

退出码 0 表示没有错误（警告不算）。不需要加载模型，秒级完成。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "tools"))
from wf_convert import api_to_ui, load_info, ui_to_api  # noqa: E402

COMBO_INPUTS = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


def validate(graph: dict, info: dict) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    outputs = set()
    for node_id, node in graph.items():
        class_type = node.get("class_type")
        spec = info.get(class_type)
        if spec is None:
            errors.append(f"[{node_id}] 节点类型不存在: {class_type}")
            continue
        defined = {}
        for section in ("required", "optional"):
            defined.update((spec.get("input") or {}).get(section) or {})
        for name, value in (node.get("inputs") or {}).items():
            if name not in defined:
                errors.append(f"[{node_id}] {class_type} 没有输入 {name}")
                continue
            typ = defined[name][0]
            if isinstance(typ, list):  # 枚举
                if not typ:
                    warnings.append(f"[{node_id}] {class_type}.{name} 的可选值为空（模型还没下载？），无法校验 {value!r}")
                elif value not in typ:
                    errors.append(f"[{node_id}] {class_type}.{name}={value!r} 不在可选值里")
            elif typ in COMBO_INPUTS:
                continue
            elif isinstance(value, list) and len(value) == 2:
                origin, slot = str(value[0]), value[1]
                source = graph.get(origin)
                if source is None:
                    errors.append(f"[{node_id}] {name} 连到了不存在的节点 {origin}")
                    continue
                out_types = (info.get(source["class_type"]) or {}).get("output") or []
                if slot >= len(out_types):
                    errors.append(f"[{node_id}] {name} 引用了 {origin} 的第 {slot} 路输出，但它只有 {len(out_types)} 路")
                    continue
                if out_types[slot] not in (typ, "*"):
                    errors.append(f"[{node_id}] {name} 需要 {typ}，但连进来的是 {out_types[slot]}（来自 {origin}）")
                outputs.add(origin)
        for name in (spec.get("input") or {}).get("required") or {}:
            if name not in (node.get("inputs") or {}):
                errors.append(f"[{node_id}] {class_type} 缺少必填输入 {name}")
    if not any((info.get(n["class_type"]) or {}).get("output_node") for n in graph.values()):
        warnings.append("没有任何输出节点（SaveImage / SaveVideo 等），运行后不会有文件")
    return errors, warnings


def _normalize(graph: dict, info: dict) -> dict:
    """去掉「等于默认值的可选参数」后比较，界面文件里这类参数会被自动补上默认值。"""
    out = {}
    for node_id, node in graph.items():
        defined = ((info.get(node["class_type"]) or {}).get("input") or {}).get("optional") or {}
        inputs = {}
        for name, value in (node.get("inputs") or {}).items():
            opts = defined[name][1] if name in defined and len(defined[name]) > 1 else {}
            if name in defined and isinstance(opts, dict) and "default" in opts and value == opts["default"]:
                continue
            inputs[name] = value
        out[node_id] = {"class_type": node["class_type"], "inputs": inputs}
    return out


def report(name: str, graph: dict, info: dict) -> bool:
    errors, warnings = validate(graph, info)
    print(f"== {name}  节点 {len(graph)} 个")
    for line in warnings:
        print(f"   [警告] {line}")
    for line in errors:
        print(f"   [错误] {line}")
    if not errors and not warnings:
        print("   通过，无警告")
    return not errors


def sample_graphs():
    """桥接服务实际会提交的图，各构造一份样例。"""
    from graphs import (QWEN_DEFAULTS, build_character_main, build_expressions, build_portrait, build_scene,
                        build_shot, build_turnaround, build_wan_i2v)
    qwen = QWEN_DEFAULTS
    wan = {"unet": "wan2.2_ti2v_5B_fp16.safetensors", "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
           "vae": "wan2.2_vae.safetensors"}
    return {
        "全身主图": build_character_main(qwen, prompt="测试", seed=1),
        "正脸特写": build_portrait(qwen, ref_image="example.png", prompt="测试", seed=1),
        "定妆卡": build_turnaround(qwen, main_image="example.png", prompt_side="b", seed=1),
        "表情库": build_expressions(qwen, source_image="example.png", prompts=[("开心", "a")], seed=1),
        "场景空镜": build_scene(qwen, prompt="测试", seed=1),
        "分镜关键帧": build_shot(qwen, refs=["example.png", "example.png", "example.png"], prompt="测试", seed=1),
        "图生视频": build_wan_i2v(wan, image="example.png", prompt="测试", seed=1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="工作流文件（API 或界面格式，自动识别）")
    parser.add_argument("--graphs", action="store_true", help="校验桥接服务构造的全部图")
    parser.add_argument("--roundtrip", action="store_true", help="界面格式做往返一致性检查")
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    try:
        info = load_info(args.refresh)
    except Exception as exc:
        print(f"无法取得节点定义（ComfyUI 启动了吗？）: {exc}")
        return 2

    ok = True
    if args.graphs:
        for name, graph in sample_graphs().items():
            ok &= report(f"图 · {name}", graph, info)

    for file in args.files:
        path = Path(file)
        if not path.exists():
            print(f"文件不存在: {file}")
            ok = False
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if "nodes" in data and "links" in data:  # 界面格式
            graph, problems = ui_to_api(data, info)
            for line in problems:
                print(f"   [警告] {path.name}: {line}")
            ok &= report(f"{path.name}（界面格式）", graph, info)
            # 与生成它的 API 模板逐节点对比：这是独立于转换器的第二道检查
            template = ROOT / "comfyui" / "api_templates" / path.name
            if template.exists():
                original = _normalize(json.loads(template.read_text(encoding="utf-8")), info)
                converted = _normalize(graph, info)
                drift = sorted(k for k in set(original) | set(converted) if original.get(k) != converted.get(k))
                if drift:
                    print(f"   [错误] 与 API 模板不一致的节点: {drift}")
                    ok = False
                else:
                    print(f"   与 API 模板一致（{len(original)} 个节点）")
            if args.roundtrip:
                again, problems2 = ui_to_api(api_to_ui(graph, info), info)
                drift = [k for k in set(graph) | set(again) if graph.get(k) != again.get(k)]
                if drift or problems2:
                    print(f"   [错误] 往返转换后不一致的节点: {sorted(drift)} {problems2}")
                    ok = False
                else:
                    print(f"   往返一致（{len(graph)} 个节点）")
        else:
            ok &= report(f"{path.name}（API 格式）", data, info)
    print("\n结果:", "全部通过" if ok else "存在错误")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
