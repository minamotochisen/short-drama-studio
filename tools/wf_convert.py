# -*- coding: utf-8 -*-
"""
ComfyUI 工作流两种格式互转。

  API 格式：{"节点ID": {"class_type": ..., "inputs": {...}}}，给 /prompt 接口用，桥接服务提交的就是它。
  界面格式：{"nodes": [...], "links": [...], ...}，可以拖进 ComfyUI 网页里打开和编辑。

节点定义（有哪些输入、顺序如何、输出叫什么）从正在运行的 ComfyUI 的 /object_info 取，
缓存在 output/_cache/object_info.json（用 tools/comfy_inspect.py --refresh 更新）。
"""
from __future__ import annotations

import json
from pathlib import Path

WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "output" / "_cache" / "object_info.json"


def load_info(refresh: bool = False) -> dict:
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    import sys
    sys.path.insert(0, str(ROOT / "bridge"))
    from comfy_client import ComfyClient
    info = ComfyClient("http://127.0.0.1:8188").object_info()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    return info


def _sections(class_type: str, info: dict):
    node = info.get(class_type) or {}
    inputs = node.get("input") or {}
    return list((inputs.get("required") or {}).items()) + list((inputs.get("optional") or {}).items())


def _is_link(typ) -> bool:
    """连线输入还是控件。枚举的类型是一个选项列表，要当成控件。"""
    if isinstance(typ, list):
        return False
    return typ not in WIDGET_TYPES


def _type_name(typ) -> str:
    return "COMBO" if isinstance(typ, list) else typ


def _widgets_spec(class_type: str, info: dict) -> list[tuple[str, dict]]:
    """界面上的控件顺序：(输入名, 选项)。种子控件后面跟一个「固定/随机」控件。"""
    spec = []
    for name, raw in _sections(class_type, info):
        typ = raw[0]
        opts = raw[1] if len(raw) > 1 and isinstance(raw[1], dict) else {}
        if _is_link(typ):
            continue
        spec.append((name, opts))
        if opts.get("control_after_generate"):
            spec.append(("__control__", {}))
    if class_type == "LoadImage":
        spec.append(("__upload__", {}))
    return spec


# ---------------------------------------------------------------- API → 界面

def api_to_ui(graph: dict, info: dict, notes: list[tuple[str, list[int]]] | None = None) -> dict:
    nodes_out, links_out = [], []
    link_id = 0
    widget_values: dict[str, list] = {}

    for node_id, node in graph.items():
        values = []
        for name, opts in _widgets_spec(node["class_type"], info):
            if name == "__control__":
                values.append("fixed")
            elif name == "__upload__":
                values.append("image")
            else:
                value = node["inputs"].get(name, opts.get("default"))
                values.append(value)
        widget_values[node_id] = values

    # 拓扑层级决定横坐标：上游在左，下游在右
    layer: dict[str, int] = {}

    def depth(node_id: str, seen=()):
        if node_id in layer:
            return layer[node_id]
        if node_id in seen:
            return 0
        parents = [v[0] for v in graph[node_id]["inputs"].values()
                   if isinstance(v, list) and len(v) == 2 and str(v[0]) in graph]
        layer[node_id] = 0 if not parents else 1 + max(depth(str(p), seen + (node_id,)) for p in parents)
        return layer[node_id]

    for node_id in graph:
        depth(node_id)

    rows: dict[int, int] = {}
    for node_id, node in graph.items():
        class_type = node["class_type"]
        inputs, link_refs = [], []

        def wire(name: str, typ: str, value, widget: dict | None = None):
            """把一个输入写进节点。连了线的控件也算输入口，并保留它的 widget 标记。"""
            nonlocal link_id
            entry = {"name": name, "type": typ, "link": None}
            if widget:
                entry["widget"] = widget
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in graph:
                link_id += 1
                entry["link"] = link_id
                # 顶层画布的连线是数组格式：[id, 起点节点, 起点输出口, 终点节点, 终点输入口, 类型]
                link_refs.append([link_id, int(value[0]), int(value[1]), int(node_id), len(inputs), typ])
            inputs.append(entry)

        for name, raw in _sections(class_type, info):
            typ = _type_name(raw[0])
            value = node["inputs"].get(name)
            if _is_link(raw[0]):
                wire(name, typ, value)
            elif isinstance(value, list):
                wire(name, typ, value, widget={"name": name})

        outputs_meta = info.get(class_type) or {}
        out_types = outputs_meta.get("output") or []
        out_names = outputs_meta.get("output_name") or []
        outputs = [{"name": out_names[i] if i < len(out_names) else f"output{i+1}",
                    "type": out_types[i] if i < len(out_types) else "*",
                    "links": [], "slot_index": i} for i in range(len(out_types))]
        n_widgets = len(widget_values[node_id])
        height = max(110, 46 + 30 * n_widgets + 12 * max(0, len(outputs) - n_widgets))
        x = 40 + layer[node_id] * 440
        y = 40 + rows.get(layer[node_id], 0)
        rows[layer[node_id]] = y + height + 40
        nodes_out.append({
            "id": int(node_id), "type": class_type, "pos": [x, y], "size": [360, height],
            "flags": {}, "order": 0, "mode": 0, "inputs": inputs, "outputs": outputs,
            "properties": {"Node name for S&R": class_type}, "widgets_values": widget_values[node_id],
        })
        links_out.extend(link_refs)

    by_id = {n["id"]: n for n in nodes_out}
    for link in links_out:
        origin = by_id.get(link[1])
        if origin and link[2] < len(origin["outputs"]):
            origin["outputs"][link[2]]["links"].append(link[0])

    result = {
        "id": "00000000-0000-0000-0000-000000000000",
        "revision": 0,
        "last_node_id": max(n["id"] for n in nodes_out) if nodes_out else 0,
        "last_link_id": link_id,
        "nodes": nodes_out,
        "links": links_out,
        "groups": [],
        "config": {},
        "extra": {"ds": {"scale": 0.75, "offset": [20, 40]}},
        "version": 0.4,
    }
    if notes:
        add_notes(result, notes)
    return result


def add_notes(ui: dict, notes: list[tuple[str, list[int]]]) -> dict:
    """往界面工作流里加说明便签。notes: [(Markdown 文本, [x, y])]。"""
    next_id = ui["last_node_id"]
    for text, pos in notes:
        next_id += 1
        ui["nodes"].append({"id": next_id, "type": "MarkdownNote", "pos": pos, "size": [440, 260],
                            "flags": {}, "order": 0, "mode": 0, "inputs": [], "outputs": [],
                            "properties": {}, "widgets_values": [text]})
    ui["last_node_id"] = next_id
    return ui


# ---------------------------------------------------------------- 界面 → API

def _link_fields(link) -> dict | None:
    """连线有两种写法：顶层画布是数组 [id, origin, slot, target, slot, type]，子图内部是对象。"""
    if isinstance(link, dict):
        return link
    if isinstance(link, (list, tuple)) and len(link) >= 5:
        return {"id": link[0], "origin_id": link[1], "origin_slot": link[2],
                "target_id": link[3], "target_slot": link[4]}
    return None


def ui_to_api(ui: dict, info: dict) -> tuple[dict, list[str]]:
    """把界面格式还原成 API 格式。返回 (graph, 问题列表)。便签、连线框等非计算节点会被跳过。"""
    graph, problems = {}, []
    link_by_id = {}
    for raw in ui.get("links", []):
        link = _link_fields(raw)
        if link is not None:
            link_by_id[link["id"]] = link
    for node in ui.get("nodes", []):
        class_type = node.get("type")
        if class_type in ("MarkdownNote", "Note", "Reroute", "GroupNode") or node.get("mode") == 4:
            continue
        if class_type not in info:
            problems.append(f"节点 {node.get('id')} 的类型 {class_type} 不存在（缺自定义节点？）")
            continue
        linked = {}
        for index, entry in enumerate(node.get("inputs") or []):
            if entry.get("link") is not None:
                link = link_by_id.get(entry["link"])
                if link:
                    linked[entry["name"]] = [str(link["origin_id"]), int(link["origin_slot"])]
        inputs = dict(linked)
        values = list(node.get("widgets_values") or [])
        cursor = 0
        for name, opts in _widgets_spec(class_type, info):
            if name in ("__control__", "__upload__"):
                cursor += 1
                continue
            if name in linked:
                continue
            if cursor < len(values):
                inputs[name] = values[cursor]
            elif "default" in opts:
                inputs[name] = opts["default"]
            else:
                problems.append(f"节点 {node.get('id')}（{class_type}）缺少控件值 {name}")
            cursor += 1
        graph[str(node["id"])] = {"class_type": class_type, "inputs": inputs}
    return graph, problems
