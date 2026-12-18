# -*- coding: utf-8 -*-
"""
MCP 接入（Streamable HTTP，无状态）。

扣子升级成 TRAE 轻量版之后，「资源库 → 插件 → 按 URL 导入」的入口没有了，接自己的工具走的是
「扩展 → MCP → 添加自定义 MCP」。这里把插件文档（plugin_openapi.json）里的工具原样再包一层：
工具名就是 operationId，入参就是请求体（查询参数并进去），返回值和 REST 接口看到的一样。
两个平台用的是同一套接口，不用维护两份工具定义。

    python bridge/mcp_config.py            # 打印要粘贴到 TRAE 轻量版里的 MCP JSON
    python bridge/mcp_config.py --copy     # 直接放进剪贴板
"""
from __future__ import annotations

import json
import re
from urllib.parse import quote, urlencode

PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18")
SERVER_NAME = "drama-studio"

# 连接时（initialize）返回给 Agent 的使用说明：这几个工具该怎么配合
INSTRUCTIONS = """短剧素材工厂：把剧本变成成片的本机流水线（ComfyUI）。按下面的顺序用这些工具。
1. 先用 get_storyboard（ep）看这一集现成的分镜表、角色卡和场景卡。出图、返工都要完整的分镜对象，从它的返回里取。要写新的一集：把分镜表（每一镜一个对象）用 save_storyboard 存下来，它逐镜检查并把提醒带回来（比如某个角色的定妆图还没生成）。
2. 角色卡 → create_character（每个角色一次，3 分钟左右）；场景卡 → create_scene（每个场景一次，1 分钟左右）。
3. 分镜表逐镜 → create_shot。返回里 qa_status 为 fail 表示画面里的脸和角色定妆不够像，换一个 seed 重做这一镜；skip 表示这一镜没法判（远景、背影、画面里没有脸），直接过。
4. make_film（ep 填集号，不要填 wait）提交出片：配音 → 视频 → 对口型 → 超分 → 成片，已有结果的步骤会跳过，从零开始约一个多小时。之后用 get_film（ep，wait 填 360）等：finished 为 true 且 status 为 done 时，video_url 是成片地址，duration 是时长（秒），warnings 是值得人工看一眼的提醒；连续等了几次还没完，就把 steps 里的进度告诉用户，请用户过一会儿再来问。
出图、出视频是几分钟的任务：传 wait 就在这一次调用里等到结果（单次最多 360 秒）；到时间还没完会返回 finished: false、task_id 和 steps，用 get_task（task_id，wait）接着等。出片期间出图、出视频、改分镜表会返回 409，等出片结束再提交。出图的结果里有 image_url，可以用 Markdown 图片直接展示给用户。"""

# 每个工具的调用要点，接在插件文档原有的说明后面
TIPS = {
    "get_storyboard": "只读，秒回。做任何一镜之前先调它：shots 是分镜表（出图、返工要把其中一镜原样传进去），state 是每一镜现有关键帧和视频的地址，characters / scenes 是资产卡和图片齐不齐。",
    "save_storyboard": "秒回。存进去之前逐镜检查，warnings 里是发现的问题；旧的分镜表自动留底。",
    "create_scene": "约 1 分钟，wait 填 150 一次调用直接拿到图。",
    "create_character": "一次要出 7 张图，实测 160–210 秒，wait 填 360。",
    "create_shot": "约 1–2 分钟，wait 填 150。",
    "plan_shot": "只编译提示词、不生成，秒回。先用它看某一镜会挂哪些参考图、提示词长什么样。",
    "create_video": "一段 2–4 分钟，wait 填 360。",
    "edit_keyframe": "约 30 秒，wait 填 150。改完再调一次 make_film，它会自动重出这一镜的视频。",
    "make_film": "不要填 wait：它提交后立刻返回 task_id，之后用 get_film 等。",
    "get_film": "wait 填 360：出片还没完就带着 task_id 和 steps 返回（finished 为 false），再调一次接着等。",
    "get_task": "wait 填 360：任务还没完就带着 steps 返回（finished 为 false），再调一次接着等。",
}


# ---------------------------------------------------------------- JSON-RPC

def result(request_id, value: dict) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": value}


def error(request_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class RpcError(Exception):
    """协议层的错误（工具不存在、入参不对），按 JSON-RPC 错误返回。"""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def initialize(params: dict) -> dict:
    asked = str(params.get("protocolVersion") or "")
    return {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[-1],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": "1.0"},
            "instructions": INSTRUCTIONS}


# ---------------------------------------------------------------- 工具定义

def operations(schema: dict) -> dict:
    """operationId → (HTTP 方法, 路径, 操作定义)，顺序和插件文档里一致。"""
    return {op["operationId"]: (verb.upper(), path, op)
            for path, item in schema["paths"].items() for verb, op in item.items()}


def body_schema(op: dict) -> dict:
    return (op.get("requestBody", {}).get("content", {}).get("application/json", {}) or {}).get("schema") or {}


def inline(node, doc: dict):
    """把 #/components/schemas/X 这样的本地引用展开：MCP 的 inputSchema 要自包含。"""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            target = doc
            for part in ref[2:].split("/"):
                target = target[part]
            return inline(target, doc)
        return {key: inline(value, doc) for key, value in node.items()}
    if isinstance(node, list):
        return [inline(item, doc) for item in node]
    return node


def tools(schema: dict) -> list[dict]:
    """把插件文档里的每个操作变成一个 MCP 工具：名字用 operationId，入参是请求体加上查询 / 路径参数。"""
    out = []
    for name, (_, _, op) in operations(schema).items():
        props = dict(inline(body_schema(op).get("properties", {}), schema))
        required = list(body_schema(op).get("required", []))
        for param in op.get("parameters", []):
            if param.get("schema"):
                props[param["name"]] = {**inline(param["schema"], schema), "description": param.get("description", "")}
                if param.get("required") and param["name"] not in required:
                    required.append(param["name"])
        description = "。".join(part for part in (op.get("summary"), op.get("description")) if part)
        if name in TIPS:
            description += " " + TIPS[name]
        input_schema = {"type": "object", "properties": props}
        if required:
            input_schema["required"] = required
        out.append({"name": name, "description": description, "inputSchema": input_schema})
    return out


def request(op: dict, method: str, path: str, arguments: dict, max_wait: float | None = None) -> tuple[str, str, dict]:
    """把工具入参拆成一个 REST 请求：路径参数、查询参数各归各位，其余进请求体。
    max_wait 不为空时把 wait 封顶：平台那边等不了那么久的话，让调用先返回，剩下的交给下一次查询。"""
    rest = dict(arguments or {})
    query = {}
    for param in op.get("parameters", []):
        value = rest.pop(param["name"], None)
        if value is None:
            continue
        if param.get("in") == "path":
            path = path.replace("{" + param["name"] + "}", quote(str(value), safe=""))
        elif param.get("in") == "query":
            query[param["name"]] = value
    if query:
        path += "?" + urlencode(query)
    for holder in (rest, query):
        if max_wait is not None and "wait" in holder:
            try:
                holder["wait"] = min(float(holder["wait"]), max_wait)
            except (TypeError, ValueError):
                pass
    return method, path, rest


LOCAL_PATH = re.compile(r"[A-Za-z]:\\(?:[^\\\s\"']*\\)*?(assets|output)\\")


def without_local_paths(node):
    """结果里的本机路径带着用户名，对平台那头的 Agent 也没有用：去掉字段，日志里夹着的换成相对路径。"""
    if isinstance(node, dict):
        return {key: without_local_paths(value) for key, value in node.items() if key not in ("local_path", "log")}
    if isinstance(node, list):
        return [without_local_paths(item) for item in node]
    if isinstance(node, str) and ":\\" in node:
        return LOCAL_PATH.sub(r"\1\\", node)
    return node


def call_result(status: int, payload) -> dict:
    """工具的返回：给模型读的是任务视图（result_json 展开成对象，去掉本机路径）。
    HTTP 4xx / 5xx 和任务失败（status 为 error）都标成 isError，把原因放在最前面。"""
    failed = status >= 400 or (isinstance(payload, dict) and payload.get("status") == "error")
    if status >= 400 and isinstance(payload, dict) and payload.get("msg"):
        payload = {"error": payload["msg"], "http": status}
    elif isinstance(payload, dict) and "result_json" in payload:
        try:
            parsed = json.loads(payload["result_json"] or "null")
        except ValueError:
            parsed = payload["result_json"]
        payload = {k: v for k, v in payload.items() if k != "result_json"}
        if parsed is not None:
            payload["result"] = parsed
    if isinstance(payload, dict):
        payload = without_local_paths(payload)
    return {"content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": bool(failed)}


def mcp_json(base: str, api_key: str) -> dict:
    """粘贴到 TRAE 轻量版「添加自定义 MCP」里的 JSON。"""
    return {"mcpServers": {"短剧素材工厂": {
        "type": "streamable_http",
        "url": base.rstrip("/") + "/drama/v1/mcp",
        "headers": {"X-API-Key": api_key}}}}
