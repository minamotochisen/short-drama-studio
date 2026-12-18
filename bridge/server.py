# -*- coding: utf-8 -*-
"""
短剧素材工厂 · 桥接服务（只依赖 Python 标准库）

扣子插件 ──HTTP──▶ 本服务 ──ComfyUI API──▶ ComfyUI
                     │
                     └─▶ output/ 与 assets/ 下的文件通过 /files/ 变成公网可访问的 URL

接口（均以 /drama/v1 为前缀，需带 X-API-Key 请求头）:
    GET  /drama/v1/health                         健康检查
    POST /drama/v1/characters                     生成角色资产包（定妆卡）
    POST /drama/v1/shots                          生成分镜关键帧
    POST /drama/v1/shots/plan                     只编译提示词，不生成
    POST /drama/v1/videos                         生成视频片段
    POST /drama/v1/film                           一键出片（配音 → 视频 → 对口型 → 超分 → 成片），提交后立刻返回
    GET  /drama/v1/film?ep=EP01                   最近一次出片任务的状态（不用记 task_id）
    GET  /drama/v1/tasks/{task_id}?wait=90        查询任务，wait 为长轮询秒数
    GET  /drama/v1/storyboard?ep=EP01             这一集的分镜表和资产现状（只读）
    POST /drama/v1/storyboard                     保存这一集的分镜表（Agent 写好的分镜存到这里，出图和出片都读它）
    GET  /drama/v1/openapi.json                   扣子插件导入用的 OpenAPI 文档
    POST /drama/v1/mcp                            MCP 入口（TRAE 轻量版的「添加自定义 MCP」），Streamable HTTP
    GET  /files/{assets|output}/<路径>            取文件（图片 / 视频 / 音频）

出片要一个多小时，出片期间队列被它占着：这时提交出图、出视频的任务会直接返回 409，不会悄悄排到一个小时之后。

接进扣子有两条路，用的是同一批工具（见 bridge/mcp.py）：
    老版扣子开发平台（2027.1.7 前）  按 URL 导入 /drama/v1/openapi.json
    TRAE 轻量版（扣子更名之后）      扩展 → MCP → 添加自定义 MCP，地址 /drama/v1/mcp，请求头 X-API-Key

启动:
    python bridge/server.py --config bridge/config.json
    python bridge/server.py --mock                # 不连 ComfyUI，用假客户端跑通流程
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import mcp  # noqa: E402
from comfy_client import ComfyClient  # noqa: E402
from jobs import DONE, ERROR, JobStore  # noqa: E402
from pipelines import Pipelines  # noqa: E402
from project import Project, safe_id  # noqa: E402

PLUGIN_SCHEMA = HERE / "plugin_openapi.json"
MAX_BODY = 20 * 1024 * 1024
MCP_MAX_WAIT = 360.0  # MCP 这条路上单次调用最多等多久（秒）。TRAE 轻量版实测能等 380 秒以上，留出余量；
                      # 没等完的调用先返回 task_id，平台那头用 get_task / get_film 接着等


def load_config(path: Path) -> dict:
    config = {}
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
    config.setdefault("comfy_url", "http://127.0.0.1:8188")
    config.setdefault("host", "0.0.0.0")
    config.setdefault("port", 8190)
    config.setdefault("api_key", "")
    config.setdefault("public_base_url", "")
    config.setdefault("project_root", str(ROOT))
    config.setdefault("workers", 1)
    config.setdefault("mcp_max_wait", MCP_MAX_WAIT)
    return config


def make_client(config: dict, mock: bool = False):
    if mock or config["comfy_url"] == "mock":
        from mock_comfy import MockComfy
        return MockComfy()
    return ComfyClient(config["comfy_url"])


def task_view(job: dict) -> dict:
    """给插件用的任务视图：常用字段拍平，完整结果放进 result_json。
    qa_status: pass / fail / skip（fail 表示出图里的脸和角色定妆不够像，建议重做这一镜）。"""
    view = JobStore.public(job)
    result = job.get("result") or {}
    qa = result.get("qa") or {}
    view["steps"] = "\n".join(job.get("steps") or [])
    view["result_json"] = json.dumps(result, ensure_ascii=False) if result else ""
    view["qa_status"] = qa.get("qa_status", "")
    view["qa_score"] = qa.get("qa_score", -1)
    view["prompt"] = result.get("prompt", "")
    view["warnings"] = "\n".join(result.get("warnings") or [])
    if job["kind"] == "character" and result:
        view["image_url"] = result["character"]["main"]
    elif job["kind"] == "scene" and result:
        view["image_url"] = result["scene"]["plate"]
    else:
        view["image_url"] = result.get("image", "")
    view["video_url"] = result.get("video", "")
    view["duration"] = result.get("duration")
    view.pop("result", None)
    return view


class DramaServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, config: dict, mock: bool = False):
        self.config = config
        self.project = Project(config["project_root"])
        self.client = make_client(config, mock)
        self.store = JobStore(max_workers=int(config.get("workers", 1)))
        self.plugin_schema = json.loads(PLUGIN_SCHEMA.read_text(encoding="utf-8"))
        base = config["public_base_url"] or f"http://127.0.0.1:{config['port']}"
        self.pipes = Pipelines(self.client, self.project, config, base)
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "DramaBridge/1.0"

    # ---------------------------------------------------------------- 路由
    ROUTES = [
        ("GET", re.compile(r"^/drama/v1/health/?$"), "do_health"),
        ("GET", re.compile(r"^/drama/v1/openapi\.json/?$"), "do_openapi"),
        ("POST", re.compile(r"^/drama/v1/characters/?$"), "do_characters"),
        ("POST", re.compile(r"^/drama/v1/scenes/?$"), "do_scenes"),
        ("POST", re.compile(r"^/drama/v1/shots/?$"), "do_shots"),
        ("POST", re.compile(r"^/drama/v1/shots/plan/?$"), "do_plan"),
        ("POST", re.compile(r"^/drama/v1/videos/?$"), "do_videos"),
        ("POST", re.compile(r"^/drama/v1/edits/?$"), "do_edits"),
        ("POST", re.compile(r"^/drama/v1/film/?$"), "do_film"),
        ("GET", re.compile(r"^/drama/v1/film/?$"), "do_film_status"),
        ("GET", re.compile(r"^/drama/v1/tasks/(?P<task_id>[A-Za-z0-9_]+)/?$"), "do_task"),
        ("GET", re.compile(r"^/drama/v1/storyboard/?$"), "do_storyboard"),
        ("POST", re.compile(r"^/drama/v1/storyboard/?$"), "do_storyboard_save"),
        ("POST", re.compile(r"^/drama/v1/mcp/?$"), "do_mcp"),
        ("GET", re.compile(r"^/drama/v1/mcp/?$"), "do_mcp_stream"),
        ("DELETE", re.compile(r"^/drama/v1/mcp/?$"), "do_mcp_close"),
        ("GET", re.compile(r"^/files/(?P<kind>assets|output)/(?P<rel>.+)$"), "do_file"),
        ("GET", re.compile(r"^/?$"), "do_health"),
    ]

    def log_message(self, fmt, *args):  # 精简日志
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # -------------------------------------------------------------- 工具
    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length) if length else b""
        self._consumed = True  # 请求体读走了，_send 不用再替它收拾
        if not raw.strip():
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def handle_one_request(self):
        self._consumed = False  # 同一条连接上的请求共用一个 Handler 实例，标记要按请求重置
        super().handle_one_request()

    def _consume(self) -> None:
        """回话之前，把没读的请求体处理掉。HTTP/1.1 默认复用连接（经 cpolar 到本机这一段就是复用的）：
        被拒的请求（没带密钥、没有这个接口）没读请求体就回了话，留在连接里的那一段会被当成下一个请求的开头，
        下一个请求就成了 400 / 501。能读的就读掉，连接照常复用；读不了的（分块传输、过大）回完这一条就关连接。"""
        if getattr(self, "_consumed", False) or self.close_connection:
            return
        self._consumed = True
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY or "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self.close_connection = True
        elif length:
            self.connection.settimeout(60)  # 对方迟迟不把请求体发完，就不等了
            try:
                self.rfile.read(length)
            except OSError:
                self.close_connection = True
            finally:
                self.connection.settimeout(None)

    def _send(self, status: int, payload, content_type: str = "application/json; charset=utf-8",
              extra: dict | None = None):
        if isinstance(payload, (dict, list)):
            payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        elif isinstance(payload, str):
            payload = payload.encode("utf-8")
        self._consume()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        if self.close_connection and self.request_version != "HTTP/1.0":
            self.send_header("Connection", "close")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(payload)

    def _authorized(self) -> bool:
        expected = self.server.config.get("api_key") or ""
        if not expected:
            return True
        return self.headers.get("X-API-Key") == expected

    # 插件节点默认 2 分钟超时，在扣子里可以把单个节点的超时调到 10 分钟，
    # 所以 wait 最多允许 560 秒：一次调用直接等到出结果，省掉工作流里的轮询循环。
    MAX_WAIT = 560.0

    def _wait_seconds(self, body: dict, default: float = 0.0) -> float:
        query = parse_qs(urlparse(self.path).query)
        raw = body.get("wait", (query.get("wait") or [default])[0])
        try:
            return max(0.0, min(self.MAX_WAIT, float(raw)))
        except (TypeError, ValueError):
            return default

    # -------------------------------------------------------------- 分发
    def do_OPTIONS(self):
        self._send(204, b"", extra={"Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
                                    "Access-Control-Allow-Headers": "Content-Type, X-API-Key"})

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def _dispatch(self, method: str):
        path = urlparse(self.path).path
        for verb, pattern, name in self.ROUTES:
            if verb != method:
                continue
            match = pattern.match(path)
            if not match:
                continue
            try:
                if not path.startswith("/files/") and name != "do_health" and name != "do_openapi" \
                        and not self._authorized():
                    self._send(401, {"code": 401, "msg": "X-API-Key 不正确"})
                    return
                getattr(self, name)(match)
            except ValueError as exc:
                self._send(400, {"code": 400, "msg": str(exc)})
            except BrokenPipeError:
                pass
            except Exception as exc:  # 把原因带回，方便在扣子的插件调试页直接看到
                traceback.print_exc()
                self._send(500, {"code": 500, "msg": f"{type(exc).__name__}: {exc}"})
            return
        self._send(404, {"code": 404, "msg": f"没有这个接口: {method} {path}"})

    # ------------------------------------------------------------ 处理器
    def do_health(self, match):
        comfy_ok = self.server.client.ping()
        self._send(200, {"ok": True, "comfy": comfy_ok, "comfy_url": self.server.config["comfy_url"],
                         "version": "1.0"})

    def do_openapi(self, match):
        """插件文档。把 servers[0].url 换成本服务配置的公网地址，
        这样在扣子里直接填「https://你的隧道/drama/v1/openapi.json」导入即可，不用手改文件。"""
        schema = {**self.server.plugin_schema}
        base = self.server.config.get("public_base_url") or ""
        if base:
            schema["servers"] = [{"url": base.rstrip("/")}]
        self._send(200, json.dumps(schema, ensure_ascii=False).encode("utf-8"),
                   content_type="application/json; charset=utf-8")

    @staticmethod
    def _validate(kind: str, body: dict) -> None:
        """提交时就校验必填项，让错误以 400 立刻返回，而不是等异步任务跑起来才暴露。"""
        rules = {
            "character": lambda: (body.get("character") or {}).get("id") or body.get("id"),
            "scene": lambda: (body.get("scene") or {}).get("id") or body.get("id"),
            "shot": lambda: (body.get("shot") or {}).get("shot_id") or body.get("shot"),
            "video": lambda: body.get("image"),
            "edit": lambda: body.get("prompt"),
        }
        messages = {"character": "角色卡缺少 id（形如 CHAR_001）", "scene": "场景卡缺少 id（形如 SCN_001）",
                    "shot": "缺少分镜 shot 对象", "video": "缺少关键帧 image（URL / 路径 / 文件名）",
                    "edit": "缺少修改指令 prompt（如：去掉画面里室内的雨丝）"}
        if kind == "film":
            Handler._film_params(body)  # 只做校验，规范化在提交时做
            return
        if kind in rules and not rules[kind]():
            raise ValueError(messages[kind])

    @staticmethod
    def _film_params(body: dict) -> dict:
        """出片的入参：集号、镜号规范化（只认字母数字下划线，空的丢掉）。不合规定的抛 ValueError。"""
        body = dict(body)
        body["ep"] = safe_id(body.get("ep"), "EP01")
        body["shots"] = ",".join(safe_id(sid, "") for sid in str(body.get("shots") or "").split(",") if sid.strip())
        return body

    def _busy_message(self, kind: str) -> str | None:
        """出片占着显卡和队列（一个多小时），别的生成任务排不到。该拒绝时返回要说的话，不忙返回 None。"""
        running = self.server.store.active("film")
        if not running:
            return None
        task = running[0]
        if kind == "film":
            return f"已经有出片任务在跑（任务 {task['task_id']}，{task['params'].get('ep')}），用 get_film 查它的进度"
        if kind == "storyboard":
            return f"正在出片（任务 {task['task_id']}）：出片中途换分镜表，后面的配音和成片会对不上，等它结束再保存"
        return (f"正在出片（任务 {task['task_id']}）：出片期间显卡和对口型的实验环境都被占着，"
                f"出图、出视频的请求等它结束再提交")

    def _submit(self, kind: str, runner, prepare=None):
        body = self._body()
        self._validate(kind, body)
        if prepare:
            body = prepare(body)
        busy = self._busy_message(kind)
        if busy:
            self._send(409, {"code": 409, "msg": busy})
            return
        wait = self._wait_seconds(body)
        job = self.server.store.submit(kind, body, runner)
        if wait:
            job = self.server.store.wait(job["task_id"], wait) or job
        self._send(202 if job["status"] not in (DONE, ERROR) else 200, task_view(job))

    def do_characters(self, match):
        self._submit("character", lambda job: self.server.pipes.character(job, job["params"]))

    def do_scenes(self, match):
        self._submit("scene", lambda job: self.server.pipes.scene(job, job["params"]))

    def do_shots(self, match):
        self._submit("shot", lambda job: self.server.pipes.shot(job, job["params"]))

    def do_videos(self, match):
        self._submit("video", lambda job: self.server.pipes.video(job, job["params"]))

    def do_edits(self, match):
        self._submit("edit", lambda job: self.server.pipes.edit(job, job["params"]))

    def do_film(self, match):
        self._submit("film", lambda job: self.server.pipes.film(job, job["params"]), prepare=self._film_params)

    def do_film_status(self, match):
        """最近一次出片任务。不带 task_id 也能查：在扣子里问「成片好了吗」打的就是这个接口。
        服务重启之后内存里没有任务记录了，就拿磁盘上的出片记录顶上（成片文件还在才算）。"""
        query = parse_qs(urlparse(self.path).query)
        ep = safe_id((query.get("ep") or ["EP01"])[0], "EP01")
        job = self.server.store.latest("film", lambda item: (item["params"].get("ep") or "EP01") == ep)
        if job is None:
            saved = self.server.pipes.last_film(ep)
            if saved is None:
                self._send(404, {"code": 404, "msg": f"{ep} 还没有提交过出片任务"})
                return
            self._send(200, task_view(saved))
            return
        job = self.server.store.wait(job["task_id"], self._wait_seconds({}, default=0.0)) or job
        self._send(200, task_view(job))

    def do_plan(self, match):
        self._send(200, self.server.pipes.plan(self._body()))

    def do_task(self, match):
        wait = self._wait_seconds({}, default=0.0)
        job = self.server.store.wait(match.group("task_id"), wait)
        if job is None:
            self._send(404, {"code": 404, "msg": "任务不存在"})
            return
        self._send(200, task_view(job))

    def do_storyboard(self, match):
        """分镜表和资产现状（只读）。"""
        query = parse_qs(urlparse(self.path).query)
        ep = safe_id((query.get("ep") or ["EP01"])[0], "EP01")
        try:
            self._send(200, self.server.pipes.storyboard(ep))
        except LookupError as exc:
            self._send(404, {"code": 404, "msg": str(exc)})

    def do_storyboard_save(self, match):
        busy = self._busy_message("storyboard")
        if busy:
            self._send(409, {"code": 409, "msg": busy})
            return
        self._send(200, self.server.pipes.save_storyboard(self._body()))

    def do_file(self, match):
        kind, rel = match.group("kind"), unquote(match.group("rel"))
        base = (self.server.pipes.root / kind).resolve()
        target = (base / rel).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            self._send(404, {"code": 404, "msg": "文件不存在"})
            return
        types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                 ".webp": "image/webp", ".mp4": "video/mp4", ".mp3": "audio/mpeg",
                 ".wav": "audio/wav", ".json": "application/json; charset=utf-8",
                 ".srt": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8"}
        self._send(200, target.read_bytes(), content_type=types.get(target.suffix.lower(),
                                                                    "application/octet-stream"))

    # ------------------------------------------------------------ MCP
    def do_mcp(self, match):
        """MCP 的 Streamable HTTP 入口：一条 JSON-RPC 消息（或一批）进来，回一条（通知不回）。
        无状态：不发会话 ID，每次调用自己带全上下文。"""
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length) if length else b""
        self._consumed = True
        try:
            message = json.loads(raw.decode("utf-8")) if raw.strip() else None
        except ValueError:
            self._send(200, mcp.error(None, -32700, "JSON 解析失败"))
            return
        batch = isinstance(message, list)
        replies = [reply for reply in (self._mcp_one(item) for item in (message if batch else [message])) if reply]
        if not replies:  # 只有通知：按协议不回内容
            self._send(202, b"")
        else:
            self._send(200, replies if batch else replies[0])

    def _mcp_one(self, message) -> dict | None:
        if not isinstance(message, dict) or "jsonrpc" not in message:
            return mcp.error(None, -32600, "无效的请求")
        if "id" not in message:
            return None  # 通知：不用回
        method, params = message.get("method"), message.get("params") or {}
        try:
            if method == "initialize":
                return mcp.result(message["id"], mcp.initialize(params))
            if method == "ping":
                return mcp.result(message["id"], {})
            if method == "tools/list":
                return mcp.result(message["id"], {"tools": mcp.tools(self.server.plugin_schema)})
            if method == "tools/call":
                return mcp.result(message["id"], self._mcp_call(params))
        except mcp.RpcError as exc:
            return mcp.error(message["id"], exc.code, str(exc))
        return mcp.error(message["id"], -32601, f"不支持的方法: {method}")

    def _mcp_call(self, params: dict) -> dict:
        name, arguments = params.get("name"), params.get("arguments") or {}
        found = mcp.operations(self.server.plugin_schema).get(name)
        if found is None:
            raise mcp.RpcError(-32602, f"没有这个工具: {name}")
        verb, path, op = found
        method, path, body = mcp.request(op, verb, path, arguments,
                                         max_wait=float(self.server.config.get("mcp_max_wait", MCP_MAX_WAIT)))
        return mcp.call_result(*self._loopback(method, path, body))

    def _loopback(self, method: str, path: str, body: dict) -> tuple[int, dict]:
        """在进程里调自己的 REST 接口：MCP 工具和扣子插件走的是同一条路，校验、409、鉴权都不用再写一遍。"""
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if method == "POST" else None
        host = self.server.server_address[0]
        req = urllib.request.Request(
            f"http://{host if host not in ('0.0.0.0', '', '::') else '127.0.0.1'}:{self.server.server_address[1]}{path}",
            data=data, method=method,
            headers={"Content-Type": "application/json", "X-API-Key": self.server.config.get("api_key") or ""})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 回环地址不走代理
        try:
            with opener.open(req, timeout=self.MAX_WAIT + 120) as resp:
                return resp.status, json.loads(resp.read() or b"{}")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}")

    def do_mcp_stream(self, match):
        self._send(405, {"code": 405, "msg": "本服务不开 SSE 长连接：请求直接 POST 过来"})

    def do_mcp_close(self, match):
        self._send(200, b"")  # 无状态，没有会话可关


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 桥接服务")
    parser.add_argument("--config", default=str(HERE / "config.json"))
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--mock", action="store_true", help="用假客户端，不连 ComfyUI")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    if config.get("project_root") in (".", "", None):  # "." 指项目根目录（bridge 的上一级）
        config["project_root"] = str(Path(args.config).resolve().parent.parent)
    if args.host:
        config["host"] = args.host
    if args.port:
        config["port"] = args.port
    config["config_path"] = str(Path(args.config).resolve())  # 出片任务拉起命令行工具时，让它们用同一份配置
    server = DramaServer((config["host"], config["port"]), config, mock=args.mock)
    comfy_ok = server.client.ping()
    print(f"桥接服务已启动  http://{config['host']}:{config['port']}"
          f"   公网前缀: {config['public_base_url'] or '(未配置)'}"
          f"   ComfyUI: {config['comfy_url']} ({'已连接' if comfy_ok else '未连接'})"
          f"   鉴权: {'已开启' if config['api_key'] else '未设置 api_key'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
