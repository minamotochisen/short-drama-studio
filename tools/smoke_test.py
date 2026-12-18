# -*- coding: utf-8 -*-
"""
桥接服务冒烟测试：把扣子插件（REST 接口）和 TRAE 轻量版（MCP）会调用的每个接口都打一遍。

    python tools/smoke_test.py                   # 默认：在临时目录里起一个假服务端，跑完自动清理
    python tools/smoke_test.py --base http://127.0.0.1:8190 --config bridge/config.json   # 打已经在跑的服务（只读）

默认模式把 assets/ 和人脸模型复制到临时目录，不碰真实的 assets/ 和 output/，也不需要 ComfyUI。
--base 模式只跑不写文件的检查：出图、出片那些会在真实的 assets/ 里生成东西，只对着沙箱跑。
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def chain_on_one_connection(base: str, requests: list[tuple[str, dict]]) -> list[int]:
    """同一条 TCP 连接上依次发几个 POST（都带请求体），返回各自的状态码。
    服务端回话前要是没把被拒请求的请求体读走，留在连接里的那段 JSON 会顶坏下一个请求（400 / 501）。
    call() 每次新建连接，查不出这个；经 cpolar 到本机这一段是复用连接的，所以要特意连着发。"""
    target = urlparse(base)
    make = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
    conn = make(target.netloc, timeout=120)
    statuses = []
    try:
        for path, headers in requests:
            conn.request("POST", path, body=json.dumps({"shot": {"shot_id": "S01"}}, ensure_ascii=False).encode("utf-8"),
                         headers=headers)
            resp = conn.getresponse()
            resp.read()
            statuses.append(resp.status)
    finally:
        conn.close()
    return statuses

ROOT = Path(__file__).resolve().parents[1]
SANDBOX_KEY = "smoke-test-key"


def call(base: str, method: str, path: str, body: dict | None = None, key: str | None = None,
         raw: bool = False):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=200) as resp:
            payload = resp.read()
            return resp.status, (payload if raw else json.loads(payload or b"{}"))
    except urllib.error.HTTPError as exc:
        payload = exc.read()
        try:
            return exc.code, json.loads(payload or b"{}")
        except ValueError:  # 隧道那一层偶发的错误页（502 之类）是 HTML：带上状态码和开头几行，让检查项报 FAIL，而不是脚本崩掉
            return exc.code, {"msg": payload[:200].decode("utf-8", "replace").strip()}


# ---------------------------------------------------------------- 沙箱

def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_sandbox(port: int) -> Path:
    """临时项目目录：资产卡、分镜表、人脸模型各复制一份，服务端往这里写。"""
    sandbox = Path(os.environ.get("TEMP", str(ROOT / "output"))) / f"drama-smoke-{port}"
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True)
    shutil.copytree(ROOT / "assets", sandbox / "assets")
    if (ROOT / "models" / "qa").exists():
        (sandbox / "models").mkdir()
        shutil.copytree(ROOT / "models" / "qa", sandbox / "models" / "qa")
    base = f"http://127.0.0.1:{port}"
    config = {"comfy_url": "mock", "host": "127.0.0.1", "port": port, "api_key": SANDBOX_KEY,
              "public_base_url": base, "project_root": str(sandbox), "workers": 1}
    (sandbox / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return sandbox


def start_sandbox_server(sandbox: Path, port: int) -> subprocess.Popen:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    log = open(sandbox / "server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "bridge" / "server.py"), "--config", str(sandbox / "config.json"),
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 40
    while time.time() < deadline:
        if proc.poll() is not None:
            log.flush()
            raise RuntimeError("沙箱服务端启动失败：\n" + (sandbox / "server.log").read_text(encoding="utf-8"))
        try:
            status, body = call(base, "GET", "/drama/v1/health")
            if status == 200:
                return proc
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(0.4)
    raise RuntimeError("沙箱服务端 40 秒内没有就绪")


def stop_sandbox(proc: subprocess.Popen, sandbox: Path | None = None) -> None:
    """停掉沙箱服务端；给了 sandbox 才连目录一起删（中途重启服务时不删）。"""
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)
    if sandbox is None:
        return
    for attempt in range(5):  # Windows 上文件句柄释放有延迟
        try:
            shutil.rmtree(sandbox)
            return
        except OSError:
            time.sleep(0.5)


# ---------------------------------------------------------------- 检查项

def run_checks(base: str, key: str | None, shots: list[dict], wait: float, readonly: bool = False,
               restart=None, sandbox: Path | None = None) -> int:
    """readonly=True（打已经在跑的真实服务）时只跑不写文件的检查：真实资产里的角色定妆图、场景底图可不能被测试覆盖掉。"""
    results = []

    def check(name: str, ok, detail: str = ""):
        results.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))

    status, body = call(base, "GET", "/drama/v1/health")
    check("健康检查", status == 200 and body.get("ok") is True, f"comfy={body.get('comfy')}")

    if key:
        status, _ = call(base, "POST", "/drama/v1/shots/plan", body={})
        check("缺少 X-API-Key 时拒绝 (401)", status == 401, str(status))
        json_type = {"Content-Type": "application/json"}
        statuses = chain_on_one_connection(base, [
            ("/drama/v1/shots/plan", json_type),                              # 没带密钥 → 401
            ("/drama/v1/nope", {**json_type, "X-API-Key": key}),              # 没有这个接口 → 404
            ("/drama/v1/shots/plan", {**json_type, "X-API-Key": key})])       # 正常 → 200
        check("被拒的请求（没带密钥、没有这个接口）不顶坏同一条连接上的下一个请求",
              statuses == [401, 404, 200], "、".join(map(str, statuses)))

    shot = shots[3]
    status, body = call(base, "POST", "/drama/v1/shots/plan", body={"shot": shot}, key=key)
    check("提示词编译 /shots/plan", status == 200 and body.get("shot_id") == shot["shot_id"]
          and len(body.get("refs", [])) >= 1, f"refs={[r['key'] for r in body.get('refs', [])]}")

    no_face = next((s for s in shots if s.get("no_face")), None)
    if no_face:
        status, body = call(base, "POST", "/drama/v1/shots/plan", body={"shot": no_face}, key=key)
        keys = [r["key"] for r in body.get("refs", [])]
        check("无人脸镜头：只挂场景空镜，不挂人物参考",
              status == 200 and keys and all(k.startswith("scene:") for k in keys)
              and "不出现任何人的头部" in body.get("prompt", ""), f"refs={keys}")

    def generation_checks() -> str:
        """会生成东西的那一段：往 assets/ 和 output/ 里写文件，所以只对着沙箱跑（打真实服务时是只读模式）。返回一张关键帧的地址。"""
        status, body = call(base, "POST", "/drama/v1/characters",
                            body={"id": "CHAR_001", "with_turnaround": False, "with_expressions": False,
                                  "wait": wait}, key=key)
        ok = status == 200 and body.get("finished") and body.get("status") == "done" and body.get("image_url")
        check("角色资产包 /characters (wait)", bool(ok),
              f"status={body.get('status')} image_url={body.get('image_url', '')[:70]} err={body.get('error')}")

        status, body = call(base, "POST", "/drama/v1/scenes",
                            body={"id": shot.get("scene_id", "SCN_001"), "wait": wait}, key=key)
        check("场景空镜 /scenes (wait)", status == 200 and body.get("status") == "done" and body.get("image_url"),
              f"status={body.get('status')} err={body.get('error')}")

        status, body = call(base, "POST", "/drama/v1/shots", body={"shot": shot, "seed": 424242}, key=key)
        task_id = body.get("task_id")
        check("提交关键帧 /shots 立刻返回 task_id", status in (200, 202) and bool(task_id),
              f"status={body.get('status')}")
        status, body = call(base, "GET", f"/drama/v1/tasks/{task_id}?wait={wait}", key=key)
        ok = status == 200 and body.get("finished") and body.get("image_url")
        check("长轮询 /tasks/{id} 直到完成", bool(ok),
              f"status={body.get('status')} elapsed={body.get('elapsed_sec')}s url={body.get('image_url', '')[:60]}")
        shot_url = body.get("image_url", "")
        check("任务视图带质检字段", body.get("qa_status") in ("pass", "fail", "skip")
              and isinstance(body.get("result_json"), str), f"qa_status={body.get('qa_status')}")

        if no_face:
            status, body = call(base, "POST", "/drama/v1/shots", body={"shot": no_face, "wait": wait}, key=key)
            check("无人脸镜头 /shots：质检不判不合格",
                  status == 200 and body.get("finished") and body.get("status") == "done"
                  and body.get("qa_status") in ("pass", "skip"), f"qa_status={body.get('qa_status')}")

        status, body = call(base, "POST", "/drama/v1/edits",
                            body={"shot": shot, "prompt": "去掉画面里室内的雨丝", "seed": 424243, "wait": wait}, key=key)
        check("局部返工 /edits (wait)：另存新版本并重做质检",
              status == 200 and body.get("finished") and body.get("status") == "done"
              and body.get("qa_status") in ("pass", "fail", "skip") and body.get("image_url"),
              f"qa_status={body.get('qa_status')}")
        status, body = call(base, "POST", "/drama/v1/edits", body={"shot": shot}, key=key)
        check("缺少修改指令时给出可读错误", status == 400 and "prompt" in str(body.get("msg")), f"http={status}")

        # 出片：假客户端模式下不连 ComfyUI、不联网，只拿刚才出的关键帧拼一段「动态剧照」。只给一个镜头，成片另存为预览
        status, body = call(base, "POST", "/drama/v1/film", body={"ep": "EP01", "shots": shot["shot_id"]}, key=key)
        submitted = status == 202 and body.get("kind") == "film" and bool(body.get("task_id"))
        check("提交出片 /film 立刻返回 task_id", submitted, f"http={status} status={body.get('status')}")
        if submitted and not body.get("finished"):
            status, body = call(base, "POST", "/drama/v1/storyboard", body={"ep": "EP01", "shots": [shot]}, key=key)
            if not call(base, "GET", "/drama/v1/film?ep=EP01", key=key)[1].get("finished"):  # 出片还没结束，这次拒绝才算数
                check("出片期间改分镜表被拒 (409)", status == 409 and "分镜表" in str(body.get("msg")), f"http={status}")
            status, body = call(base, "POST", "/drama/v1/shots", body={"shot": shot}, key=key)
            check("出片期间提交出图被拒 (409)：不会悄悄排到一个小时之后",
                  status == 409 and "出片" in str(body.get("msg")), f"http={status} msg={str(body.get('msg'))[:60]}")
        status, body = call(base, "GET", f"/drama/v1/film?ep=EP01&wait={wait}", key=key)
        ok = (status == 200 and body.get("finished") and body.get("status") == "done"
              and body.get("video_url") and (body.get("duration") or 0) > 1)
        check("按集号查出片任务 /film (GET)，拿到成片地址和时长", bool(ok),
              f"status={body.get('status')} elapsed={body.get('elapsed_sec')}s duration={body.get('duration')} "
              f"err={str(body.get('error'))[:120]}")
        if ok:
            path = body["video_url"].split(base.rstrip("/"), 1)[-1] if body["video_url"].startswith("http") else ""
            status, payload = call(base, "GET", path, raw=True)
            mp4 = isinstance(payload, bytes) and len(payload) > 10000 and b"ftyp" in payload[:16]
            check("成片文件能通过 /files/ 取回", status == 200 and mp4,
                  f"http={status} bytes={len(payload) if isinstance(payload, bytes) else payload}")
            check("出片任务带回提醒：只做了部分镜头时说明这是预览",
                  "预览" in str(body.get("warnings")) and isinstance(body.get("result_json"), str),
                  str(body.get("warnings"))[:60])
        status, body = call(base, "POST", "/drama/v1/film", body={"ep": "../x"}, key=key)
        check("集号里有路径分隔符时拒绝", status == 400, f"http={status}")
        status, body = call(base, "GET", "/drama/v1/film?ep=EP99", key=key)
        check("没提交过出片的集号返回 404", status == 404, str(status))
        if restart:
            restart()  # 服务重启之后内存里的任务记录没了：按集号来问，要能拿磁盘上的出片记录顶上
            status, body = call(base, "GET", "/drama/v1/film?ep=EP01", key=key)
            check("服务重启后按集号查出片：拿磁盘上的出片记录回答",
                  status == 200 and body.get("finished") and body.get("status") == "done"
                  and bool(body.get("video_url")) and "出片记录" in str(body.get("steps")),
                  f"http={status} status={body.get('status')}")
        return shot_url

    shot_url = generation_checks() if not readonly else ""

    status, body = call(base, "GET", "/drama/v1/tasks/nope", key=key)
    check("查询不存在的任务返回 404", status == 404)

    # 分镜表：Agent 自己驱动流程的时候，它得读得到现成的分镜、也存得下新写的
    status, body = call(base, "GET", "/drama/v1/storyboard?ep=EP01", key=key)
    check("读取分镜表 /storyboard (GET)：分镜、各镜现状、资产卡",
          status == 200 and len(body.get("shots", [])) == len(shots) and len(body.get("state", [])) == len(shots)
          and bool(body.get("characters")) and bool(body.get("scenes")),
          f"{len(body.get('shots', []))} 镜，角色卡 {len(body.get('characters', []))} 张")
    table = body.get("shots") if status == 200 else shots
    if not readonly:
        status, body = call(base, "POST", "/drama/v1/storyboard", body={"ep": "EP01", "shots": table}, key=key)
        check("原样存回分镜表 /storyboard (POST)：逐镜带回参考图排位",
              status == 200 and body.get("count") == len(table) and len(body.get("shots", [])) == len(table)
              and all("refs" in row and "warnings" in row for row in body.get("shots", [])),
              f"count={body.get('count')} err={str(body.get('msg'))[:60]}")
        status, body = call(base, "POST", "/drama/v1/storyboard",
                            body={"ep": "EP01", "shots": [{"shot_size": "近景"}]}, key=key)
        check("分镜表里没有镜号时拒绝", status == 400 and "shot_id" in str(body.get("msg")), f"http={status}")
        orphan = {"shot_id": "S01", "shot_size": "近景", "action": "抬头看天", "scene_id": "SCN_999",
                  "characters": [{"id": "CHAR_999"}], "line_type": "NONE"}
        status, body = call(base, "POST", "/drama/v1/storyboard", body={"ep": "EP77", "shots": [orphan]}, key=key)
        notes = " ".join(body.get("shots", [{}])[0].get("warnings", [])) if status == 200 else ""
        check("分镜表引用了还没生成的角色、场景时逐镜提醒",
              status == 200 and "CHAR_999" in notes and "SCN_999" in notes, notes[:120])
        status, body = call(base, "GET", "/drama/v1/storyboard?ep=EP77", key=key)
        stray = sorted(p.name for p in (sandbox / "assets").rglob("*_999")) if sandbox else []
        check("存过、读过上面这张表之后，磁盘上没有多出 CHAR_999 / SCN_999 的空目录",
              status == 200 and not stray, f"多出来的目录 {stray}" if stray else "")
    status, body = call(base, "GET", "/drama/v1/storyboard?ep=EP99", key=key)
    check("没有分镜表的集号返回 404", status == 404, str(status))

    status, body = call(base, "POST", "/drama/v1/characters", body={"character": {"name": "没有编号"}}, key=key)
    check("缺少角色 id 时给出可读错误", (status == 400) or (status in (200, 202) and body.get("finished")
          and body.get("status") == "error"), f"http={status} err={str(body.get('msg') or body.get('error'))[:60]}")

    if shot_url:
        path = shot_url.split(base.rstrip("/"), 1)[-1] if shot_url.startswith("http") else ""
        path = path.replace("http://127.0.0.1:8190", "")  # 扣子里看到的是公网前缀，测试时换成本机
        status, payload = call(base, "GET", path, raw=True)
        png = payload[:8] == b"\x89PNG\r\n\x1a\n" if isinstance(payload, bytes) else False
        check("通过 /files/ 取回图片", status == 200 and png, f"http={status} bytes={len(payload)}")

    status, _ = call(base, "GET", "/files/output/../../bridge/config.json", key=key)
    check("路径穿越被拦截", status == 404, str(status))

    status, body = call(base, "GET", "/drama/v1/openapi.json", raw=False)
    check("插件 OpenAPI 文档可访问", status == 200 and isinstance(body, dict) and "/drama/v1/shots" in body.get("paths", {})
          and "/drama/v1/edits" in body.get("paths", {}) and "/drama/v1/film" in body.get("paths", {})
          and set(body["paths"]["/drama/v1/film"]) == {"post", "get"}, str(status))

    # MCP：TRAE 轻量版（扣子更名之后）走的是这条路，工具和上面的 REST 接口是同一批
    def rpc(method: str, params: dict | None = None, notify: bool = False, request_key: str | None = ""):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if not notify:
            message["id"] = 7
        return call(base, "POST", "/drama/v1/mcp", body=message,
                    key=(key if request_key == "" else request_key) or None)

    def tool_text(body: dict) -> dict:
        return json.loads(body.get("result", {}).get("content", [{}])[0].get("text", "{}"))

    status, body = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                      "clientInfo": {"name": "smoke", "version": "0"}})
    hello = body.get("result", {})
    check("MCP 握手 initialize", status == 200 and hello.get("protocolVersion") == "2025-06-18"
          and "tools" in hello.get("capabilities", {}) and bool(hello.get("instructions")), str(status))
    status, body = rpc("tools/list")
    listed = body.get("result", {}).get("tools", [])
    _, spec = call(base, "GET", "/drama/v1/openapi.json")
    expected = [op["operationId"] for item in spec.get("paths", {}).values() for op in item.values()]
    get_film = next((tool for tool in listed if tool["name"] == "get_film"), {})
    check("MCP tools/list：和插件文档是同一批工具",
          status == 200 and [tool["name"] for tool in listed] == expected
          and "ep" in get_film.get("inputSchema", {}).get("properties", {}), f"{len(listed)} 个工具")
    status, body = rpc("tools/call", {"name": "plan_shot", "arguments": {"shot": shot}})
    text = tool_text(body) if status == 200 else {}
    check("MCP tools/call plan_shot", status == 200 and not body.get("result", {}).get("isError")
          and text.get("shot_id") == shot["shot_id"], str(text.get("error") or text.get("shot_id")))
    if not readonly:
        status, body = rpc("tools/call", {"name": "get_film", "arguments": {"ep": "EP01"}})
        text = tool_text(body) if status == 200 else {}
        check("MCP tools/call get_film：查询参数并入入参，结果里的 result 是对象，不带本机路径",
              status == 200 and not body.get("result", {}).get("isError") and text.get("finished")
              and bool(text.get("video_url")) and isinstance(text.get("result"), dict)
              and "local_path" not in text.get("result", {}) and "log" not in text.get("result", {})
              and ":\\\\" not in body.get("result", {}).get("content", [{}])[0].get("text", ""),
              f"status={text.get('status')}")
    status, body = rpc("tools/call", {"name": "get_storyboard", "arguments": {"ep": "EP01"}})
    text = tool_text(body) if status == 200 else {}
    check("MCP tools/call get_storyboard：分镜表原样带回",
          status == 200 and not body.get("result", {}).get("isError") and text.get("shots") == shots,
          f"{len(text.get('shots', []))} 镜")
    status, body = rpc("tools/call", {"name": "no_such_tool", "arguments": {}})
    check("MCP 调用不存在的工具：按协议报错 -32602", body.get("error", {}).get("code") == -32602, str(body.get("error")))
    status, body = rpc("tools/call", {"name": "create_character", "arguments": {"character": {"name": "没有编号"}}})
    text = tool_text(body) if status == 200 else {}
    check("MCP 工具出错时 isError 为 true，原因在 error 里",
          status == 200 and body.get("result", {}).get("isError") is True and "id" in str(text.get("error")),
          str(text.get("error"))[:60])
    status, body = rpc("notifications/initialized", {}, notify=True)
    check("MCP 通知不回内容 (202)", status == 202, str(status))
    status, body = rpc("resources/list")
    check("MCP 不认识的方法返回 -32601", body.get("error", {}).get("code") == -32601, str(body.get("error")))
    status, body = call(base, "GET", "/drama/v1/mcp", key=key)
    check("MCP 的 GET 返回 405（本服务不开 SSE 长连接）", status == 405, str(status))
    if key:
        status, _ = call(base, "POST", "/drama/v1/mcp", body={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        check("MCP 缺少 X-API-Key 时拒绝 (401)", status == 401, str(status))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="桥接服务冒烟测试")
    parser.add_argument("--base", help="已经在跑的服务地址（只跑不写文件的检查）；不填则在临时目录里自动起一个假服务端跑全部")
    parser.add_argument("--config", default=str(ROOT / "bridge" / "config.json"))
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--wait", type=float, default=120, help="长轮询秒数")
    args = parser.parse_args()

    shots = json.loads((ROOT / "assets" / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    if args.base:
        key = json.loads(Path(args.config).read_text(encoding="utf-8")).get("api_key") or None
        print(f"只读模式：打 {args.base}，不在真实的 assets/ 和 output/ 里生成东西\n")
        return run_checks(args.base.rstrip("/"), key, shots, args.wait, readonly=True)

    port = free_port()
    sandbox = make_sandbox(port)
    holder = [start_sandbox_server(sandbox, port)]

    def restart() -> None:
        stop_sandbox(holder[0])
        holder[0] = start_sandbox_server(sandbox, port)

    print(f"沙箱服务端 http://127.0.0.1:{port}  项目目录 {sandbox}\n")
    try:
        return run_checks(f"http://127.0.0.1:{port}", SANDBOX_KEY, shots, args.wait, restart=restart, sandbox=sandbox)
    finally:
        stop_sandbox(holder[0], sandbox)


if __name__ == "__main__":
    raise SystemExit(main())
