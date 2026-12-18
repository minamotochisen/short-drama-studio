# -*- coding: utf-8 -*-
"""
ComfyUI HTTP API 的最小客户端（只依赖标准库）。

覆盖桥接服务需要的全部能力：
  system_stats / object_info / upload_image / queue / history / view / wait / interrupt

用法:
    from comfy_client import ComfyClient
    client = ComfyClient("http://127.0.0.1:8188")
    prompt_id = client.queue(graph)            # graph 为 API 格式工作流 (dict)
    entry = client.wait(prompt_id, timeout=600)
"""
from __future__ import annotations

import json
import mimetypes
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterable


class ComfyError(RuntimeError):
    """ComfyUI 返回了错误（校验失败、节点不存在、执行报错等）。"""

    def __init__(self, message: str, status: Any = None, details: Any = None):
        super().__init__(message)
        self.status = status
        self.details = details


class ComfyClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.client_id = str(uuid.uuid4())

    # ------------------------------------------------------------------ 基础
    def _request(self, path: str, data: bytes | None = None, headers: dict | None = None,
                 timeout: float | None = None) -> Any:
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                body = resp.read()
                ctype = resp.headers.get("Content-Type", "")
                if "application/json" in ctype:
                    return json.loads(body)
                return body
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                payload = json.loads(body)
            except ValueError:
                payload = body
            raise ComfyError(f"HTTP {exc.code} on {path}", status=exc.code, details=payload) from exc
        except urllib.error.URLError as exc:
            raise ComfyError(f"无法连接 ComfyUI ({self.base_url}): {exc.reason}") from exc

    def ping(self) -> bool:
        try:
            self._request("/system_stats", timeout=5)
            return True
        except ComfyError:
            return False

    def system_stats(self) -> dict:
        return self._request("/system_stats")

    # ----------------------------------------------------------- 节点定义
    def object_info(self, class_name: str | None = None) -> dict:
        """返回节点定义。传 class_name 只取一个节点，否则取全部（体积较大，建议缓存）。"""
        path = f"/object_info/{urllib.parse.quote(class_name)}" if class_name else "/object_info"
        return self._request(path, timeout=120)

    # --------------------------------------------------------------- 提交
    def upload_image(self, file_path: str, subfolder: str = "bridge", overwrite: bool = True,
                     upload_type: str = "input") -> dict:
        """上传到 ComfyUI 的 input 目录，LoadImage 节点用返回的 name 引用它。"""
        import os
        filename = os.path.basename(file_path)
        mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        boundary = "----ComfyBridge" + uuid.uuid4().hex
        with open(file_path, "rb") as fh:
            payload = fh.read()
        parts = []
        for name, value in (("subfolder", subfolder), ("overwrite", str(overwrite).lower()),
                             ("type", upload_type)):
            parts.append(
                (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").encode()
            )
        parts.append(
            (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
             f"Content-Type: {mime}\r\n\r\n").encode() + payload + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        body = b"".join(parts)
        return self._request(
            "/upload/image", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )

    def queue(self, graph: dict, prompt_id: str | None = None) -> str:
        """提交 API 格式工作流。校验失败会抛 ComfyError，details 里有逐节点的错误。"""
        prompt_id = prompt_id or str(uuid.uuid4())
        body = json.dumps({"prompt": graph, "client_id": self.client_id,
                           "prompt_id": prompt_id}).encode("utf-8")
        result = self._request("/prompt", data=body,
                               headers={"Content-Type": "application/json"})
        return result.get("prompt_id", prompt_id)

    def queue_status(self) -> dict:
        return self._request("/queue")

    def interrupt(self) -> dict:
        return self._request("/interrupt", data=b"{}",
                             headers={"Content-Type": "application/json"})

    # ------------------------------------------------------------- 查询结果
    def history(self, prompt_id: str) -> dict | None:
        data = self._request(f"/history/{urllib.parse.quote(prompt_id)}")
        return data.get(prompt_id)

    def view(self, filename: str, subfolder: str = "", file_type: str = "output") -> bytes:
        query = urllib.parse.urlencode({"filename": filename, "subfolder": subfolder,
                                        "type": file_type})
        return self._request(f"/view?{query}", timeout=300)

    def wait(self, prompt_id: str, timeout: float = 900.0, poll: float = 1.0,
             on_tick: Callable[[dict], None] | None = None) -> dict:
        """轮询 /history 直到任务完成。返回 history 条目（含 outputs 与 status）。"""
        deadline = time.time() + timeout
        while True:
            entry = self.history(prompt_id)
            if entry is not None:
                return entry
            if time.time() > deadline:
                raise ComfyError(f"等待任务 {prompt_id} 超时 ({timeout:.0f}s)")
            if on_tick:
                on_tick(self.queue_status())
            time.sleep(poll)

    def iter_outputs(self, entry: dict, keys: Iterable[str] = ("images", "gifs", "videos")) -> list[dict]:
        """从 history 条目里收集所有输出文件描述 [{filename, subfolder, type, node_id}]。"""
        found = []
        for node_id, out in (entry.get("outputs") or {}).items():
            for key in keys:
                for item in out.get(key) or []:
                    found.append({"node_id": node_id, "kind": key,
                                  "filename": item["filename"],
                                  "subfolder": item.get("subfolder", ""),
                                  "type": item.get("type", "output")})
        return found

    def download_outputs(self, entry: dict) -> list[tuple[dict, bytes]]:
        return [(item, self.view(item["filename"], item["subfolder"], item["type"]))
                for item in self.iter_outputs(entry)]
