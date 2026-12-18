# -*- coding: utf-8 -*-
"""
ComfyUI 的假客户端：不加载任何模型，立刻返回占位图。

用途：模型还没下完、或者只想验证桥接服务与扣子的对接时，先把整条流程跑通。
    python bridge/server.py --mock
"""
from __future__ import annotations

import struct
import time
import uuid
import zlib
from pathlib import Path

from comfy_client import ComfyClient


def _png(width: int, height: int, rgb: tuple[int, int, int] = (200, 200, 200)) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class MockComfy(ComfyClient):
    def __init__(self, delay: float = 0.3):
        super().__init__("mock://comfy")
        self.delay = delay
        self._entries: dict[str, tuple[float, dict]] = {}
        self.graphs: list[dict] = []

    def ping(self) -> bool:
        return True

    def system_stats(self) -> dict:
        return {"system": {"comfyui_version": "mock"}}

    def upload_image(self, file_path: str, subfolder: str = "bridge", overwrite: bool = True,
                     upload_type: str = "input") -> dict:
        return {"name": Path(file_path).name, "subfolder": subfolder, "type": upload_type}

    def queue(self, graph: dict, prompt_id: str | None = None) -> str:
        prompt_id = prompt_id or uuid.uuid4().hex
        self.graphs.append(graph)
        width = height = None
        for node in graph.values():
            inputs = node.get("inputs") or {}
            if node["class_type"] == "ImageScale" and width is None:
                width, height = int(inputs["width"]), int(inputs["height"])
            elif node["class_type"] == "EmptyImage" and width is None:
                width, height = int(inputs["width"]), int(inputs["height"])
        outputs = {}
        for node_id, node in graph.items():
            if node["class_type"] == "SaveImage":
                prefix = node["inputs"]["filename_prefix"]
                outputs[node_id] = {"images": [{"filename": f"{prefix}_00001_.png",
                                                "subfolder": "", "type": "output"}]}
            elif node["class_type"] == "SaveVideo":
                outputs[node_id] = {"videos": [{"filename": node["inputs"]["filename_prefix"] + "_00001.mp4",
                                                "subfolder": "", "type": "output"}]}
            elif node["class_type"] == "SaveAudio":
                outputs[node_id] = {"audio": [{"filename": node["inputs"]["filename_prefix"] + "_00001.mp3",
                                               "subfolder": "", "type": "output"}]}
        entry = {"prompt_id": prompt_id, "outputs": outputs,
                 "status": {"status_str": "success", "completed": True, "messages": []},
                 "_size": (width or 720, height or 1280)}
        self._entries[prompt_id] = (time.time() + self.delay, entry)
        return prompt_id

    def history(self, prompt_id: str) -> dict | None:
        item = self._entries.get(prompt_id)
        if not item or time.time() < item[0]:
            return None
        return item[1]

    def view(self, filename: str, subfolder: str = "", file_type: str = "output") -> bytes:
        entry = next((e for _, e in self._entries.values()
                      if any(filename in f.get("filename", "")
                             for out in e["outputs"].values()
                             for files in out.values() for f in files)), None)
        width, height = (entry or {}).get("_size", (720, 1280))
        if filename.endswith((".mp4", ".mp3", ".wav")):
            return b"\x00" * 4096
        return _png(width, height)
