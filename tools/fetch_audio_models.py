# -*- coding: utf-8 -*-
"""把机器听觉要用的模型下载到各自的新目录里。下载来的文件按「不可信」对待：脚本放在别的目录，路径当参数传，用 -I 运行。

    .venv\\Scripts\\python.exe -I tools\\fetch_audio_models.py

只取配置和 safetensors 权重，不要 pickle 格式的 .bin；大文件下完对一下 sha256。模型走 hf-mirror.com（huggingface.co 在这台机器上超时）。"""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = [
    # AudioSet 标签模型（AST，346MB）：527 类声音，给每一镜打标签
    ("MIT/ast-finetuned-audioset-10-10-0.4593", "ast"),
    # Whisper 语音识别（290MB）：把台词听写出来
    ("openai/whisper-base", "whisper-base"),
]
WANTED = (".json", ".txt", ".safetensors")


def listing(repo: str, endpoint: str) -> list[dict]:
    with urllib.request.urlopen(f"{endpoint}/api/models/{repo}?blobs=true", timeout=90) as resp:
        return json.load(resp)["siblings"]


def fetch(url: str, dest: Path, sha256: str | None) -> None:
    part = dest.with_name(dest.name + ".part")
    digest, size = hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=600) as resp, open(part, "wb") as out:
        while chunk := resp.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
            out.write(chunk)
    if sha256 and digest.hexdigest() != sha256:
        part.unlink()
        raise RuntimeError(f"{dest.name} 下坏了：sha256 对不上")
    part.replace(dest)
    print(f"    {dest.name}  {size / 1e6:.0f} MB", flush=True)


def main() -> int:
    endpoint = sys.argv[1] if len(sys.argv) > 1 else "https://hf-mirror.com"
    for repo, folder in MODELS:
        target = ROOT / "models" / "audio" / folder
        target.mkdir(parents=True, exist_ok=True)
        print(repo, flush=True)
        for item in listing(repo, endpoint):
            name = item["rfilename"]
            if not name.endswith(WANTED):
                continue
            dest = target / name
            if dest.exists() and dest.stat().st_size:
                print(f"    {name}：已经有了")
                continue
            started = time.time()
            try:
                fetch(f"{endpoint}/{repo}/resolve/main/{name}", dest, (item.get("lfs") or {}).get("oid"))
            except Exception as exc:
                dest.with_name(dest.name + ".part").unlink(missing_ok=True)
                print(f"    {name}：没下下来（{type(exc).__name__}: {exc}）", flush=True)
                return 1
            print(f"      用了 {time.time() - started:.0f} 秒", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
