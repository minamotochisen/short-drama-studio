# -*- coding: utf-8 -*-
"""
配音：edge-tts（微软 Edge 朗读接口，免费，不需要 key）。

规则来自方法论：对白镜用说话角色的音色，旁白用旁白音色，无台词镜不配音。
台词时长会写进 manifest，成片时用来决定每镜的停留时间。

    python bridge/tts.py --ep EP01              # 按分镜表给整集配音
    python bridge/tts.py --list                 # 列出可用音色
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from project import data_root  # noqa: E402

CONFIG = Path(os.environ.get("DRAMA_CONFIG") or HERE / "config.json")  # 桥接服务拉起本工具时会指定配置

# 按性别给的默认音色；可以在 config.json 的 "voices" 里按角色 ID 覆盖
FEMALE = "zh-CN-XiaoxiaoNeural"
MALE = "zh-CN-YunxiNeural"
NARRATOR = "zh-CN-YunyangNeural"


def duration_of(path: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout.strip()
    return float(out) if out else 0.0


async def _synth(text: str, voice: str, rate: str, out: Path) -> None:
    import edge_tts  # 延迟导入：不配音时不需要这个依赖
    audio = bytearray()
    async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    if not audio:
        raise RuntimeError(f"没有合成出音频：{text!r}")
    out.write_bytes(audio)


def synthesize(text: str, out: Path, voice: str = FEMALE, rate: str = "+0%") -> float:
    """合成一句话，返回音频时长（秒）。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(_synth(text, voice, rate, out))
    return duration_of(out)


def voice_for(char_id: str | None, project, config: dict | None = None) -> str:
    voices = (config or {}).get("voices") or {}
    if char_id and char_id in voices:
        return voices[char_id]
    if char_id:
        card = project.character(char_id) or {}
        if card.get("gender") == "男":
            return MALE
        return FEMALE
    return voices.get("narrator") or NARRATOR


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 配音")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--shots", help="只给这些镜头配音，逗号分隔")
    parser.add_argument("--rate", default="+0%", help="语速，如 +10%%")
    parser.add_argument("--force", action="store_true", help="已有的配音也重新合成（默认：台词、音色、类型都没变就沿用）")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        asyncio.run(_list())
        return 0

    from project import Project
    project = Project(data_root())
    shots = json.loads((project.assets / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    only = set(filter(None, (args.shots or "").split(",")))
    out_dir = data_root() / "output" / args.ep / "audio"
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for shot in shots:
        if only and shot["shot_id"] not in only:
            continue
        line_type, text = shot.get("line_type") or "NONE", (shot.get("line_text") or "").strip()
        if line_type == "NONE" or not text:
            stale = out_dir / f"{shot['shot_id']}.mp3"
            if stale.exists():  # 这一镜不再有台词：以前配的音删掉，免得留在目录里像是还在用
                stale.unlink()
            manifest[shot["shot_id"]] = {"file": None, "duration": 0.0}
            continue
        # 画外音填了 speaker 就是这个角色的内心独白，用角色本人的音色；没填才是旁白
        speaker = shot.get("speaker")
        voice = voice_for(speaker, project, json.loads(CONFIG.read_text(encoding="utf-8")) if CONFIG.exists() else {})
        out = out_dir / f"{shot['shot_id']}.mp3"
        old = manifest.get(shot["shot_id"]) or {}
        if (not args.force and args.rate == "+0%" and out.exists() and old.get("file") == out.name
                and old.get("text") == text and old.get("voice") == voice and old.get("line_type") == line_type):
            # 沿用已有的配音。对口型是按这份音频的时长做的：重新合成一版，哪怕只差零点几秒，口型就对不上了
            print(f"{shot['shot_id']} {voice:24} {old.get('duration', 0):4.1f}s  沿用  {text}")
            continue
        seconds = synthesize(text, out, voice, args.rate)
        manifest[shot["shot_id"]] = {"file": out.name, "duration": round(seconds, 2), "voice": voice,
                                     "text": text, "line_type": line_type}
        print(f"{shot['shot_id']} {voice:24} {seconds:4.1f}s  {text}")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n配音清单 -> {manifest_path}")
    return 0


async def _list() -> None:
    import edge_tts
    for voice in await edge_tts.list_voices():
        if voice["Locale"].startswith("zh-CN"):
            print(f"  {voice['ShortName']:26} {voice['Gender']:7} {voice.get('FriendlyName', '')}")


if __name__ == "__main__":
    raise SystemExit(main())
