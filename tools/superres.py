# -*- coding: utf-8 -*-
"""
超分放大：把每段视频的帧用 4x-UltraSharp 从 704×1280 放大到 1080×1920，代替成片里的普通插值放大。

    python tools/superres.py --ep EP01 --shots S03 --frames 4           # 先试几帧 -> output/_probe/sr/
    python tools/superres.py --ep EP01                                  # 整集 -> output/EP01/clips_sr/
    python bridge/assemble.py --ep EP01 --sr                            # 合成时用放大后的片段

只用 ComfyUI 内置节点（UpscaleModelLoader / ImageUpscaleWithModel），不需要第三方节点。
模型用 `python tools/download_models.py --group upscale` 下载（67MB）。

每一帧是独立放大的（不是视频超分）。放完要看两件事：人脸上的细节有没有变脆、有没有光晕；
同一块静止区域连续几帧的细节有没有来回变（闪烁）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
from graphs import build_upscale_frames  # noqa: E402
from imaging import latest_version  # noqa: E402
from pipelines import Pipelines  # noqa: E402
from project import Project  # noqa: E402
from server import load_config, make_client  # noqa: E402

MODEL = "4x-UltraSharp.pth"
OUT_W, OUT_H = 1080, 1920


def probe(clip: Path) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                             "-show_entries", "stream=r_frame_rate,nb_read_frames", "-of", "json", str(clip)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    stream = json.loads(result.stdout)["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    return {"fps": int(num) / int(den), "frames": int(stream["nb_read_frames"])}


def superres_clip(pipes: Pipelines, clip: Path, dest: Path, frames: int | None, batch: int) -> dict:
    """把一段视频的帧逐批放大，再按原帧率编码成一段新视频。返回帧数和用时。"""
    info = probe(clip)
    total = info["frames"] if not frames else min(frames, info["frames"])
    work = dest.parent / f"_{clip.stem}_frames"
    if work.exists():
        shutil.rmtree(work)
    (work / "in").mkdir(parents=True)
    (work / "out").mkdir(parents=True)
    started = time.time()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip),
                    "-frames:v", str(total), "-fps_mode", "passthrough", str(work / "in" / "f_%04d.png")], check=True)
    sources = sorted((work / "in").glob("f_*.png"))
    job = {"task_id": f"sr_{clip.stem}", "steps": [], "timings": {}}
    for start in range(0, len(sources), batch):
        chunk = sources[start:start + batch]
        names = [pipes._upload(path) for path in chunk]
        outputs = pipes._run(build_upscale_frames(model=MODEL, images=names, out_width=OUT_W, out_height=OUT_H,
                                                  prefix=f"drama/{job['task_id']}/sr"), job, "sr")
        outputs = sorted(outputs, key=lambda p: p.name)
        for index, path in enumerate(outputs):
            shutil.move(str(path), work / "out" / f"f_{start + index + 1:04d}.png")
    done = sorted((work / "out").glob("f_*.png"))
    if len(done) != len(sources):
        raise RuntimeError(f"放大的帧数不对：应有 {len(sources)} 帧，得到 {len(done)} 帧")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{info['fps']}",
                    "-i", str(work / "out" / "f_%04d.png"), "-c:v", "libx264", "-preset", "medium",
                    "-crf", "14", "-pix_fmt", "yuv420p", str(dest)], check=True)
    shutil.rmtree(work)
    return {"frames": len(done), "fps": info["fps"], "seconds": round(time.time() - started, 1),
            "source": clip.name}


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 视频超分放大")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--shots", help="只处理这些镜头，逗号分隔")
    parser.add_argument("--frames", type=int, help="每段只处理前几帧（试效果用），结果放到 output/_probe/sr/")
    parser.add_argument("--batch", type=int, default=2, help="一次放大几帧，默认 2；显存不够就改成 1")
    parser.add_argument("--config", default=str(ROOT / "bridge" / "config.json"))
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    if config.get("project_root") in (".", "", None):
        config["project_root"] = str(config_path.resolve().parent.parent)
    project = Project(config["project_root"])
    pipes = Pipelines(make_client(config), project, config, config["public_base_url"] or "http://127.0.0.1:8190")

    clips_dir = ROOT / "output" / args.ep / "clips"
    dest_dir = ROOT / "output" / ("_probe/sr" if args.frames else f"{args.ep}/clips_sr")
    dest_dir.mkdir(parents=True, exist_ok=True)
    shots = json.loads((project.assets / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    wanted = {s.strip() for s in (args.shots or "").split(",") if s.strip()}
    report = []
    for shot in shots:
        sid = shot["shot_id"]
        if wanted and sid not in wanted:
            continue
        clip = latest_version(clips_dir, sid, "mp4") if clips_dir.exists() else None
        if not clip:
            print(f"跳过 {sid}：没有视频片段")
            continue
        print(f"== {sid}  {clip.name}", flush=True)
        result = superres_clip(pipes, clip, dest_dir / clip.name, args.frames, args.batch)
        report.append({"shot_id": sid, **result})
        per_frame = result["seconds"] / result["frames"]
        print(f"   {result['frames']} 帧，用时 {result['seconds']} 秒（每帧 {per_frame:.2f} 秒）-> {dest_dir / clip.name}")
    if report:
        path = dest_dir / "superres.json"
        merged = {item["shot_id"]: item for item in report}
        if path.exists():  # 分几次放大的话按镜号合并，不覆盖之前的结果
            for item in json.loads(path.read_text(encoding="utf-8")).get("clips", []):
                merged.setdefault(item["shot_id"], item)
        path.write_text(json.dumps({"model": MODEL, "target": [OUT_W, OUT_H], "clips": list(merged.values())},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
