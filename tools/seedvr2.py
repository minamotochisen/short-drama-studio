# -*- coding: utf-8 -*-
"""
SeedVR2 超分放大。ComfyUI 0.28 之后它是内置节点，不需要第三方节点；和 tools/superres.py 的逐帧放大相比，
它把一段视频的帧放在一起过一遍视频修复模型，段内帧与帧之间是一致的，细节也更多（实测见 docs/05 的 5.3 节）。
16GB 显卡放不下整段，视频按时间切段采样再拼回（bridge/graphs.py 的 build_seedvr2 里有来龙去脉）；
一次任务最多放 96 帧（--segment），更长的片段分几次任务做，原因见 upscale_clip。

    python tools/seedvr2.py --ep EP01                          # 整集视频 -> output/EP01/clips_seedvr/
    python tools/seedvr2.py --ep EP01 --keyframes              # 每镜最新一版关键帧 -> output/EP01/enhanced/
    python tools/seedvr2.py --ep EP01 --shots S03 --frames 9   # 先试前几帧 -> output/_probe/seedvr2/

模型用 `python tools/download_models.py --group seedvr2` 下载：
  models/diffusion_models/seedvr2_3b_int8_convrot.safetensors   视频用 3B
  models/diffusion_models/seedvr2_7b_int8_convrot.safetensors   图片用 7B（脸更自然，慢十几秒）
  models/vae/seedvr2_ema_vae_fp16.safetensors

关键帧存的是 720×1280 放大到 1080×1920 的图，这里先缩回 720×1280，再用 SeedVR2 放大 2 倍到 1440×2560，
另存一份缩回 1080×1920 的。放完重做人脸质检：和正脸锚点的相似度不该比放大前低。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "tools"))
from graphs import SEEDVR2_DEFAULTS, build_seedvr2  # noqa: E402
from imaging import latest_version  # noqa: E402
from pipelines import Pipelines  # noqa: E402
from project import Project  # noqa: E402
from server import load_config, make_client  # noqa: E402
from project import data_root  # noqa: E402
from superres import probe  # noqa: E402

OUT_W, OUT_H = 1080, 1920                 # 成片尺寸
NATIVE_W, NATIVE_H = 720, 1280            # 生图模型的原生分辨率（关键帧放大之前的尺寸）
# ComfyUI 自己的 output 目录：放大结果下载完之后把那边的中转文件删掉（一段 65 帧约 160MB）
COMFY_OUTPUT = Path(os.environ.get("COMFY_OUTPUT_DIR", "D:/ComfyUI_windows_portable/ComfyUI/output"))
IDENTITY_DROP = 0.05   # 放大后和正脸锚点的相似度掉了这么多以上，要在报告里标出来
SEGMENT = 96           # 视频一次任务最多放几帧（原因见 upscale_clip）；0 = 整段一次任务


def run(pipes: Pipelines, job: dict, graph: dict) -> list[Path]:
    """跑一张图，下载结果，再删掉 ComfyUI 那边的中转文件。"""
    outputs = pipes._run(graph, job, "seedvr2")
    folder = COMFY_OUTPUT / "drama" / job["task_id"]
    if folder.is_dir():
        shutil.rmtree(folder, ignore_errors=True)
    return outputs


class VramPeak:
    """跑任务的后台每 2 秒读一次显卡已用显存，记下峰值，写进报告。没有 NVIDIA 显卡或读不到就不记。"""

    def __init__(self) -> None:
        self.peak: int | None = None
        self._stop = threading.Event()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
                used = int(out)
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                return
            self.peak = used if self.peak is None else max(self.peak, used)
            self._stop.wait(2)

    def __enter__(self) -> "VramPeak":
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()


def upscale_clip(pipes: Pipelines, clip: Path, dest: Path, frames: int | None, temporal: int, settings: dict,
                 color: str, overlap: int = 0, chunked: bool = True, segment: int = SEGMENT) -> dict:
    """一段视频的帧一起放大（按时间切段采样，见 build_seedvr2），再按原帧率编码成一段新视频。返回帧数、用时、显存峰值。

    帧数超过 segment 就分几次任务做：采样是分段的，显存不是问题；但 ComfyUI 的后处理（颜色校正）是把一次任务里
    所有帧的解码结果一起放在内存里算的，1080×1920 一帧要占 100MB 左右，几百帧就把内存吃光了（实测 65 帧 2816×2504
    的任务在这一步让 ComfyUI 直接崩掉）。分段处和分段采样的接缝是同一种，帧数不多的时候就是一次任务。
    """
    info = probe(clip)
    total = info["frames"] if not frames else min(frames, info["frames"])
    work = dest.parent / f"_{clip.stem}_frames"
    shutil.rmtree(work, ignore_errors=True)
    (work / "in").mkdir(parents=True)
    (work / "out").mkdir()
    started = time.time()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip), "-frames:v", str(total),
                    "-fps_mode", "passthrough", str(work / "in" / "f_%04d.png")], check=True)
    sources = sorted((work / "in").glob("f_*.png"))
    names = [pipes._upload(path) for path in sources]
    job = {"task_id": f"sv_{clip.stem}", "steps": [], "timings": {}}
    count = max(1, -(-len(names) // segment)) if segment else 1   # 几段；各段差不多长，不留只有一两帧的尾巴
    size = -(-len(names) // count)
    done = 0
    with VramPeak() as vram:
        for index in range(count):
            part = names[done:done + size]
            graph = build_seedvr2(part, width=OUT_W, height=OUT_H, seed=1 + index,
                                  model=settings["video_model"], vae=settings["vae"], temporal_size=temporal,
                                  color_fix=color, overlap=overlap, chunked=chunked,
                                  prefix=f"drama/{job['task_id']}/seedvr2")
            outputs = sorted(run(pipes, job, graph), key=lambda p: p.name)
            if len(outputs) != len(part):
                raise RuntimeError(f"放大的帧数不对：应有 {len(part)} 帧，得到 {len(outputs)} 帧")
            for path in outputs:
                done += 1
                shutil.move(str(path), work / "out" / f"f_{done:04d}.png")
            if count > 1:
                print(f"   第 {index + 1}/{count} 段完成（{len(part)} 帧，累计 {time.time() - started:.0f} 秒）", flush=True)
    shutil.rmtree(pipes.output_dir / "_comfy" / job["task_id"], ignore_errors=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{info['fps']}",
                    "-start_number", "1", "-i", str(work / "out" / "f_%04d.png"),
                    "-frames:v", str(len(sources)),
                    "-c:v", "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt", "yuv420p", str(dest)], check=True)
    shutil.rmtree(work)
    return {"frames": len(sources), "fps": info["fps"], "seconds": round(time.time() - started, 1), "source": clip.name,
            "vram_peak_mb": vram.peak, "overlap": overlap, "chunked": chunked, "segments": count}


def enhance_keyframe(pipes: Pipelines, image: Path, shot: dict, dest_dir: Path, settings: dict, color: str) -> dict:
    """一张关键帧：缩回原生分辨率 → 放大 2 倍 → 另存 2 倍版和 1080×1920 版，重做人脸质检。"""
    from PIL import Image
    work = dest_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    native = work / f"{image.stem}_native.png"
    with Image.open(image) as img:
        img.convert("RGB").resize((NATIVE_W, NATIVE_H), Image.LANCZOS).save(native)
    job = {"task_id": f"kv_{image.stem}", "steps": [], "timings": {}}
    started = time.time()
    graph = build_seedvr2([pipes._upload(native)], width=NATIVE_W * 2, height=NATIVE_H * 2,
                          model=settings["image_model"], vae=settings["vae"],
                          color_fix=color, prefix=f"drama/{job['task_id']}/seedvr2")
    output = run(pipes, job, graph)[0]
    master = dest_dir / f"{image.stem}_2x.png"
    shutil.copyfile(output, master)
    final = dest_dir / f"{image.stem}.png"
    with Image.open(master) as img:
        img.convert("RGB").resize((OUT_W, OUT_H), Image.LANCZOS).save(final)
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(pipes.output_dir / "_comfy" / job["task_id"], ignore_errors=True)
    before = pipes._face_check(shot, image)
    after = pipes._face_check(shot, final)
    dropped = (before.get("qa_score") or 0) >= 0 and (after.get("qa_score") or 0) < before["qa_score"] - IDENTITY_DROP
    return {"shot_id": shot["shot_id"], "source": image.name, "master": master.name, "file": final.name,
            "size": [OUT_W, OUT_H], "master_size": [NATIVE_W * 2, NATIVE_H * 2], "seconds": round(time.time() - started, 1),
            "qa_before": before.get("qa_score"), "qa_after": after.get("qa_score"), "qa_status": after.get("qa_status"),
            "identity_dropped": bool(dropped)}


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · SeedVR2 超分放大")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--shots", help="只处理这些镜头，逗号分隔")
    parser.add_argument("--frames", type=int, help="视频只处理前几帧（试效果用），结果放到 output/_probe/seedvr2/")
    parser.add_argument("--keyframes", action="store_true", help="放大关键帧而不是视频")
    parser.add_argument("--temporal", type=int, default=17, help="VAE 一次编解码几帧，默认 17；显存不够就改小")
    parser.add_argument("--overlap", type=int, default=0,
                        help="视频：相邻两段重叠几个 latent 帧（1 个 latent 帧 = 4 个画面帧），合并时淡入淡出；默认 0")
    parser.add_argument("--no-chunk", action="store_true",
                        help="实验用：整段不切段一次采样。16GB 上只有 49 帧以内放得下，65 帧会溢出显存卡死")
    parser.add_argument("--segment", type=int, default=SEGMENT,
                        help="视频：一次任务最多放几帧，超过就分几次任务做（内存原因，见 upscale_clip）；默认 96，0 = 整段一次")
    parser.add_argument("--color", choices=["lab", "wavelet", "adain", "none"], default="lab",
                        help="颜色校正：把结果的颜色拉回原图，默认 lab")
    parser.add_argument("--config", default=os.environ.get("DRAMA_CONFIG") or str(ROOT / "bridge" / "config.json"))
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    if config.get("project_root") in (".", "", None):
        config["project_root"] = str(config_path.resolve().parent.parent)
    project = Project(config["project_root"])
    pipes = Pipelines(make_client(config), project, config, config["public_base_url"] or "http://127.0.0.1:8190")
    settings = {**SEEDVR2_DEFAULTS, **(config.get("seedvr2") or {})}
    shots = json.loads((project.assets / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    wanted = {s.strip() for s in (args.shots or "").split(",") if s.strip()}

    report = []
    if args.keyframes:
        dest_dir = data_root() / "output" / args.ep / "enhanced"
        dest_dir.mkdir(parents=True, exist_ok=True)
        for shot in shots:
            sid = shot["shot_id"]
            image = latest_version(data_root() / "output" / args.ep, sid, "png")
            if (wanted and sid not in wanted) or not image:
                continue
            print(f"== {sid}  {image.name}", flush=True)
            result = enhance_keyframe(pipes, image, shot, dest_dir, settings, args.color)
            report.append(result)
            print(f"   {result['seconds']} 秒  与锚点相似度 {result['qa_before']} → {result['qa_after']}  "
                  f"-> {result['file']} / {result['master']}"
                  + ("   ⚠ 和锚点的相似度掉了 0.05 以上，放大前后要人工看一眼" if result["identity_dropped"] else ""), flush=True)
        path = dest_dir / "seedvr2.json"
    else:
        dest_dir = data_root() / "output" / ("_probe/seedvr2" if args.frames else f"{args.ep}/clips_seedvr")
        dest_dir.mkdir(parents=True, exist_ok=True)
        clips_dir = data_root() / "output" / args.ep / "clips"
        for shot in shots:
            sid = shot["shot_id"]
            if wanted and sid not in wanted:
                continue
            clip = latest_version(clips_dir, sid, "mp4") if clips_dir.exists() else None
            if not clip:
                print(f"跳过 {sid}：没有视频片段")
                continue
            # 对过口型的片段优先：它是 25fps、嘴已经动起来了，超分要建立在它上面
            synced = data_root() / "output" / args.ep / "clips_lipsync" / clip.name
            source, note = (synced, "（对口型后的片段）") if synced.exists() else (clip, "")
            print(f"== {sid}  {clip.name}{note}", flush=True)
            result = upscale_clip(pipes, source, dest_dir / clip.name, args.frames, args.temporal, settings, args.color,
                                 args.overlap, not args.no_chunk, args.segment)
            report.append({"shot_id": sid, "lipsync": bool(note), **result})
            print(f"   {result['frames']} 帧，用时 {result['seconds']} 秒（每帧 {result['seconds'] / result['frames']:.1f} 秒）"
                  + (f"，显存峰值 {result['vram_peak_mb'] / 1024:.1f}GB" if result.get("vram_peak_mb") else "")
                  + f" -> {dest_dir / clip.name}", flush=True)
        path = dest_dir / "seedvr2.json"
    if report:
        merged = {item["shot_id"]: item for item in report}
        if path.exists():  # 分几次放大的话按镜号合并，不覆盖之前的结果
            for item in json.loads(path.read_text(encoding="utf-8")).get("clips", []):
                merged.setdefault(item["shot_id"], item)
        path.write_text(json.dumps({"method": "seedvr2", "target": [OUT_W, OUT_H], "settings": settings,
                                    "color_fix": args.color, "clips": list(merged.values())},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
