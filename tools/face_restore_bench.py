# -*- coding: utf-8 -*-
"""
修脸对照实验：把脸的区域单独裁出来再放大一次，能不能比「整张直接放大」更好？结论是不能，所以流水线里不单独修脸
（关键帧和视频都走 tools/seedvr2.py 的整张放大，它本身就是带人脸先验的修复模型）。

关键帧的五种做法，都贴回同一张整张放大（SeedVR2 ×2）的母版，再缩到成片分辨率，在同一块脸的区域上比：
  A 整张放大 ×2（流水线现在的做法）
  B 脸从成片尺寸（1080×1920）的原图裁出来，一次 ×4
  C 脸从原生分辨率（720×1280）裁出来，先 ×2，再对结果 ×2
  D 脸从原生分辨率裁出来，一次 ×2（脸占满画面）
  E 整张放大 ×3，再缩回母版尺寸
视频的两种做法（A / D，都是带时序的 3B 视频模型），贴回整段放大后的片段。关键帧里最锐的 C（裁脸 ×2 再 ×2）视频上没做成：
65 帧 2816×2504 的任务在 ComfyUI 的后处理那一步把进程撑崩了（Windows access violation，内存），就不重试了。

    python tools/face_restore_bench.py --keyframes --shots S01,S07   # -> output/_probe/facerestore/<镜号>_strip.jpg、keyframes.json
    python tools/face_restore_bench.py --video --shots S03           # -> output/_probe/facerestore/<镜号>_strip.jpg、video.json

要先跑过 tools/seedvr2.py（整张 / 整段放大的结果当底）。数字和人眼看到的结论见 docs/05。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "tools"))
from graphs import SEEDVR2_DEFAULTS, build_seedvr2  # noqa: E402
from imaging import latest_version  # noqa: E402
from landmarks import FaceLandmarks  # noqa: E402
from pipelines import Pipelines  # noqa: E402
from project import Project  # noqa: E402
import seedvr2  # noqa: E402
from server import load_config, make_client  # noqa: E402
from superres import probe  # noqa: E402

OUT_W, OUT_H = 1080, 1920                 # 成片尺寸
MASTER_W, MASTER_H = 1440, 2560           # 关键帧母版尺寸（原生 ×2）
NATIVE_W, NATIVE_H = 720, 1280            # 生图模型的原生分辨率
OUT = ROOT / "output" / "_probe" / "facerestore"
KEYFRAME_VARIANTS = ("A 整张×2", "B 裁脸一次×4", "C 裁脸×2再×2", "D 裁脸一次×2", "E 整张×3")
VIDEO_VARIANTS = ("A 整段放大", "D 裁脸一次×2")


def read(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write(path: Path, image: np.ndarray) -> None:
    cv2.imencode(".png", image)[1].tofile(str(path))


def decode(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def encode(frames_dir: Path, dest: Path, fps: float) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps}", "-i", str(frames_dir / "f_%04d.png"),
                    "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(dest)], check=True)


def sharpness(image: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """区域内的清晰度：拉普拉斯响应的方差（越大越清楚）。"""
    x1, y1, x2, y2 = box
    return float(cv2.Laplacian(cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def face_box(points: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """按 106 个点圈出脸的区域，四周留余量：要连下巴、额头和一点脖子一起裁，贴回去才自然。"""
    xs, ys = points[:33].T  # 0–32 是脸部轮廓
    face_w, face_h = float(xs.max() - xs.min()), float(ys.max() - ys.min())
    cx, cy = float(xs.mean()), float(ys.mean())
    x1, x2 = int(round(cx - face_w * 1.2)), int(round(cx + face_w * 1.2))
    y1, y2 = int(round(cy - face_h * 0.95)), int(round(cy + face_h * 0.95))
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def scale_box(box: tuple[int, ...], factor: float) -> tuple[int, ...]:
    return tuple(int(round(v * factor)) for v in box)  # type: ignore[return-value]


def feather_mask(width: int, height: int, feather: int) -> np.ndarray:
    mask = np.zeros((height, width), np.float32)
    mask[feather:height - feather, feather:width - feather] = 1.0
    return cv2.GaussianBlur(mask, (0, 0), max(1.0, feather / 2.5))


def paste(base: np.ndarray, patch: np.ndarray, x: int, y: int) -> None:
    """把 patch 贴到 base 的 (x, y) 处，边缘羽化；贴之前按边缘一圈的均值把颜色对齐，避免出现接缝。"""
    height, width = patch.shape[:2]
    feather = max(8, min(width, height) // 12)
    mask = feather_mask(width, height, feather)
    border = mask < 0.02
    roi = base[y:y + height, x:x + width].astype(np.float32)
    patch = patch.astype(np.float32)
    patch = np.clip(patch + (roi[border].mean(axis=0) - patch[border].mean(axis=0)), 0, 255)
    blend = mask[..., None]
    base[y:y + height, x:x + width] = np.clip(roi * (1 - blend) + patch * blend, 0, 255).astype(np.uint8)


def label(image: np.ndarray, text: str) -> np.ndarray:
    """OpenCV 的字体画不了中文，这里只写编号和数字；正式的对比图由 tools/build_doc_images.py 配中文标签。"""
    cv2.putText(image, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    return image


class Bench:
    def __init__(self) -> None:
        config_path = ROOT / "bridge" / "config.json"
        config = load_config(config_path)
        if config.get("project_root") in (".", "", None):
            config["project_root"] = str(config_path.resolve().parent.parent)
        self.pipes = Pipelines(make_client(config), Project(config["project_root"]), config,
                               config["public_base_url"] or "http://127.0.0.1:8190")
        self.settings = {**SEEDVR2_DEFAULTS, **(config.get("seedvr2") or {})}
        self.marks = FaceLandmarks((config.get("lipsync") or {}).get("landmark_dir"))
        self.work = OUT / "_work"
        shutil.rmtree(self.work, ignore_errors=True)
        (self.work / "in").mkdir(parents=True)

    def sr(self, frames: list[np.ndarray], factor: float, tag: str, model: str = "image_model") -> tuple[list[np.ndarray], float]:
        """一批帧（关键帧就是一帧）一起过 SeedVR2，放大 factor 倍。返回结果和用时。"""
        height, width = frames[0].shape[:2]
        names = []
        for index, frame in enumerate(frames):
            path = self.work / "in" / f"{tag}_{index:04d}.png"
            write(path, frame)
            names.append(self.pipes._upload(path))
        job = {"task_id": f"fb_{tag}", "steps": [], "timings": {}}
        graph = build_seedvr2(names, width=round(width * factor), height=round(height * factor),
                              model=self.settings[model], vae=self.settings["vae"], temporal_size=17,
                              prefix=f"drama/{job['task_id']}/bench")
        started = time.time()
        outputs = sorted(seedvr2.run(self.pipes, job, graph), key=lambda p: p.name)
        if len(outputs) != len(frames):
            raise RuntimeError(f"放大的帧数不对：应有 {len(frames)} 帧，得到 {len(outputs)} 帧")
        result = [read(path) for path in outputs]
        for path in outputs:
            path.unlink(missing_ok=True)
        shutil.rmtree(self.pipes.output_dir / "_comfy" / job["task_id"], ignore_errors=True)
        return result, time.time() - started

    # ------------------------------------------------------------------ 关键帧
    def keyframe(self, shot: dict) -> dict:
        sid = shot["shot_id"]
        raw = latest_version(ROOT / "output" / "EP01", sid, "png")
        src = read(raw)
        master = read(ROOT / "output" / "EP01" / "enhanced" / f"{raw.stem}_2x.png")
        native = cv2.resize(src, (NATIVE_W, NATIVE_H), interpolation=cv2.INTER_LANCZOS4)
        points = self.marks(src)
        if points is None:
            return {"shot_id": sid, "skipped": "没有检出人脸"}
        xs, ys = points[:33, 0], points[:33, 1]
        face_only = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)  # 脸本体，成片坐标
        box = face_box(points, OUT_W, OUT_H)  # 连余量的裁切框，成片坐标
        box_m, box_n = scale_box(box, MASTER_W / OUT_W), scale_box(box, NATIVE_W / OUT_W)
        target = (box_m[2] - box_m[0], box_m[3] - box_m[1])
        print(f"== {sid}  {raw.name}  脸 {face_only[2] - face_only[0]}×{face_only[3] - face_only[1]} 像素（成片尺寸）", flush=True)
        patches, seconds = {}, {}
        outputs, seconds["B"] = self.sr([src[box[1]:box[3], box[0]:box[2]]], 4.0, f"{sid}_B")
        patches["B 裁脸一次×4"] = cv2.resize(outputs[0], target, interpolation=cv2.INTER_AREA)
        crop = [native[box_n[1]:box_n[3], box_n[0]:box_n[2]]]
        outputs, seconds["D"] = self.sr(crop, 2.0, f"{sid}_D")
        patches["D 裁脸一次×2"] = cv2.resize(outputs[0], target, interpolation=cv2.INTER_AREA)
        first, t1 = self.sr(crop, 2.0, f"{sid}_C1")
        second, t2 = self.sr(first, 2.0, f"{sid}_C2")
        patches["C 裁脸×2再×2"] = cv2.resize(second[0], target, interpolation=cv2.INTER_AREA)
        seconds["C"] = t1 + t2
        outputs, seconds["E"] = self.sr([native], 3.0, f"{sid}_E")
        whole3 = cv2.resize(outputs[0], (MASTER_W, MASTER_H), interpolation=cv2.INTER_AREA)
        patches["E 整张×3"] = whole3[box_m[1]:box_m[3], box_m[0]:box_m[2]]

        finals = {"A 整张×2": master}
        for name, patch in patches.items():
            image = master.copy()
            paste(image, patch, box_m[0], box_m[1])
            finals[name] = image
        window = (max(0, face_only[0] - 40), max(0, face_only[1] - 30), face_only[2] + 40, face_only[3] + 40)
        write(OUT / f"{sid}_raw.png", src[window[1]:window[3], window[0]:window[2]])  # 生图直接出的原图，同一块
        raw_score = round(sharpness(src, face_only), 1)
        strip, record = [], {}
        for name in KEYFRAME_VARIANTS:
            final = cv2.resize(finals[name], (OUT_W, OUT_H), interpolation=cv2.INTER_LANCZOS4)
            only = sharpness(final, face_only)
            record[name] = {"face_only": round(only, 1), "face_box": round(sharpness(final, box), 1)}
            crop = final[window[1]:window[3], window[0]:window[2]]
            write(OUT / f"{sid}_{name[0]}.png", crop)  # 每种做法的脸，成片分辨率 1:1，配图用
            zoom = max(1.0, min(3.0, 560 / crop.shape[1]))
            strip.append(label(cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC),
                              f"{name[0]}  lapvar={only:.0f}"))
            print(f"   {name:<12} 脸 {only:6.1f}   连余量 {record[name]['face_box']:6.1f}", flush=True)
        print(f"   （生图直接出的原图：脸 {raw_score}）", flush=True)
        cv2.imencode(".jpg", np.hstack(strip), [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(str(OUT / f"{sid}_strip.jpg"))
        return {"shot_id": sid, "source": raw.name, "face_only_box": list(face_only), "box": list(box),
                "window": list(window), "sharpness": record, "sharpness_raw": raw_score,
                "seconds": {k: round(v, 1) for k, v in seconds.items()}}

    # ------------------------------------------------------------------ 视频
    def video(self, shot: dict) -> dict:
        sid = shot["shot_id"]
        clip = latest_version(ROOT / "output" / "EP01" / "clips", sid, "mp4")
        sr_clip = ROOT / "output" / "EP01" / "clips_seedvr" / clip.name
        if not sr_clip.exists():
            return {"shot_id": sid, "skipped": "还没有整段放大的片段"}
        # 整段放大的那版如果是建立在对口型之后的片段上，裁脸也要从它裁（嘴型得和底片一致）
        synced = ROOT / "output" / "EP01" / "clips_lipsync" / clip.name
        plain, base = decode(synced if synced.exists() else clip), decode(sr_clip)
        height, width = plain[0].shape[:2]
        boxes = [face_box(p, width, height) for index, frame in enumerate(plain)
                 if index % 4 == 0 and (p := self.marks(frame)) is not None]
        if not boxes:
            return {"shot_id": sid, "skipped": "没有检出人脸"}
        box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
        scale = OUT_W / width
        final_box = scale_box(box, scale)
        print(f"== {sid}  {clip.name}：{len(plain)} 帧，脸的区域 {box}（源片坐标）", flush=True)
        crops = [frame[box[1]:box[3], box[0]:box[2]] for frame in plain]
        seconds: dict[str, float] = {}
        once, seconds["D"] = self.sr(crops, 2.0, f"{sid}_D", "video_model")
        target = (final_box[2] - final_box[0], final_box[3] - final_box[1])

        def compose(patches: list[np.ndarray], tag: str) -> list[np.ndarray]:
            folder = self.work / tag
            folder.mkdir()
            for index, frame in enumerate(base):
                frame = frame.copy()  # 底图（A）要留着比，不能就地改
                paste(frame, cv2.resize(patches[index], target, interpolation=cv2.INTER_AREA), final_box[0], final_box[1])
                write(folder / f"f_{index:04d}.png", frame)
            video = OUT / f"{sid}_{tag}.mp4"
            encode(folder, video, probe(sr_clip)["fps"])
            shutil.rmtree(folder)
            return decode(video)

        variants = {"A 整段放大": base, "D 裁脸一次×2": compose(once, "D")}
        record = {}
        for name in VIDEO_VARIANTS:
            frames = variants[name]
            values = [sharpness(frames[i], final_box) for i in range(0, len(frames), 8)]
            region = [f[final_box[1]:final_box[3], final_box[0]:final_box[2]].astype(np.int16) for f in frames]
            flow = float(np.median([float(np.abs(region[i] - region[i + 1]).mean()) for i in range(len(region) - 1)]))
            record[name] = {"sharpness": round(float(np.mean(values)), 1), "flow": round(flow, 3)}
            print(f"   {name:<12} 脸部清晰度 {record[name]['sharpness']:6.1f}   相邻帧变化 {record[name]['flow']:.3f}", flush=True)
        mid = len(base) // 2
        source_box = plain[mid][box[1]:box[3], box[0]:box[2]]
        write(OUT / f"{sid}_video_raw.png", cv2.resize(source_box, target, interpolation=cv2.INTER_LANCZOS4))
        strip = []
        for name in VIDEO_VARIANTS:
            crop = variants[name][mid][final_box[1]:final_box[3], final_box[0]:final_box[2]]
            write(OUT / f"{sid}_video_{name[0]}.png", crop)  # 成片分辨率 1:1，配图用
            zoom = max(1.0, min(2.0, 600 / crop.shape[1]))
            strip.append(label(cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC),
                              f"{name[0]}  lapvar={record[name]['sharpness']:.0f}"))
        cv2.imencode(".jpg", np.hstack(strip), [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tofile(str(OUT / f"{sid}_strip.jpg"))
        return {"shot_id": sid, "source": clip.name, "frames": len(plain), "box": list(box), "metrics": record,
                "seconds": {k: round(v, 1) for k, v in seconds.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 修脸对照实验")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--shots", help="只做这些镜头，逗号分隔")
    parser.add_argument("--keyframes", action="store_true", help="关键帧：五种做法对比")
    parser.add_argument("--video", action="store_true", help="视频片段：两种做法对比")
    args = parser.parse_args()
    if not (args.keyframes or args.video):
        parser.error("给 --keyframes 或 --video")
    shots = json.loads((ROOT / "assets" / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    wanted = {s.strip() for s in (args.shots or "").split(",") if s.strip()}
    todo = [s for s in shots if s["shot_id"] in wanted and not s.get("no_face")]
    OUT.mkdir(parents=True, exist_ok=True)
    bench = Bench()
    method = bench.keyframe if args.keyframes else bench.video
    path = OUT / ("keyframes.json" if args.keyframes else "video.json")
    merged = {}
    if path.exists():
        merged = {item["shot_id"]: item for item in json.loads(path.read_text(encoding="utf-8")).get("items", [])}
    for shot in todo:
        merged[shot["shot_id"]] = method(shot)
    shutil.rmtree(bench.work, ignore_errors=True)
    path.write_text(json.dumps({"items": list(merged.values())}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n对比图和数字 -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
