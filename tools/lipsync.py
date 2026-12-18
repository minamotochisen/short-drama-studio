# -*- coding: utf-8 -*-
"""
对口型：把一段「嘴唇闭合」的视频和一句配音交给 LatentSync 1.6，让画面里的人按配音的节奏张嘴。

    python tools/lipsync.py --ep EP01                       # 分镜表里所有标了 lipsync: true 的对白镜头
    python tools/lipsync.py --ep EP01 --shots S03A
    python tools/lipsync.py --ep EP01 --shots S03A --guidance 1.5 --steps 20 --seed 1247
    python tools/lipsync.py --ep EP01 --qa                  # 只重做评测，不重新推理

每个镜头做四件事：
  1. 源片段是 16fps，先用运动插值补到 25fps（LatentSync 按 25fps 训练；直接交给节点，它会用重复帧凑数）
  2. 交给实验环境的 ComfyUI（默认 127.0.0.1:8189，里面装了 ComfyUI-LatentSyncWrapper）里的 LatentSyncNode。
     它只重画嘴部区域，眼睛、头发、身体、背景都是原像素
  3. 结果存到 output/<ep>/clips_lipsync/<片段名>.mp4（25fps，尺寸和源片段相同；配音在合成成片时再合进去）
  4. 评测，结果写进 clips_lipsync/lipsync.json：
       嘴部活动   逐帧量「嘴张多大」（上下内唇之间的缝隙 ÷ 嘴宽，减去最闭合时的值，106 个关键点），前后各算一次
       包络相关   「嘴张多大」和配音音量包络的相关系数，只作参考：嘴的张合和音量不是线性关系
                   （爆破音很响但嘴闭着），所以不用它下结论
       同步相似度 StableSyncNet 给「嘴部画面」和「声音」的余弦相似度，以及声音错位时的命中情况
                   （tools/syncnet_eval.py，在实验环境的 Python 下跑）
       人脸相似度 对口型后的脸和源片段同一帧的脸比，再和角色正脸锚点比

LatentSync 要第三方节点，主环境不装；它在独立的实验环境里，见 docs/03 的「对口型实验环境」。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "tools"))
from comfy_client import ComfyClient  # noqa: E402
from imaging import latest_version  # noqa: E402
from landmarks import FaceLandmarks, mouth_ratio  # noqa: E402
from qa import FaceQA  # noqa: E402
from server import load_config  # noqa: E402
from superres import probe  # noqa: E402
from project import data_root  # noqa: E402
from tts import duration_of  # noqa: E402

FPS = 25
# 和成片时用的同一套运动插值参数（bridge/assemble.py），只是目标帧率换成 25
INTERP = "minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
DEFAULTS = {"url": "http://127.0.0.1:8189", "guidance": 1.5, "steps": 20, "seed": 1247}
MOUTH_MOVED = 0.05   # 嘴至少张开过嘴宽的 5%，否则不算动过
SYNC_OK = 0.5       # StableSyncNet 的「嘴部画面 vs 声音」余弦相似度下限（作者评测时以 0.5 为「配对」线；闭着嘴的视频 0.1–0.25）
SAME_FACE = 0.6      # 对口型后和源片段同一帧的脸，低于这个值说明脸被改动了
IDENTITY_DROP = 0.05  # 和正脸锚点的相似度比对口型前掉了这么多以上，要提醒


def ffmpeg(*args: str) -> None:
    result = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, text=True,
                            encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError("ffmpeg 失败:\n" + " ".join(args[:12]) + "\n" + result.stderr[-1200:])


def to_25fps(clip: Path, dest: Path) -> None:
    """16fps → 25fps。运动插值是双向的，补不出最后两帧，所以先把末帧克隆几帧接在后面（和成片时一样）。"""
    ffmpeg("-i", str(clip), "-vf", f"tpad=stop_mode=clone:stop_duration=0.25,{INTERP}",
           "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(dest))


# ------------------------------------------------------------------ 实验环境的文件进出

def place(settings: dict, client: ComfyClient | None, path: Path, name: str) -> str:
    """把输入文件放进实验环境的 input/lipsync/，返回 LoadVideo / LoadAudio 用的相对名。"""
    if settings.get("input_dir"):
        folder = Path(settings["input_dir"]) / "lipsync"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, folder / name)
        return f"lipsync/{name}"
    if client is None:
        raise RuntimeError("lipsync 设置里没有 input_dir，也没法连接实验环境")
    info = client.upload_image(str(path), subfolder="lipsync")
    return f"{info.get('subfolder', '')}/{info['name']}".lstrip("/")


def collect(settings: dict, client: ComfyClient | None, entry: dict | None, task_id: str, dest: Path) -> list[Path]:
    """把实验环境 output/drama/<task_id>/ 下的帧图按文件名顺序搬到 dest，再清掉那边的中转文件。"""
    if settings.get("output_dir"):
        folder = Path(settings["output_dir"]) / "drama" / task_id
        files = sorted(p for p in folder.glob("*.png")) if folder.is_dir() else []
        (dest / "frames").mkdir(parents=True, exist_ok=True)
        moved = []
        for index, path in enumerate(files):
            target = dest / "frames" / f"f_{index + 1:04d}.png"
            shutil.move(str(path), target)
            moved.append(target)
        shutil.rmtree(folder, ignore_errors=True)
        return moved
    if client is None or entry is None:
        raise RuntimeError("lipsync 设置里没有 output_dir，也没法连接实验环境")
    (dest / "frames").mkdir(parents=True, exist_ok=True)
    moved = []
    for item, data in client.download_outputs(entry):
        target = dest / "frames" / Path(item["filename"]).name
        target.write_bytes(data)
        moved.append(target)
    return sorted(moved, key=lambda p: p.name)


def run_node(settings: dict, client: ComfyClient, video: Path, audio: Path, task_id: str,
             guidance: float, steps: int, seed: int, dest: Path) -> dict:
    """提交一次对口型，返回帧数和用时。帧图放在 dest/frames/。"""
    started = time.time()
    video_name = place(settings, client, video, f"{task_id}_v.mp4")
    audio_name = place(settings, client, audio, f"{task_id}_a.mp3")
    graph = {
        "1": {"class_type": "LoadVideo", "inputs": {"file": video_name}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {"class_type": "LoadAudio", "inputs": {"audio": audio_name}},
        "4": {"class_type": "LatentSyncNode", "inputs": {"images": ["2", 0], "audio": ["3", 0], "seed": seed,
                                                         "lips_expression": guidance, "inference_steps": steps}},
        # 存无损的 PNG，合成前再由 ffmpeg 编码：节点自带的视频编码码率太低（704×1280 只有 680kbps）
        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": f"drama/{task_id}/ls"}},
    }
    entry = None
    try:
        prompt_id = client.queue(graph)
        entry = client.wait(prompt_id, timeout=3600, poll=2.0)
        status = entry.get("status") or {}
        if status.get("status_str") == "error":
            errors = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
            raise RuntimeError(f"实验环境执行失败: {errors[0][1].get('exception_message') if errors else '未知错误'}")
        frames = collect(settings, client, entry, task_id, dest)
    finally:
        for name in (f"{task_id}_v.mp4", f"{task_id}_a.mp3"):  # 输入文件用完就删
            if settings.get("input_dir"):
                Path(settings["input_dir"], "lipsync", name).unlink(missing_ok=True)
    if not frames:
        raise RuntimeError("实验环境没有返回任何帧")
    return {"frames": len(frames), "seconds": round(time.time() - started, 1)}


def encode(frames: list[Path], dest: Path) -> None:
    ffmpeg("-framerate", str(FPS), "-start_number", "1", "-i", str(frames[0].parent / "f_%04d.png"),
           "-frames:v", str(len(frames)), "-c:v", "libx264", "-preset", "medium", "-crf", "14",
           "-pix_fmt", "yuv420p", str(dest))


# ------------------------------------------------------------------ 评测

def decode(path: Path) -> np.ndarray:
    """解码成 (帧数, 高, 宽, 3) 的 BGR 数组。"""
    height, width = image_size(path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def image_size(path: Path) -> tuple[int, int]:
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    width, height = (int(n) for n in result.stdout.strip().split(","))
    return height, width


def largest_face(qa: FaceQA, image: np.ndarray):
    """YuNet 检出的最大的一张脸；没有返回 None。"""
    qa.detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = qa.detector.detect(image)
    return None if faces is None else max(faces, key=lambda f: float(f[2]) * float(f[3]))


def mouth_series(marks, frames: np.ndarray) -> dict:
    """逐帧量「嘴张多大」= 嘴唇外缘的高度 ÷ 嘴宽，再减掉整段里最闭合时的值（第 5 百分位）。
    闭着嘴时它在 0 附近抖动，张开嘴以后变大。按嘴宽归一化，所以远近不同的镜头之间也能比。"""
    values = np.array([np.nan if (points := marks(image)) is None else mouth_ratio(points) for image in frames])
    valid = ~np.isnan(values)
    if not valid.any():
        return {"frames": len(frames), "face_frames": 0}
    filled = np.where(valid, values, float(np.nanmedian(values)))
    closed = float(np.nanpercentile(values, 5))
    opening = np.clip(filled - closed, 0, None)
    return {"frames": len(frames), "face_frames": int(valid.sum()), "closed_ratio": round(closed, 4),
            "series": [round(float(v), 4) for v in opening], "mean": round(float(opening.mean()), 4),
            "max": round(float(opening.max()), 4), "std": round(float(opening.std()), 4)}


def audio_envelope(audio: Path, fps: float, frames: int) -> np.ndarray:
    """配音的音量包络，按视频帧率采样（每帧一个数），归一化到 0–1。"""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    samples = np.frombuffer(raw, np.float32)
    window = int(round(16000 / fps))
    count = min(frames, len(samples) // window)
    values = np.array([float(np.sqrt(np.mean(samples[i * window:(i + 1) * window] ** 2))) for i in range(count)])
    return values / max(1e-6, values.max())


def envelope_correlation(series: list[float], envelope: np.ndarray) -> dict | None:
    """嘴部开合和音量包络的相关系数；允许前后错开 1–2 帧（人对口型偏差的感知阈值大约是 2 帧），取最高的。"""
    mouth = np.array(series)[:len(envelope)]
    if len(mouth) < 8 or mouth.std() < 1e-6 or envelope.std() < 1e-6:
        return None
    best = max(((float(np.corrcoef(mouth[max(0, -lag):len(mouth) - max(0, lag)],
                                  envelope[max(0, lag):len(envelope) - max(0, -lag)])[0, 1]), lag)
               for lag in (-2, -1, 0, 1, 2)), key=lambda item: item[0])
    return {"correlation": round(best[0], 3), "lag_frames": best[1]}


def face_similarity(qa: FaceQA, source: np.ndarray, synced: np.ndarray, anchor: Path | None) -> dict:
    """对口型后的脸：和源片段同一帧的脸比（脸有没有被改动），和角色正脸锚点比（身份守没守住）。
    每隔 3 帧取一帧，用 SFace 嵌入算余弦相似度。"""
    same, vs_anchor, src_anchor = [], [], []
    ref = qa.embeddings(anchor)[0] if anchor is not None else None
    for index in range(0, min(len(source), len(synced)), 3):
        before, after = largest_face(qa, source[index]), largest_face(qa, synced[index])
        if before is None or after is None:
            continue
        a = qa.recognizer.feature(qa.recognizer.alignCrop(source[index], before)).ravel()
        b = qa.recognizer.feature(qa.recognizer.alignCrop(synced[index], after)).ravel()
        same.append(qa.cosine(a, b))
        if ref is not None:
            vs_anchor.append(qa.cosine(b, ref))
            src_anchor.append(qa.cosine(a, ref))
    result = {"same_face": round(float(np.mean(same)), 3) if same else None, "samples": len(same)}
    if vs_anchor:
        result["vs_anchor"] = round(float(np.mean(vs_anchor)), 3)
        result["source_vs_anchor"] = round(float(np.mean(src_anchor)), 3)
    return result


def syncnet(settings: dict, video: Path, audio: Path, output: Path) -> dict | None:
    """StableSyncNet 评测，在实验环境的 Python 下跑。没配 python / wrapper 就跳过。"""
    if not (settings.get("python") and settings.get("wrapper")):
        return None
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([settings["python"], str(ROOT / "tools" / "syncnet_eval.py"),
                             "--wrapper", settings["wrapper"], "--video", str(video), "--audio", str(audio),
                             "--output", str(output)], capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    if result.returncode != 0 or not output.exists():
        print(f"   SyncNet 评测没跑成：{(result.stderr or result.stdout).strip()[-300:]}")
        return None
    data = json.loads(output.read_text(encoding="utf-8"))
    return {key: data[key] for key in ("windows", "sync_similarity", "synced_fraction", "av_offset_accuracy",
                                       "mean_abs_offset", "shifted_similarity")}


def evaluate(qa: FaceQA, marks, settings: dict, source: Path, synced: Path, audio: Path, anchor: Path | None,
             work: Path) -> dict:
    """对口型前后的四项评测。source 是补过帧的 25fps 源片段，synced 是对口型结果。"""
    src, dst = decode(source), decode(synced)
    before = mouth_series(marks, src)
    after = mouth_series(marks, dst)
    envelope = audio_envelope(audio, FPS, len(dst))
    result = {
        "mouth_before": {k: v for k, v in before.items() if k != "series"},
        "mouth_after": {k: v for k, v in after.items() if k != "series"},
        "envelope_before": envelope_correlation(before["series"], envelope) if "series" in before else None,
        "envelope_after": envelope_correlation(after["series"], envelope) if "series" in after else None,
        "face": face_similarity(qa, src, dst, anchor),
        "syncnet_before": syncnet(settings, source, audio, work / "syncnet_before.json"),
        "syncnet_after": syncnet(settings, synced, audio, work / "syncnet_after.json"),
    }
    warnings = []
    if "series" not in after:
        warnings.append("对口型后的视频里没检出到人脸")
    else:
        if after["max"] < MOUTH_MOVED:
            warnings.append("对口型后嘴几乎没张开，检查视频里的人脸是否足够大、是否正对镜头")
        synced_score = result["syncnet_after"]
        if synced_score and synced_score["sync_similarity"] < SYNC_OK:
            warnings.append(f"SyncNet 相似度只有 {synced_score['sync_similarity']}（闭着嘴的视频 0.1–0.25）")
        same = result["face"]["same_face"]
        if same is not None and same < SAME_FACE:
            warnings.append(f"对口型后和源片段的脸不够像（{same}）")
        if (result["face"].get("vs_anchor") is not None and result["face"].get("source_vs_anchor") is not None
                and result["face"]["vs_anchor"] < result["face"]["source_vs_anchor"] - IDENTITY_DROP):
            warnings.append(f"和正脸锚点的相似度从 {result['face']['source_vs_anchor']} 掉到 {result['face']['vs_anchor']}")
    result["warnings"] = warnings
    return result


# ------------------------------------------------------------------ 主流程

def process(shot: dict, ep_dir: Path, settings: dict, client: ComfyClient | None, qa: FaceQA, marks,
            guidance: float, steps: int, seed: int, qa_only: bool) -> dict:
    sid = shot["shot_id"]
    clip = latest_version(ep_dir / "clips", sid, "mp4")
    audio = ep_dir / "audio" / f"{sid}.mp3"
    if not clip or not audio.exists():
        raise SystemExit(f"{sid}：需要最新的视频片段（{clip}）和配音（{audio.name}）")
    source_dir, dest_dir = ep_dir / "clips_lipsync", ep_dir / "clips_lipsync"
    source_dir.mkdir(parents=True, exist_ok=True)
    source = source_dir / f"{clip.stem}_25fps.mp4"
    dest = dest_dir / clip.name
    info = probe(clip)
    audio_seconds = duration_of(audio)
    clip_seconds = info["frames"] / info["fps"]
    if clip_seconds < audio_seconds:
        raise SystemExit(f"{sid}：视频 {clip_seconds:.2f} 秒比配音 {audio_seconds:.2f} 秒短，LatentSync 会把视频"
                         f"来回循环去凑配音——先把这一镜的视频重出长一点（duration_sec 至少 {audio_seconds + 0.3:.1f}）")
    if info["fps"] != FPS and not source.exists():
        to_25fps(clip, source)
    record = {"shot_id": sid, "source": clip.name, "file": dest.name, "fps": FPS,
              "guidance": guidance, "steps": steps, "seed": seed}
    work = dest_dir / f"_{clip.stem}"  # 中转帧和评测的中间结果都放这里，评测完再删
    if not qa_only or not dest.exists():
        shutil.rmtree(work, ignore_errors=True)
        print(f"== {sid}  {clip.name}（{info['frames']} 帧 {info['fps']:.0f}fps → 25fps，配音 {audio_seconds:.2f} 秒）", flush=True)
        started = time.time()
        result = run_node(settings, client, source, audio, f"ls_{clip.stem}", guidance, steps, seed, work)
        encode(result_frames(work), dest)
        record.update({"frames": result["frames"], "seconds": round(time.time() - started, 1)})
        print(f"   {result['frames']} 帧，用时 {record['seconds']} 秒 -> {dest}", flush=True)
    else:
        record.update({"frames": probe(dest)["frames"], "seconds": None})
        print(f"== {sid}  已有 {dest.name}，只做评测", flush=True)
    speaker = shot.get("speaker") or (shot.get("characters") or [{}])[0].get("id")
    anchor = None
    if speaker:
        from project import Project
        anchor = Project(data_root()).asset_path(f"char:{speaker}:face", "face_path")
    record["qa"] = evaluate(qa, marks, settings, source, dest, audio, anchor, work)
    shutil.rmtree(work, ignore_errors=True)
    record["qa_status"] = "pass" if not record["qa"]["warnings"] else "warn"
    report(record)
    return record


def result_frames(work: Path) -> list[Path]:
    return sorted((work / "frames").glob("f_*.png"), key=lambda p: p.name)


def report(record: dict) -> None:
    qa = record["qa"]
    mouth = qa["mouth_after"]
    line = (f"   嘴张开（嘴宽的占比） 最大 {qa['mouth_before'].get('max', '—')} → {mouth.get('max', '—')}，"
            f"波动 {qa['mouth_before'].get('std', '—')} → {mouth.get('std', '—')}")
    if qa["envelope_before"] and qa["envelope_after"]:
        line += (f"；和配音包络的相关 {qa['envelope_before']['correlation']} → {qa['envelope_after']['correlation']}"
                 f"（错位 {qa['envelope_after']['lag_frames']} 帧）")
    print(line, flush=True)
    if qa["syncnet_before"] and qa["syncnet_after"]:
        print(f"   SyncNet 相似度 {qa['syncnet_before']['sync_similarity']} → {qa['syncnet_after']['sync_similarity']}，"
              f"声音错位判定命中 {qa['syncnet_after']['av_offset_accuracy']}（平均偏移 {qa['syncnet_after']['mean_abs_offset']} 帧）",
              flush=True)
    face = qa["face"]
    print(f"   人脸：和源片段同一帧相似度 {face.get('same_face')}，和正脸锚点 {face.get('source_vs_anchor')} → "
          f"{face.get('vs_anchor')}", flush=True)
    for warning in qa["warnings"]:
        print(f"   ⚠ {warning}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 对口型（LatentSync）")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--shots", help="只处理这些镜头，逗号分隔；不给就是分镜表里所有标了 lipsync 的对白镜头")
    parser.add_argument("--qa", action="store_true", help="只重做评测，不重新推理")
    parser.add_argument("--guidance", type=float, help="音频引导强度（节点的 lips_expression），默认取 config 的 lipsync.guidance")
    parser.add_argument("--steps", type=int, help="采样步数，默认 20")
    parser.add_argument("--seed", type=int, help="种子，默认 1247")
    parser.add_argument("--config", default=os.environ.get("DRAMA_CONFIG") or str(ROOT / "bridge" / "config.json"))
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    if config.get("project_root") in (".", "", None):
        config["project_root"] = str(config_path.resolve().parent.parent)
    settings = {**DEFAULTS, **(config.get("lipsync") or {})}
    guidance = args.guidance if args.guidance is not None else float(settings["guidance"])
    steps, seed = args.steps or int(settings["steps"]), args.seed or int(settings["seed"])

    from project import Project
    project = Project(config["project_root"])
    shots = json.loads((project.assets / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    wanted = {s.strip() for s in (args.shots or "").split(",") if s.strip()}
    todo = [s for s in shots if (wanted and s["shot_id"] in wanted)
            or (not wanted and s.get("lipsync") and (s.get("line_type") or "NONE") == "DIALOGUE")]
    if not todo:
        print("没有要处理的镜头：给 --shots，或在分镜表里给对白镜头加上 \"lipsync\": true")
        return 0
    client = None if args.qa else ComfyClient(settings["url"])
    if client is not None:
        if not client.ping():
            print(f"连不上实验环境的 ComfyUI（{settings['url']}）。对口型要第三方节点，不能在主环境里跑；"
                  f"启动方法见 docs/03 的「对口型实验环境」")
            return 2
    qa = FaceQA(data_root() / "models" / "qa")
    marks = FaceLandmarks(settings.get("landmark_dir"))
    ep_dir = data_root() / "output" / args.ep
    path = ep_dir / "clips_lipsync" / "lipsync.json"
    merged = {}
    if path.exists():
        for item in json.loads(path.read_text(encoding="utf-8")).get("clips", []):
            merged[item["shot_id"]] = item
    for shot in todo:
        record = process(shot, ep_dir, settings, client, qa, marks, guidance, steps, seed, args.qa)
        previous = merged.get(shot["shot_id"]) or {}
        if record.get("seconds") is None and previous.get("seconds"):
            record["seconds"] = previous["seconds"]  # 只重做评测时，推理用时沿用上一次的
        merged[shot["shot_id"]] = record
    path.write_text(json.dumps({"method": "latentsync-1.6", "fps": FPS, "settings": {
        "guidance": guidance, "steps": steps, "seed": seed}, "clips": list(merged.values())},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n评测结果 -> {path}")
    return 0  # 评测的警告只提示，不中断后面的超分和合成；要不要返工由人看 warnings 决定


if __name__ == "__main__":
    raise SystemExit(main())
