# -*- coding: utf-8 -*-
"""
成片验收：对着合成好的成片文件做一遍客观检查，只打印结果，不修改任何文件。

    python bridge/assemble.py --ep EP01 --sr ...
    python tools/check_film.py --ep EP01 [--sr]

查六件事：
  1. 规格：分辨率、恒定帧率、帧数、时长、体积、元数据里有没有 AI 标识
  2. 每一镜：按 output/<ep>/timeline.json 切开，测这一段的音量和响度（哪几镜有人声、其余镜头是不是真的没声音）
  3. 画面：相邻帧几乎一样的有几个（卡顿或定格）；每一镜的切点是不是落在 timeline 记的位置上
  4. 音画对位：每句配音的波形是不是正好落在 timeline 记的镜头起点上（±10 毫秒）。合成时画面按整帧取、声音按片段的
     精确时长截，声音会一镜比一镜早——这个偏差是累积的，镜头越多差得越多，光看切点查不出来
  5. 响度：整片的积分响度和真峰值在不在目标范围里（合成时对准 -16 LUFS、真峰值不超过 -1.5 dBTP）
  6. 加 --sr：量放大片段会带来多少「闪烁」——同一块静止区域，放大前后相邻帧的变化量之比
     （逐帧超分会大于 1，SeedVR2 分段采样、段内帧与帧一致，应该接近 1）。对过口型的镜头，比较的基准是对口型后的片段。
     接近 1 说明超分没有在静止区域里凭空加来回变的细节。同时看「最大帧间跳变」有没有变大（段与段的接缝）

它查不了的东西和自动质检一样多：字幕对不对、画面里物理上说不说得通、限幅之后的人声听着有没有被压，还是要人按原始分辨率看一遍、听一遍。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
from audio import FILM_LUFS, FILM_TP, loudness  # noqa: E402

STATIC = 1.0   # 源片相邻帧的平均变化不到 1 个灰阶，算静止像素
SAME = 0.01    # 相邻帧的平均变化不到这个数，算重复帧


def ffprobe_json(path: Path, entries: str, *extra: str) -> dict:
    result = subprocess.run(["ffprobe", "-v", "error", "-show_entries", entries, "-of", "json", *extra, str(path)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return json.loads(result.stdout)


def gray_frames(path: Path, scale: str | None = None) -> np.ndarray:
    """把视频解码成灰度帧：(帧数, 高, 宽)，uint8。scale 形如 "270:480"（宽:高），不给就是原始分辨率。"""
    vf = ["-vf", f"scale={scale},format=gray"] if scale else ["-vf", "format=gray"]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), *vf, "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    if scale:
        width, height = (int(n) for n in scale.split(":"))
    else:
        stream = ffprobe_json(path, "stream=width,height", "-select_streams", "v:0")["streams"][0]
        width, height = stream["width"], stream["height"]
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width)


def volume(path: Path, start: float, end: float) -> tuple[float, float]:
    result = subprocess.run(["ffmpeg", "-v", "info", "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(path),
                             "-vn", "-af", "volumedetect", "-f", "null", "-"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    mean = re.search(r"mean_volume: ([-\d.]+) dB", result.stderr)
    peak = re.search(r"max_volume: ([-\d.]+) dB", result.stderr)
    return float(mean.group(1)) if mean else float("nan"), float(peak.group(1)) if peak else float("nan")


def pcm(source: Path, sr: int = 48000) -> np.ndarray:
    """解码成单声道 float（-1 到 1）。"""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def voice_lag(track: np.ndarray, voice: np.ndarray, start: float, sr: int = 48000) -> tuple[float, float]:
    """配音的波形在成片里比 timeline 记的镜头起点早（负）或晚（正）了多少秒；对得齐不齐（0 到 1）一并返回。
    在起点前后各 0.3 秒里找：成片里的声音可能比记的位置早，也可能晚。"""
    pad = int(0.3 * sr)
    low, base = int(round(start * sr)) - pad, int(round(start * sr))
    part = track[max(0, low): base + pad + len(voice)]
    size = 1 << (len(part) + len(voice) - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(part, size) * np.conj(np.fft.rfft(voice, size)), size)[: len(part) - len(voice) + 1]
    k = int(np.argmax(corr))
    window = part[k:k + len(voice)]
    match = float(np.dot(window, voice) / (np.linalg.norm(window) * np.linalg.norm(voice) + 1e-12))
    return (max(0, low) + k - base) / sr, match


def flicker(source: Path, sr: Path) -> dict:
    """超片段相对「普通插值放大」的相邻帧变化量之比，全部像素和只看静止像素各算一个。
    另外记一个「最大帧间跳变」：相邻帧变化量里最大的一个是中位数的几倍。分段采样的 SeedVR2 如果在段的
    接缝处有跳变，会体现在这个数突然变大上。"""
    plain = gray_frames(source, "1080:1920").astype(np.int16)
    sharp = gray_frames(sr).astype(np.int16)
    n = min(len(plain), len(sharp))
    d_plain = np.abs(np.diff(plain[:n], axis=0))
    d_sharp = np.abs(np.diff(sharp[:n], axis=0))
    still = d_plain.mean(axis=0) < STATIC  # 源片里几乎不动的像素
    flow_plain, flow_sharp = d_plain.mean(axis=(1, 2)), d_sharp.mean(axis=(1, 2))
    return {"frames": n, "still": float(still.mean()),
            "all": float(d_sharp.mean() / max(d_plain.mean(), 1e-6)),
            "still_ratio": float(d_sharp[:, still].mean() / max(d_plain[:, still].mean(), 1e-6)),
            "jump": float(flow_sharp.max() / max(float(np.median(flow_sharp)), 1e-6)),
            "jump_plain": float(flow_plain.max() / max(float(np.median(flow_plain)), 1e-6))}


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 成片验收")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--sr", action="store_true", help="再量一遍放大片段的闪烁（每镜几秒）")
    args = parser.parse_args()

    ep_dir = ROOT / "output" / args.ep
    film = ep_dir / f"{args.ep}_final.mp4"
    if not film.exists():
        print(f"没有找到成片 {film}")
        return 1
    info = ffprobe_json(film, "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels:"
                              "format=duration,size,bit_rate:format_tags=title,comment")
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    frames = int(ffprobe_json(film, "stream=nb_read_frames", "-select_streams", "v:0", "-count_frames")
                 ["streams"][0]["nb_read_frames"])
    fps_num, fps_den = (int(n) for n in video["r_frame_rate"].split("/"))
    fps = fps_num / fps_den
    tags = info["format"].get("tags", {})

    print(f"成片 {film.name}：{video['width']}×{video['height']} {video['codec_name']}，{video['r_frame_rate']} fps，"
          f"{frames} 帧，{float(info['format']['duration']):.3f} 秒，{int(info['format']['size']) / 1e6:.1f} MB，"
          f"{int(info['format']['bit_rate']) / 1e6:.1f} Mbps")
    if audio:
        print(f"音轨：{audio['codec_name']} {audio['sample_rate']}Hz {audio['channels']} 声道")
    print(f"元数据：title=「{tags.get('title')}」 comment=「{tags.get('comment')}」")

    timeline = json.loads((ep_dir / "timeline.json").read_text(encoding="utf-8"))
    manifest = json.loads((ep_dir / "audio" / "manifest.json").read_text(encoding="utf-8"))
    small = gray_frames(film, "270:480")
    diff = np.abs(np.diff(small.astype(np.int16), axis=0)).mean(axis=(1, 2))
    same = np.flatnonzero(diff < SAME)
    print(f"\n相邻帧几乎相同（平均差 < {SAME} 灰阶）：{len(same)} 处"
          + (f"，在第 {', '.join(str(n + 1) for n in same)} 帧之后" if len(same) else ""))

    lines = {seg["shot_id"]: ep_dir / "audio" / manifest[seg["shot_id"]]["file"]
             for seg in timeline["shots"] if (manifest.get(seg["shot_id"]) or {}).get("file")}
    clips = {sid: pcm(path) for sid, path in lines.items()} if lines else {}
    track = pcm(film) if clips else None  # 成片的音轨解码一次，查音画对位用

    print(f"\n{'镜号':<5}{'起止（秒）':<14}{'来源':<8}{'平均音量':>9}{'峰值':>8}{'响度':>11}  {'配音相对起点':<10}  切点处的画面差 / 附近最大值")
    cuts_ok = sync_ok = True
    for seg in timeline["shots"]:
        start, end = seg["start"], seg["end"]
        mean, peak = volume(film, start, end)
        level, _ = loudness(film, start, end)
        voiced = "人声" if seg["shot_id"] in clips else ""
        note = f"{mean:6.1f} dB{peak:6.1f} dB{level:6.1f} LUFS  {voiced}"
        if seg["shot_id"] in clips:
            lag, match = voice_lag(track, clips[seg["shot_id"]], start)
            on = abs(lag) <= 0.010 and match >= 0.8
            sync_ok &= on
            note += f"  {lag * 1000:+6.1f} 毫秒" + ("" if on else "  ← 没落在镜头起点上")
        if start > 0:
            at = round(start * fps) - 1  # diff[n] 是第 n 帧到第 n+1 帧的变化
            near = diff[max(0, at - 2): at + 3]
            landed = abs(int(near.argmax()) - (at - max(0, at - 2))) <= 1 and near.max() > 3 * float(np.median(diff))
            cuts_ok &= bool(landed)
            note += f"      {diff[at]:5.2f} / {near.max():5.2f}" + ("" if landed else "   ← 切点不在记的位置")
        print(f"{seg['shot_id']:<5}{start:6.2f}–{end:<6.2f}{seg['source']:<8}{note}")
    print(f"切点核对：{'每镜的切点都落在 timeline 记的位置（±1 帧）' if cuts_ok else '有切点对不上，见上面的 ←'}")
    if clips:
        print(f"音画核对：{'每句配音都落在 timeline 记的镜头起点上（±10 毫秒）' if sync_ok else '有配音比镜头起点早或晚了 10 毫秒以上，见上面的 ←'}")

    level, peak = loudness(film)
    loud_ok = abs(level - FILM_LUFS) <= 1.0 and peak <= FILM_TP + 0.5
    print(f"响度核对：整片 {level:.1f} LUFS，真峰值 {peak:.1f} dBTP"
          + (f"（合成时对准 {FILM_LUFS:g} LUFS、上限 {FILM_TP:g} dBTP）" if loud_ok
             else f"   ← 不在目标范围里（{FILM_LUFS:g} LUFS ±1，真峰值不超过 {FILM_TP + 0.5:g} dBTP）：这一版合成时没做响度归一？"))

    if args.sr:
        print("\n放大片段的闪烁：相邻帧的变化量是普通插值放大的几倍（接近 1 = 没有凭空加来回变的细节）；"
              "最大帧间跳变是中位数的几倍（源片 → 放大后，明显变大就是有接缝）")
        for seg in timeline["shots"]:
            if "剧照" in seg["source"]:
                continue  # 剧照版的关键帧没有「相邻帧」可比
            sr = next((ep_dir / folder / seg["file"] for folder in ("clips_seedvr", "clips_sr")
                       if (ep_dir / folder / seg["file"]).exists()), None)
            source = ep_dir / ("clips_lipsync" if "对口型" in seg["source"] else "clips") / seg["file"]
            if sr is None or not source.exists():
                print(f"{seg['shot_id']}  没有对应的放大片段，跳过")
                continue
            r = flicker(source, sr)
            print(f"{seg['shot_id']}  {r['frames']} 帧  静止像素占 {r['still'] * 100:3.0f}%  "
                  f"全部像素 {r['all']:.2f}×  只看静止像素 {r['still_ratio']:.2f}×  "
                  f"最大帧间跳变 {r['jump_plain']:.1f}× → {r['jump']:.1f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
