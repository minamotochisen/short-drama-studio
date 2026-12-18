# -*- coding: utf-8 -*-
"""
成片：把各镜的视频片段和配音拼成一集，压上字幕。

    python bridge/assemble.py --ep EP01                # 用 output/EP01/clips/ 下的片段
    python bridge/assemble.py --ep EP01 --sr           # 用放大过的片段（优先 SeedVR2 视频超分，其次 4x-UltraSharp 逐帧超分）
    python bridge/assemble.py --ep EP01 --keyframes    # 没有视频时，用关键帧做动态剧照版
    python bridge/assemble.py --ep EP01 --keyframes --sr   # 剧照版用放大、修过脸的关键帧（enhanced/），没有的镜头退回原图
    python bridge/assemble.py --ep EP01 --bgm 环境音.wav   # 铺背景音，人声出现时自动压低
    python bridge/assemble.py --ep EP01 --out 试片.mp4     # 试参数：另存，不覆盖正式成片和 timeline.json
    python bridge/assemble.py --ep EP01 --jobs 1           # 按顺序归一化（默认几个镜头同时跑）

处理分三步：
  1. 归一化：每个片段统一成 1080×1920、30fps、48k 立体声（16fps 源片用运动插值补成 30fps）；
     片段比配音短才定格最后一帧等配音说完（再多留 0.3 秒）；片段盖得住配音就按片段自己的长度。中间文件是 MKV + 无损 PCM 音频，见 normalize() 里的说明。
     一镜一个 ffmpeg，默认几个镜头同时跑（--jobs）：运动插值一个进程吃不满多核机器，实测两镜并行和一镜单独跑一样快
  2. 拼接：concat 无损串联
  3. 字幕、标识与声音：按每镜的起止时间生成 ASS 字幕压进画面，左上角叠加常驻的「AI 生成内容」标签；
     铺背景音（人声出现时自动压低）；最后做响度归一，声音编成 AAC

响度归一（默认开，--no-loudness 关）：每句配音先拉到同一个响度（edge-tts 合成的句子之间差着两三个 dB），
整片再对准 -16 LUFS、真峰值不超过 -1.5 dBTP，这是短视频平台的常见标准。不做归一的时候这一集是 -25.3 LUFS。

每镜在成片里的实际起止时间写进 output/<ep>/timeline.json（复查和文档配图用它定位）。

AI 标识是《人工智能生成合成内容标识办法》的硬要求，所以默认开启：画面上有显式标签，文件元数据里也有说明。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from audio import FILM_LUFS, FILM_TP, SILENT, VOICE_LUFS, loudness  # noqa: E402
from imaging import final_keyframe, latest_version  # noqa: E402
from tts import duration_of  # noqa: E402

W, H, FPS, SR = 1080, 1920, 30, 48000
DEFAULT_JOBS = 8                  # 同时归一化几个镜头：每个是一个 ffmpeg 进程。实测整集 10 镜：4 路 137 秒，10 路 92 秒，按顺序 378 秒

# 源片 16fps → 成片 30fps。直接重复帧会卡：多数画面停 2 帧，但每 8 个画面有 1 个只停 1 帧，
# 每秒两次不规则的小跳（实测相邻帧差：0.04 3.80 0.04 3.29 … 5.53 2.86）。
# 所以默认用运动插值补出中间帧；在慢动作镜头上逐帧看过，雨丝、手指、杯口都没有可见变形。
FRAME_RATE = {
    "interp": f"minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
    "slow": f"setpts=PTS*16/15,fps={FPS}",  # 放慢 6.25%：16fps 变 15fps，每个画面正好停 2 帧，节奏均匀但略有慢动作感
    "dup": f"fps={FPS}",                    # 直接重复帧：最快，有不规则卡顿
}


def run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError("ffmpeg 失败:\n" + " ".join(cmd) + "\n" + result.stderr[-1500:])


def count_frames(path: Path) -> int:
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                             "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    return int(result.stdout.strip())


def _ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}.{int((seconds - int(seconds)) * 100):02d}"


AI_LABEL = "AI 生成内容 · 人物与剧情均为虚构"
AI_META = "本视频由人工智能生成，人物、剧情均为虚构演绎"


def write_ass(path: Path, cues: list[tuple[float, float, str, bool]], title: str,
              ai_label: tuple[float, float] | None = None) -> None:
    head = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\n"
        "WrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        # 字幕用半透明底条（BorderStyle 3）：实测白字黑边压在白色 T 恤上对比度不够
        "Style: Line,Microsoft YaHei,62,&H00FFFFFF,&H00FFFFFF,&H00000000,&H50000000,0,0,0,0,100,100,1,0,3,12,0,2,80,80,230,1\n"
        "Style: Narration,Microsoft YaHei,56,&H00FFFFFF,&H00FFFFFF,&H00000000,&H50000000,0,0,0,0,100,100,1,0,3,12,0,1,80,80,230,1\n"
        # 显式标识：左上角半透明底条。竖屏短视频顶部约 150 像素会被平台界面挡住，所以留出 180 的边距
        "Style: AITag,Microsoft YaHei,30,&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,0,0,0,0,100,100,1,0,3,10,0,7,40,40,180,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},{'Narration' if narration else 'Line'},,0,0,0,,{text}"
             for start, end, text, narration in cues]
    if ai_label:
        lines.append(f"Dialogue: 1,{_ass_time(ai_label[0])},{_ass_time(ai_label[1])},AITag,,0,0,0,,{AI_LABEL}")
    path.write_text(head + "\n".join(lines) + "\n", encoding="utf-8-sig")


def normalize(clip: Path | None, audio: Path | None, out: Path, hold: float | None = None,
              keyframe: Path | None = None, frame_rate: str = "interp", voice_gain: float = 0.0) -> float:
    """统一规格。voice_gain 是这句配音要补的增益（dB）。返回这一镜的时长。"""
    clip_dur = duration_of(clip) if clip else 0.0
    if clip and frame_rate == "slow":
        clip_dur *= 16 / 15  # 放慢之后片段变长，按放慢后的时长留画面（只对 16fps 的源片成立）
    audio_dur = duration_of(audio) if audio else 0.0
    # 片段自己盖住了配音（没配音，或对过口型的片段——它的帧数就是跟着配音出的）：按片段的长度。
    # 对过口型的片段比分镜表短：定格到分镜表的时长，句尾会多出半秒静止画面；凑到「配音 + 0.3 秒」，
    # 实际出的画面又会比记下的时长短一两帧，后面的切点跟着提前、越往后错得越多（check_film 都会报出来）。
    # 片段比配音短（配音没说完画面就没了）才定格最后一帧等它说完，再多留 0.3 秒
    target = clip_dur if clip and clip_dur >= audio_dur else max(clip_dur, audio_dur + 0.3, 1.0)
    if hold and (not clip or clip_dur >= hold):  # 分镜表写的时长用来裁；剧照版没有片段，就是它决定停多久
        target = max(target, hold)
    # 帧率转换放在放大之前做：在源分辨率上算，又快、插值块又小。
    # 运动插值是双向的，补不出最后两帧（要等到后一帧才能算中间帧），片段会短 0.1 秒左右；
    # 所以先把末帧克隆几帧接在后面，插完再按目标时长裁掉
    pre = "tpad=stop_mode=clone:stop_duration=0.25," if frame_rate == "interp" else ""
    vf = (f"{pre}{FRAME_RATE[frame_rate]},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
          f"tpad=stop_mode=clone:stop_duration=60,trim=duration={target:.3f},setpts=PTS-STARTPTS")
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if clip:
        cmd += ["-i", str(clip)]
    else:  # 关键帧做「动态剧照」：缓慢推近，避免整段静止
        cmd += ["-loop", "1", "-t", f"{target:.3f}", "-i", str(keyframe)]
        vf = f"zoompan=z='min(zoom+0.0006,1.12)':d=1:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={W}x{H}:fps={FPS}," \
             f"trim=duration={target:.3f},setpts=PTS-STARTPTS"
    if audio:
        cmd += ["-i", str(audio)]
    else:
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=stereo"]
    # 中间文件用 MKV + 无损 PCM：AAC 的首包时间戳是负的（编码器固有的 1024 个采样延迟），
    # 拼接时 ffmpeg 会把画面整体后移 21 毫秒，成片片头因此多出一帧重复帧、每个切点都晚 1 帧
    sound = ["-c:a", "pcm_s16le"] if out.suffix.lower() == ".mkv" else ["-c:a", "aac", "-b:a", "192k"]
    voice = f",volume={voice_gain:.2f}dB" if voice_gain else ""
    cmd += ["-vf", vf, "-af", f"apad{voice}", "-t", f"{target:.3f}",
            "-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            *sound, "-ar", str(SR), "-ac", "2", "-fps_mode", "cfr", str(out)]
    run(cmd)
    # 画面按整帧取，声音按片段的精确时长截：每镜的声音会比画面短 0–13 毫秒（对过口型的片段短到 66 毫秒）。
    # 拼接之后画面是连续的，声音却一镜比一镜早——10 镜的成片里最后一句台词比口型早 36 毫秒，镜头越多差得越多。
    # 所以数一下这一镜实际出了几帧，把声音补齐到同样的长度（补的是句尾的静音）；画面原样拷贝，一个字节不动
    frames = count_frames(out)
    if frames / FPS - target > 0.0005:
        padded = out.with_name(f"{out.stem}_pad{out.suffix}")
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-map", "0", "-af", "apad",
             "-t", f"{frames / FPS:.6f}", "-c:v", "copy", *sound, str(padded)])
        padded.replace(out)
    return target


def limiter_chain(gain: float) -> str:
    """补上增益，再把真峰值压在上限以内（前瞻限幅器）。level=false：不让它把输出自动抬回 0 dB。"""
    return f"volume={gain:.2f}dB,alimiter=limit={10 ** (FILM_TP / 20):.4f}:level=false"


def master_gain(mix: Path) -> tuple[float, float, float]:
    """整片要补多少增益：补上之后积分响度到 FILM_LUFS，真峰值不超过 FILM_TP。
    限幅器把最响的几个峰值压回去之后，整体响度会再低一点，所以量一次、修一次，最多三轮。
    返回（增益 dB，最终的积分响度 LUFS，最终的真峰值 dBTP）。"""
    level, _ = loudness(mix)
    gain, trial = FILM_LUFS - level, mix.with_name("trial.wav")
    for _ in range(3):
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mix), "-af", limiter_chain(gain),
             "-c:a", "pcm_s16le", str(trial)])
        level, peak = loudness(trial)
        if abs(level - FILM_LUFS) <= 0.2 and peak <= FILM_TP + 0.3:
            break
        gain += FILM_LUFS - level
    trial.unlink(missing_ok=True)
    return gain, level, peak


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 成片")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--keyframes", action="store_true", help="没有视频片段，用关键帧做动态剧照")
    parser.add_argument("--sr", action="store_true",
                        help="用放大过的素材：视频片段优先 clips_seedvr/（tools/seedvr2.py，分段采样），"
                             "其次 clips_sr/（tools/superres.py，逐帧）；剧照版用 enhanced/ 里放大过的关键帧；"
                             "没放大的镜头退回普通素材")
    parser.add_argument("--shots", help="只拼这些镜头，逗号分隔")
    parser.add_argument("--no-subs", action="store_true")
    parser.add_argument("--no-ai-label", action="store_true", help="不叠加「AI 生成内容」标识（不建议，发布平台会要求）")
    parser.add_argument("--bgm", help="背景音乐或环境音文件，可选")
    parser.add_argument("--bgm-gain", type=float, default=0.25,
                        help="背景音的增益，默认 0.25（适合正常电平的音乐）；程序合成的环境音电平偏低，用 0.35 左右")
    parser.add_argument("--frame-rate", choices=sorted(FRAME_RATE), default="interp",
                        help="源片 16fps 转成 30fps 的方式：interp 运动插值（默认，约 2 分钟）/ slow 放慢 6% / dup 重复帧")
    parser.add_argument("--out", help="成片另存到这个路径（试参数用；这时不覆盖 EP01_final.mp4，也不写 timeline.json）")
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS,
                        help=f"同时归一化几个镜头，每个是一个 ffmpeg 进程。默认 {DEFAULT_JOBS}；填 1 按顺序来")
    parser.add_argument("--no-loudness", action="store_true",
                        help="不做响度归一（默认每句配音拉到同一响度，整片对准 -16 LUFS、真峰值不超过 -1.5 dBTP）")
    args = parser.parse_args()

    from project import Project, data_root
    project = Project(data_root())
    shots = json.loads((project.assets / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    if args.shots:
        only = set(filter(None, args.shots.split(",")))
        shots = [s for s in shots if s["shot_id"] in only]
    ep_dir = data_root() / "output" / args.ep
    manifest_path = ep_dir / "audio" / "manifest.json"
    audio_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    work = ep_dir / "_norm"
    work.mkdir(parents=True, exist_ok=True)

    # 第一遍：只挑素材，不生成。每一镜用什么片段、什么关键帧、有没有配音
    plan = []
    for shot in shots:
        sid = shot["shot_id"]
        clips_dir = ep_dir / "clips"
        latest_clip = latest_version(clips_dir, sid, "mp4") if clips_dir.exists() else None
        clip, how = latest_clip, "视频"
        if args.sr and latest_clip:
            lipsynced = (ep_dir / "clips_lipsync" / latest_clip.name).exists()  # 对过口型的镜头，放大的是对口型后的片段
            for folder, label in (("clips_seedvr", "视频·SeedVR2"), ("clips_sr", "视频·超分")):
                sr_clip = latest_version(ep_dir / folder, sid, "mp4") if (ep_dir / folder).exists() else None
                if sr_clip and sr_clip.name == latest_clip.name:  # 只认最新那一版视频的放大片段
                    clip, how = sr_clip, label + ("·对口型" if lipsynced else "")
                    break
            else:
                print(f"{sid}：放大的片段不是最新一版（视频是 {latest_clip.name}），这一镜用普通片段")
        # 关键帧优先用放大、修过脸的（enhanced/），没有才用生图模型直接出的
        latest_frame, frame_how = final_keyframe(ep_dir, sid) if args.sr else (latest_version(ep_dir, sid, "png"), "生图")
        still = "剧照" if not args.sr else ("剧照·" + frame_how)  # 这一镜按剧照处理时的来源
        if args.keyframes:
            clip = None
        frames = [latest_frame] if latest_frame else []
        if not clip and not frames:
            print(f"跳过 {sid}：既没有视频片段也没有关键帧")
            continue
        info = audio_manifest.get(sid) or {}
        audio = ep_dir / "audio" / info["file"] if info.get("file") else None
        plan.append({"shot": shot, "sid": sid, "clip": clip, "how": how, "still": still,
                     "frame": frames[-1] if frames else None, "audio": audio,
                     "hold": float(shot.get("duration_sec") or 0) or None, "segment": work / f"{sid}.mkv"})
    if not plan:
        print("没有可用镜头")
        return 1

    # 响度归一的前一半：每句配音拉到同一个响度。数字静音不去拉，拉了只会放大噪声
    voice_gains = {}
    if not args.no_loudness:
        for item in plan:
            if item["audio"]:
                level, _ = loudness(item["audio"])
                if level > SILENT:
                    voice_gains[item["sid"]] = max(-12.0, min(12.0, VOICE_LUFS - level))
        if voice_gains:
            print("配音拉到同一响度：" + "，".join(f"{sid} {gain:+.1f} dB" for sid, gain in voice_gains.items()))

    def build(item: dict) -> dict:
        item["length"] = normalize(item["clip"], item["audio"], item["segment"], item["hold"], keyframe=item["frame"],
                                   frame_rate=args.frame_rate, voice_gain=voice_gains.get(item["sid"], 0.0))
        return item

    # 归一化：一镜一个 ffmpeg。运动插值一个进程吃不满多核机器，几个镜头同时跑，总时间接近最慢的那一镜
    started, workers = time.time(), max(1, min(args.jobs, len(plan)))
    if workers > 1:
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            for finished, item in enumerate(pool.map(build, plan), 1):
                print(f"归一化 {finished}/{len(plan)}  {item['sid']} {item['length']:.2f}s", flush=True)
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown()
    else:
        for item in plan:
            build(item)

    # 第二遍：按顺序记时间表和字幕。每镜的位置按整帧计（-t 落在两帧之间会有零头）。
    # 时间表和字幕都用它，成片里的切点才对得上
    segments, cues, timeline, done = [], [], [], 0
    for item in plan:
        sid, shot = item["sid"], item["shot"]
        segments.append(item["segment"])
        count = count_frames(item["segment"])
        start, end = round(done / FPS, 3), round((done + count) / FPS, 3)
        timeline.append({"shot_id": sid, "start": start, "end": end,
                         "source": item["how"] if item["clip"] else item["still"],
                         "file": (item["clip"] or item["frame"]).name})
        done += count
        text = (shot.get("line_text") or "").strip()
        if text:
            shown = ((audio_manifest.get(sid) or {}).get("duration") or item["length"]) + 0.3
            cues.append((start, min(start + shown, end), text,
                         (shot.get("line_type") or "NONE") == "VOICEOVER"))
        print(f"{sid}  {item['length']:5.2f}s  {item['how'] if item['clip'] else item['still']}  {'配音' if item['audio'] else ''}")
    print(f"归一化 {len(plan)} 镜用了 {time.time() - started:.0f} 秒（{workers} 路并行）")

    listing = work / "list.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in segments), encoding="utf-8")
    joined = work / "joined.mkv"
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c", "copy", str(joined)])

    final = Path(args.out) if args.out else ep_dir / f"{args.ep}_final.mp4"
    label = None if args.no_ai_label else (0.0, duration_of(joined))
    show_subs = bool(cues) and not args.no_subs
    if show_subs or label:
        write_ass(work / "subs.ass", cues if show_subs else [], args.ep, ai_label=label)
        vf = "ass='" + (work / "subs.ass").as_posix().replace(":", "\\:") + "'"
    else:
        vf = "null"

    def sound(finish: str = "") -> str:
        """成片声音的滤波图。输入 0 是拼好的成片（画面 + 人声），输入 1 是背景音：铺上去，人声出现时自动压低
        （侧链压缩）。finish 接在最后（空串就是不动）。只渲染声音时也用同一张图，量的就是最后要编出来的那段声音。"""
        if args.bgm:
            graph = (f"[1:a]volume={args.bgm_gain}[m];[0:a]asplit=2[v1][v2];[m][v2]sidechaincompress=threshold=0.03:ratio=12:"
                     "attack=40:release=500[duck];[v1][duck]amix=inputs=2:duration=first:normalize=0[mix]")
        else:
            graph = "[0:a]anull[mix]"
        return f"{graph};[mix]{finish or 'anull'}[a]"

    gain = None
    if not args.no_loudness:
        # 响度归一的后一半：把混好的声音单独渲染一遍（只有声音，几秒钟），定下整片要补多少增益，再去编码画面
        mix = work / "mix.wav"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(joined),
             *(["-stream_loop", "-1", "-i", args.bgm] if args.bgm else []),
             "-filter_complex", sound(), "-map", "[a]", "-t", f"{duration_of(joined):.3f}", "-c:a", "pcm_s16le", str(mix)])
        level, _ = loudness(mix)
        if level > SILENT:  # 整片都没有声音（假客户端的剧照版）就没有什么可归一的
            gain, level, peak = master_gain(mix)
            print(f"响度归一：整片 {level:.1f} LUFS（目标 {FILM_LUFS}），真峰值 {peak:.1f} dBTP（上限 {FILM_TP}），"
                  f"补了 {gain:+.1f} dB")
        mix.unlink(missing_ok=True)

    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(joined)]
    if args.bgm:
        cmd += ["-stream_loop", "-1", "-i", args.bgm]
    cmd += ["-filter_complex", f"[0:v]{vf}[v];{sound(limiter_chain(gain) if gain is not None else '')}",
            "-map", "[v]", "-map", "[a]"]
    # 隐式标识：写进文件元数据；恒定 30fps：拼接后的时间戳有细小空隙，输出时统一。声音在这里才编成 AAC
    cmd += ["-metadata", f"comment={AI_META}", "-metadata", f"title={args.ep}（AI 生成）"]
    cmd += ["-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-fps_mode", "cfr", "-movflags", "+faststart", str(final)]
    run(cmd)
    if not args.out:
        (ep_dir / "timeline.json").write_text(json.dumps(
            {"ep": args.ep, "fps": FPS, "size": [W, H], "shots": timeline}, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in list(work.glob("*.mkv")) + list(work.glob("*.mp4")):
        path.unlink()
    print(f"\n成片 {len(segments)} 镜，总时长 {duration_of(final):.1f} 秒 -> {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
