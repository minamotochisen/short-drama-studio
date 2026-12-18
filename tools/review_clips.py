# -*- coding: utf-8 -*-
"""
视频片段肉眼复查：每段等间隔抽几帧，排成一张网格图（一行一段），一次看完整集。

自动质检只管静态关键帧；视频阶段目前只能靠人看，所以把「抽帧 + 拼图」做成一条命令。
重点看三件事：人物是不是同一个人、动作是否连贯、小道具有没有形变。

    python tools/review_clips.py --ep EP01                    # 每段抽 7 帧 -> output/_probe/video/EP01_review.jpg
    python tools/review_clips.py --ep EP01 --shots S03,S04    # 只看这几段
    python tools/review_clips.py --ep EP01 --frames 5 --width 240
    python tools/review_clips.py --ep EP01 --shots S01,S03 --crop 0,0,704,440   # 只看顶部，原始分辨率
    python tools/review_clips.py --ep EP01 --sr --width 270                   # 看成片里实际用的（放大后的）片段

缩略图只能看构图和大问题。细的东西——室内的一两根雨丝、多出来的一根手指——缩到 260 像素宽就看不见了，
所以成片之后要挑容易出问题的区域，用 --crop 按原始分辨率（源片 704×1280 的坐标）再看一遍。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
from imaging import _label_font, _pillow, latest_version  # noqa: E402


def probe(clip: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(clip)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    stream = json.loads(result.stdout)["streams"][0]
    return {"width": int(stream["width"]), "height": int(stream["height"]),
            "frames": int(stream["nb_read_frames"])}


def grab(clip: Path, index: int, width: int, crop: tuple[int, int, int, int] | None = None) -> "object":
    """抽一帧。width 为 0 表示不缩放（配合 --crop 看原始分辨率）。"""
    filters = f"select=eq(n\\,{index})"
    if crop:
        filters += f",crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}"
    if width:
        filters += f",scale={width}:-1"
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(clip), "-vf", filters,
         "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, check=True)
    import io
    Image, _ = _pillow()
    return Image.open(io.BytesIO(result.stdout)).convert("RGB")


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 视频片段复查")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--shots", help="只看这些镜头，逗号分隔")
    parser.add_argument("--frames", type=int, default=7, help="每段抽几帧，默认 7")
    parser.add_argument("--width", type=int, default=260, help="每帧缩到多宽，默认 260；给了 --crop 时默认不缩放")
    parser.add_argument("--crop", help="只看画面的一块：x,y,w,h（源片 704×1280 的坐标；加 --sr 时是成片 1080×1920 的坐标），按原始分辨率看")
    parser.add_argument("--sr", action="store_true", help="看放大后的片段（clips_seedvr/，成片里用的就是它）；没有放大片段的镜头退回源片段")
    parser.add_argument("--out", help="复查图的输出路径")
    args = parser.parse_args()

    crop = None
    if args.crop:
        try:
            crop = tuple(int(v) for v in args.crop.split(","))
            assert len(crop) == 4 and crop[0] >= 0 and crop[1] >= 0 and crop[2] > 0 and crop[3] > 0
        except (ValueError, AssertionError):
            print("--crop 要写成 x,y,w,h，例如 0,0,704,440")
            return 2
        if args.width == 260:  # 没显式给宽度：看原始分辨率
            args.width = 0

    shots = json.loads((ROOT / "assets" / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    if args.shots:
        only = {s.strip() for s in args.shots.split(",") if s.strip()}
        shots = [s for s in shots if s["shot_id"] in only]

    clips_dir = ROOT / "output" / args.ep / "clips"
    rows = []
    for shot in shots:
        clip = latest_version(clips_dir, shot["shot_id"], "mp4") if clips_dir.exists() else None
        if not clip:
            print(f"跳过 {shot['shot_id']}：没有视频片段")
            continue
        source = "源片段"
        if args.sr and (clips_dir.parent / "clips_seedvr" / clip.name).exists():
            clip, source = clips_dir.parent / "clips_seedvr" / clip.name, "放大后"
        info = probe(clip)
        picks = sorted({round(i * (info["frames"] - 1) / (args.frames - 1)) for i in range(args.frames)})
        tiles = [grab(clip, index, args.width, crop) for index in picks]
        label = f"{shot['shot_id']}  {shot.get('shot_size', '')}  {clip.name}  {info['frames']} 帧  {source}"
        if crop:
            label += f"  区域 x{crop[0]} y{crop[1]} {crop[2]}×{crop[3]}（原始分辨率）"
        rows.append((label, tiles, picks))
        print(label)

    if not rows:
        print("没有可复查的片段")
        return 1

    Image, ImageDraw = _pillow()
    font, small = _label_font(16), _label_font(13)
    gap, head = 6, 24
    tile_w, tile_h = rows[0][1][0].size
    sheet = Image.new("RGB", (len(rows[0][1]) * (tile_w + gap) + gap,
                              len(rows) * (tile_h + head + gap) + gap), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for row, (label, tiles, picks) in enumerate(rows):
        top = gap + row * (tile_h + head + gap)
        draw.text((gap, top + 3), label, fill=(30, 30, 30), font=font)
        for column, tile in enumerate(tiles):
            left = gap + column * (tile_w + gap)
            sheet.paste(tile, (left, top + head))
            draw.text((left + 4, top + head + 4), f"f{picks[column]}", fill=(255, 255, 255), font=small)

    out = Path(args.out) if args.out else (
        ROOT / "output" / "_probe" / "video" / f"{args.ep}_review{'_crop' if crop else ''}.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=92)
    print(f"\n复查图 {sheet.size[0]}×{sheet.size[1]} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
