# -*- coding: utf-8 -*-
"""
生成文档里的配图。都从 output/ 里最新的成品取图，素材重出之后重跑一遍就同步了。

    python tools/build_doc_images.py              # 全部
    python tools/build_doc_images.py --only 04,07

编号对应 docs/images/ 下的文件名。07（成片剧照）要先合成成片，再按 output/EP01/timeline.json 里
每镜的起止时间取帧。08（室内下雨修复前后）的「修复前」固定用保留下来的旧片段，是这里唯一不取最新一版的地方。
04（关键帧）取的是最终交付的那一张：放大、修过脸的在 output/EP01/enhanced/，没做过的镜头就是生图直接出的。
09（放大前后）、10（对口型前后）要先各自跑出结果（tools/seedvr2.py、tools/lipsync.py），没跑的会跳过；
12（修脸对照实验）读 tools/face_restore_bench.py 的输出。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
from imaging import final_keyframe, latest_version  # noqa: E402

OUT = ROOT / "docs" / "images"
FONT = Path("C:/Windows/Fonts/msyh.ttc")
EP = ROOT / "output" / "EP01"
BG, FG = (255, 255, 255), (30, 30, 30)
GAP, PAD, LABEL = 8, 8, 28


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT), size)


def shot_sizes() -> dict[str, str]:
    shots = json.loads((ROOT / "assets" / "shots" / "EP01.json").read_text(encoding="utf-8"))
    return {s["shot_id"]: s.get("shot_size") or "" for s in shots}


def fit(img: Image.Image, w: int, h: int) -> Image.Image:
    """等比缩放到 w×h 以内。"""
    ratio = min(w / img.width, h / img.height)
    return img.resize((round(img.width * ratio), round(img.height * ratio)), Image.LANCZOS)


def grab(video: Path, index: int, scale: str | None = None) -> Image.Image:
    """取视频的第 index 帧（从 0 数）。scale 是可选的 ffmpeg 缩放参数，用来复现成片里的插值放大。"""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "f.png"
        vf = f"select=eq(n\\,{index})" + (f",{scale}" if scale else "")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vf", vf,
                        "-frames:v", "1", "-update", "1", str(out)], check=True)
        return Image.open(out).convert("RGB")


def grid(items: list[tuple[str, Image.Image]], columns: int, path: Path) -> None:
    """带标签的网格：items 是 (标签, 图)，同一张图里所有格子一样大。"""
    cell_w = max(img.width for _, img in items)
    cell_h = max(img.height for _, img in items)
    rows = -(-len(items) // columns)
    labels = [font(15)] * len(items)
    width = PAD + columns * (cell_w + GAP)
    for n, (text, _) in enumerate(items):  # 标签比格子宽的时候（场景卡的名字），画布拉宽，不截断
        x = PAD + (n % columns) * (cell_w + GAP)
        width = max(width, x + labels[n].getbbox(text)[2] + PAD)
    canvas = Image.new("RGB", (width, PAD + rows * (cell_h + LABEL + GAP)), BG)
    draw = ImageDraw.Draw(canvas)
    for n, (text, img) in enumerate(items):
        x = PAD + (n % columns) * (cell_w + GAP)
        y = PAD + (n // columns) * (cell_h + LABEL + GAP)
        draw.text((x, y + 2), text, font=labels[n], fill=FG)
        canvas.paste(img, (x, y + LABEL))
    canvas.save(path, **({"quality": 90} if path.suffix == ".jpg" else {}))
    print(f"{path.name}  {canvas.width}×{canvas.height}")


def keyframe_row(folder: Path, tag: str = "", only: set[str] | None = None,
                 final: bool = False) -> list[tuple[str, Image.Image]]:
    """按分镜表的顺序排（S03A 排在 S03 前面），不是按镜号排序。folder 里没有的镜头跳过。

    final=True 取这一镜最终交付的关键帧（放大、修过脸的优先，见 imaging.final_keyframe），
    标签里写明是哪一种；否则取生图模型直接出的原图。"""
    sizes = shot_sizes()
    items = []
    for sid, size in sizes.items():
        if final:
            path, how = final_keyframe(EP, sid)
        else:
            path, how = latest_version(folder, sid, "png"), tag
        if not path or (only and sid not in only):
            continue
        label = f"{sid} {size}" + (f" · {how}" if how else "")
        items.append((label, fit(Image.open(path).convert("RGB"), 246, 438)))
    return items


def build_01() -> None:
    # 对照组是早先按 8 镜出的，后来加的对白镜头（S03A / S07A）没有无参考图的版本，不进这张图；
    # 两边都取生图直接出的原图，比的才只是「有没有参考图」这一件事
    first8 = {sid for sid in shot_sizes() if len(sid) == 3}
    grid(keyframe_row(EP, "有参考图", first8) + keyframe_row(ROOT / "output" / "EP01_norefs", "无参考图", first8),
         8, OUT / "01-refs-vs-norefs.png")


def build_04() -> None:
    grid(keyframe_row(EP, final=True), 5, OUT / "04-keyframes.png")


def build_05() -> None:
    items = []
    for folder in sorted((ROOT / "assets" / "scenes").glob("SCN_*")):
        card = json.loads((folder / "card.json").read_text(encoding="utf-8"))
        note = "（已用 edit 去雨）" if card.get("edit") else ""
        items.append((f"{card['id']} {card['name']}{note}", fit(Image.open(folder / "empty_plate.png").convert("RGB"), 250, 444)))
    grid(items, len(items), OUT / "05-scenes.png")


def build_07() -> None:
    sizes = shot_sizes()
    timeline = json.loads((EP / "timeline.json").read_text(encoding="utf-8"))
    items = []
    for seg in timeline["shots"]:
        mid = round((seg["start"] + seg["end"]) / 2 * timeline["fps"])
        label = f"{seg['shot_id']} {sizes[seg['shot_id']]}  {seg['start']:.1f}–{seg['end']:.1f}s"
        items.append((label, fit(grab(EP / "EP01_final.mp4", mid), 270, 480)))
    grid(items, len(items), OUT / "07-final-film.jpg")


def build_08() -> None:
    sizes = shot_sizes()
    pairs = [("S01", "S01_v3.mp4", "S01_v4.mp4"), ("S02", "S02_v2.mp4", "S02_v4.mp4"),
             ("S03", "S03_v2.mp4", "S03_v3.mp4")]
    items = []
    for sid, before, after in pairs:
        for tag, name in (("修复前", before), ("修复后（edit 去雨）", after)):
            top = grab(EP / "clips" / name, 24).crop((0, 0, 704, 440))  # 灯的正下方，按原始分辨率 1:1 裁
            items.append((f"{sid} {sizes[sid]} · {tag}", top))
    grid(items, 2, OUT / "08-indoor-rain-before-after.jpg")


def build_09() -> None:
    """放大前后：同一帧，从成片分辨率上 1:1 裁同一块。普通插值 / 逐帧 4x-UltraSharp / 分段采样的 SeedVR2。"""
    source = EP / "clips" / "S03_v3.mp4"
    panels = [("普通插值放大（第一版成片）", grab(source, 32, "scale=1080:1920"))]
    for label, folder in (("4x-UltraSharp 逐帧放大", "clips_sr"), ("SeedVR2 放大（现在的成片）", "clips_seedvr")):
        if (EP / folder / "S03_v3.mp4").exists():
            panels.append((label, grab(EP / folder / "S03_v3.mp4", 32)))
    if len(panels) == 1:
        print("跳过 09：还没有放大片段（先跑 tools/seedvr2.py）")
        return
    box = (300, 640, 780, 1120)  # 脸和眉眼
    grid([(label, image.crop(box)) for label, image in panels], len(panels), OUT / "09-sr-before-after.jpg")


def build_10() -> None:
    """对口型前后：S03A 里嘴张开最大的 4 帧，上排是原片段（嘴一直闭着），下排是对口型后的同一帧。
    每格是从嘴向外扩的一块正方形，按原始分辨率裁出来再放大到同一尺寸。"""
    synced = EP / "clips_lipsync" / "S03A_v1.mp4"
    source = EP / "clips_lipsync" / "S03A_v1_25fps.mp4"
    if not (synced.exists() and source.exists()):
        print("跳过 10：还没有对口型片段（先跑 tools/lipsync.py）")
        return
    import cv2
    import numpy as np
    sys.path.insert(0, str(ROOT / "tools"))
    import lipsync
    from landmarks import FaceLandmarks, mouth_box

    marks = FaceLandmarks()
    after, before = lipsync.decode(synced), lipsync.decode(source)
    opening = np.array(lipsync.mouth_series(marks, after)["series"])
    picked = sorted(int(n) for n in np.argsort(opening)[-4:])
    side = 2.6  # 正方形的边 = 嘴宽 × side：从鼻子下面到下巴
    items = []
    for tag, clip in (("原片段", before), ("LatentSync 对口型后", after)):
        for index in picked:
            box = mouth_box(marks(after[index]), 0.0)
            half = (box[2] - box[0]) * side / 2
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2 + half * 0.05
            height, width = clip[index].shape[:2]
            x1, y1 = int(round(min(max(0, cx - half), width - 2 * half))), int(round(min(max(0, cy - half), height - 2 * half)))
            crop = clip[index][y1:y1 + int(2 * half), x1:x1 + int(2 * half)]
            crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((300, 300), Image.LANCZOS)
            items.append((f"{tag} · 第 {index} 帧（{index / lipsync.FPS:.2f}s）", crop))
    grid(items, 4, OUT / "10-lipsync-before-after.jpg")


def build_12() -> None:
    """修脸对照实验：同一块脸，在成片分辨率上 1:1 裁出来。生图原图 / 整张放大（流水线的做法）/
    单独把脸裁出来再放大的两种做法。数字是脸本体的拉普拉斯方差。素材由 tools/face_restore_bench.py --keyframes 生成。"""
    record = ROOT / "output" / "_probe" / "facerestore" / "keyframes.json"
    if not record.exists():
        print("跳过 12：还没有修脸实验的结果（先跑 tools/face_restore_bench.py --keyframes）")
        return
    columns = (("raw", "生图原图"), ("A", "整张放大 ×2（流水线的做法）"), ("B", "单独裁脸，一次 ×4"), ("C", "单独裁脸，×2 再 ×2"))
    items = []
    for rec in json.loads(record.read_text(encoding="utf-8"))["items"]:
        if rec.get("skipped"):
            continue
        scores = {name[0]: value["face_only"] for name, value in rec["sharpness"].items()}
        for key, how in columns:
            path = record.parent / f"{rec['shot_id']}_{key}.png"
            if not path.exists():
                continue
            image = Image.open(path).convert("RGB")
            image = image.resize((400, round(image.height * 400 / image.width)), Image.LANCZOS)
            score = rec.get("sharpness_raw") if key == "raw" else scores.get(key)
            items.append((f"{rec['shot_id']} · {how} · 清晰度 {score}", image))
    if items:
        grid(items, 4, OUT / "12-face-restore.jpg")


BUILDERS = {"01": build_01, "04": build_04, "05": build_05, "07": build_07, "08": build_08, "09": build_09,
            "10": build_10, "12": build_12}


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 生成文档配图")
    parser.add_argument("--only", help="只生成这些编号，逗号分隔，如 04,07")
    args = parser.parse_args()
    wanted = [s.strip() for s in (args.only or "").split(",") if s.strip()] or sorted(BUILDERS)
    for key in wanted:
        BUILDERS[key]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
