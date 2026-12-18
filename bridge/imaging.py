# -*- coding: utf-8 -*-
"""
图像小工具：裁正脸锚点图、裁头肩参考图、拼对比图、读取图片尺寸。

裁切都优先用人脸检测找到人脸框（bridge/qa.py 的 YuNet），
没有检测能力时退回到按构图经验裁切（母版是全身正面照，脸在画面上方正中）。
"""
from __future__ import annotations

import re
from pathlib import Path

_DETECTOR = None
_TRIED = False


def _pillow():
    try:
        from PIL import Image, ImageDraw  # noqa: WPS433
        return Image, ImageDraw
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("需要 Pillow：pip install pillow") from exc


def _detector():
    """共享一个人脸检测器；只尝试初始化一次，依赖或模型缺失时返回 None。"""
    global _DETECTOR, _TRIED
    if not _TRIED:
        _TRIED = True
        try:
            from qa import FaceQA
            detector = FaceQA(Path(__file__).resolve().parent.parent / "models" / "qa")
            _DETECTOR = detector if detector.ready else None
        except Exception:
            _DETECTOR = None
    return _DETECTOR


def _face_box(src: str | Path, image, heuristic: tuple[float, float]) -> tuple[int, int, int, int, str]:
    """人脸框 (x, y, w, h) 和用的方法。检测不到时按经验值造一个框：
    heuristic = (脸宽占画面宽度的比例, 框上缘在画面高度的比例)。"""
    width, height = image.size
    detector = _detector()
    box = detector.largest_box(src) if detector else None
    if box:
        x, y, w, h = box
        return x, y, w, h, "face-detect"
    ratio, top = heuristic
    w = int(width * ratio)
    return width // 2 - w // 2, int(height * top), w, int(w * 1.4), "heuristic"


def _square_around(image, cx: int, cy: int, side: int):
    """以 (cx, cy) 为中心裁正方形，越界的部分贴到画面边上。"""
    width, height = image.size
    left = max(0, min(width - side, cx - side // 2))
    top = max(0, min(height - side, cy - side // 2))
    return image.crop((left, top, left + side, top + side))


def crop_face(src: str | Path, dst: str | Path, margin: float = 0.9) -> tuple[int, int, str]:
    """从正脸特写裁出正脸锚点（正方形，含肩颈）。返回 (宽, 高, 用的方法)。"""
    Image, _ = _pillow()
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = img.convert("RGB")
        x, y, w, h, method = _face_box(src, img, (0.45, 0.05))
        side = int(w * (1 + margin))
        cy = int(y + h * 0.6)  # 以面部为中心略偏下，带上肩颈
        crop = _square_around(img, x + w // 2, cy, side)
        crop.save(dst)
        return crop.size[0], crop.size[1], method


def upper_body_crop(src: str | Path, dst: str | Path, size: tuple[int, int] = (768, 1024),
                    backdrop: tuple[int, int, int] = (0xE6, 0xE8, 0xEC)) -> tuple[int, int, str]:
    """从全身母版里裁出头肩部分，补成竖幅小图。只用来锁定「正脸特写」这一步的构图。

    直接把全身照喂给模型让它出特写，它时而出特写、时而保持全身，构图不受控；
    先把头肩区域裁出来当参考，模型就只会照着这个构图把脸画清楚。
    返回 (宽, 高, 用的方法)。"""
    Image, _ = _pillow()
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = img.convert("RGB")
        x, y, w, h, method = _face_box(src, img, (0.15, 0.0))
        side = int(w * 2.6)  # 头 + 肩 + 一截胸口
        cy = int(y + h * 1.15)
        crop = _square_around(img, x + w // 2, cy, side)

    canvas_w, canvas_h = size
    scale = canvas_h / crop.size[1]
    crop = crop.resize((max(1, round(crop.size[0] * scale)), canvas_h), Image.LANCZOS)
    canvas = Image.new("RGB", size, backdrop)
    left = (canvas_w - crop.size[0]) // 2  # 比画布宽时 left 为负，paste 会自动从两侧对称裁掉
    canvas.paste(crop, (left, 0))
    canvas.save(dst)
    return canvas.size[0], canvas.size[1], method


def _label_font(size: int = 16):
    """标签用的字体：优先能显示中文的系统字体，都没有时退回 Pillow 默认字体（中文会变成方块）。"""
    from PIL import ImageFont  # noqa: WPS433
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc",
                 "NotoSansCJK-Regular.ttc", "PingFang.ttc", "Hiragino Sans GB.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def contact_sheet(paths: list, dst: str | Path, thumb: tuple[int, int] = (270, 480),
                  labels: list[str] | None = None) -> tuple[int, int]:
    """把几张图等比缩小后排成一行，方便一眼比较。labels 可选，写在每张图上方。"""
    Image, ImageDraw = _pillow()
    tiles = []
    for path in paths:
        with Image.open(path) as img:
            tile = img.convert("RGB")
            tile.thumbnail(thumb, Image.LANCZOS)
            tiles.append(tile)
    if not tiles:
        raise ValueError("contact_sheet 没有收到图片")
    font, head = _label_font(), 28 if labels else 0
    width = sum(t.size[0] for t in tiles) + 12 * (len(tiles) - 1)
    height = max(t.size[1] for t in tiles) + head
    sheet = Image.new("RGB", (width, height), "white")
    x = 0
    for index, tile in enumerate(tiles):
        sheet.paste(tile, (x, head))
        if labels and index < len(labels):
            ImageDraw.Draw(sheet).text((x + 4, 6), labels[index], fill=(40, 40, 40), font=font)
        x += tile.size[0] + 12
    sheet.save(dst)
    return sheet.size


def latest_version(folder: str | Path, stem: str, suffix: str):
    """取 <stem>_v<N>.<suffix> 里版本号最大的那个。按数字比版本号，不能按文件名排序（v10 会排在 v2 前面）。"""
    best, best_version = None, -1
    for path in Path(folder).glob(f"{stem}_v*.{suffix}"):
        match = re.fullmatch(rf"{re.escape(stem)}_v(\d+)\.{re.escape(suffix)}", path.name)
        if match and int(match.group(1)) > best_version:
            best, best_version = path, int(match.group(1))
    return best


def final_keyframe(ep_dir: str | Path, shot_id: str) -> tuple[Path | None, str]:
    """这一镜最终交付的关键帧，返回 (路径, 来源)：整张放大过的（enhanced/）> 生图模型直接出的。

    放大结果在 <ep_dir>/enhanced/ 里，由 tools/seedvr2.py --keyframes 生成，文件名跟着关键帧的版本号走。
    关键帧重出过、放大结果还没跟上的镜头，就还是生图直接出的那张。
    """
    raw = latest_version(ep_dir, shot_id, "png")
    if raw:
        upscaled = Path(ep_dir) / "enhanced" / raw.name
        if upscaled.exists():
            return upscaled, "超分"
    return raw, "生图"


def image_size(path: str | Path) -> tuple[int, int]:
    Image, _ = _pillow()
    with Image.open(path) as img:
        return img.size
