# -*- coding: utf-8 -*-
"""
人脸检测 + 106 个关键点：直接跑 insightface 的两个 ONNX 模型（det_10g 负责检测，2d106det 负责关键点），
不装 insightface 这个包——它在 Windows 上要自己编译，Python 3.13 也没有现成的安装包。

为什么不用项目里已有的 YuNet：YuNet 只给 5 个点（眼、鼻、嘴角），量不了嘴型；这里的 106 个点
有完整的嘴唇轮廓（外唇、内唇、嘴角），对口型的评测用它在逐帧量「嘴张多大」。

两处预处理都照 insightface 原版抄的（python-package/insightface/model_zoo/{scrfd,landmark}.py），不能凭印象写：
第一版把关键点模型按「5 点对齐后裁 192×192、减 127.5 除以 128」喂，模型不报错，但点全偏——
LatentSync 拿其中三个点去对齐脸，结果固定遮罩盖在鼻子上，嘴不动。

模型共 22MB，在对口型实验环境里：
    D:\\ComfyUI_lab\\ComfyUI\\custom_nodes\\ComfyUI-LatentSyncWrapper\\checkpoints\\auxiliary\\models\\buffalo_l
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

DETECT_SIZE = 640          # det_10g.onnx 是按 640×640 导出的（12800 个锚点 = 80×80×2 + 40×40×2 + 20×20×2）
NMS_THRESHOLD = 0.4
STRIDES = (8, 16, 32)      # 三个步长，每个位置 2 个锚点
ANCHORS = 2
LANDMARK_SIZE = 192        # 2d106det.onnx 的输入尺寸；输入是 0–255 的浮点，减均值和除方差已经在模型图里

# 106 个点里和嘴有关的编号（把编号画在脸上核对过；LatentSync 用 43–51 / 101–105 两道眉毛和鼻子对齐）
OUTER_UPPER = (64, 63, 71, 67, 68)   # 上唇外缘，从左到右
OUTER_LOWER = (55, 56, 53, 59, 58)   # 下唇外缘，从左到右
INNER_UPPER = (66, 62, 70)           # 上唇内缘
INNER_LOWER = (54, 60, 57)           # 下唇内缘
CORNER_LEFT, CORNER_RIGHT = 52, 61   # 嘴角


def _dist_to_box(centers, dist):
    return np.stack([centers[:, 0] - dist[:, 0], centers[:, 1] - dist[:, 1],
                     centers[:, 0] + dist[:, 2], centers[:, 1] + dist[:, 3]], axis=-1)


def _dist_to_kps(centers, dist):
    points = np.stack([centers[:, 0:1] + dist[:, 0::2], centers[:, 1:2] + dist[:, 1::2]], axis=-1)
    return points.reshape(-1, 5, 2)


def onnx_session(path):
    import onnxruntime as ort  # 延迟导入：不用这个功能时不要求装它
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


class Scrfd:
    """det_10g.onnx：三个步长的锚点，每个输出 1 个分数、4 个框偏移、5 个关键点偏移。"""

    def __init__(self, path):
        self.session = onnx_session(path)

    def __call__(self, image, threshold):
        height, width = image.shape[:2]
        scale = min(DETECT_SIZE / height, DETECT_SIZE / width)
        new_h, new_w = int(round(height * scale)), int(round(width * scale))
        canvas = np.zeros((DETECT_SIZE, DETECT_SIZE, 3), np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(image, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (DETECT_SIZE, DETECT_SIZE),
                                     (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: blob})
        # 这个文件的输出没有 batch 维：(12800, 1) (12800, 4) (12800, 10)，按三个步长各切一段
        outputs = [np.asarray(item).reshape(-1, item.shape[-1]) for item in outputs]
        scores, boxes, keypoints = [], [], []
        for index, stride in enumerate(STRIDES):
            score, box, kps = outputs[index], outputs[index + len(STRIDES)], outputs[index + 2 * len(STRIDES)]
            cells = DETECT_SIZE // stride
            centers = np.stack(np.mgrid[:cells, :cells][::-1], -1).astype(np.float32).reshape(-1, 2) * stride
            centers = np.repeat(centers, ANCHORS, axis=0)
            keep = np.where(score[:, 0] >= threshold)[0]
            if not len(keep):
                continue
            scores.append(score[keep, 0])
            boxes.append(_dist_to_box(centers[keep], box[keep] * stride))
            keypoints.append(_dist_to_kps(centers[keep], kps[keep] * stride))
        if not scores:
            return np.zeros((0, 5), np.float32), np.zeros((0, 5, 2), np.float32)
        boxes, scores, keypoints = np.concatenate(boxes), np.concatenate(scores), np.concatenate(keypoints)
        picked = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), threshold, NMS_THRESHOLD)).reshape(-1)
        detections = np.hstack([boxes[picked] / scale, scores[picked, None]]).astype(np.float32)
        return detections, (keypoints[picked] / scale).astype(np.float32)


class Landmark106:
    """2d106det.onnx：按检测框放大 1.5 倍居中裁成正方形，缩到 192×192；输入是 0–255 的 RGB 浮点
    （减均值和除方差已经在模型图的前两个节点里，insightface 就是按「开头有没有 Sub / Mul」来判断的）；
    输出 106 个点，范围 -1 到 1，加 1 再乘 96 还原到裁切坐标，最后用逆矩阵映射回原图。"""

    def __init__(self, path):
        self.session = onnx_session(path)
        self.size = self.session.get_inputs()[0].shape[2]

    def __call__(self, image, bbox):
        width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        center = ((bbox[2] + bbox[0]) / 2, (bbox[3] + bbox[1]) / 2)
        scale = self.size / (max(width, height) * 1.5)
        matrix = np.array([[scale, 0.0, self.size / 2 - center[0] * scale],
                           [0.0, scale, self.size / 2 - center[1] * scale]], np.float32)
        crop = cv2.warpAffine(image, matrix, (self.size, self.size), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0, (self.size, self.size), (0.0, 0.0, 0.0), swapRB=True)  # BGR → RGB
        points = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0][0].reshape(-1, 2)
        points = (points + 1.0) * (self.size // 2)
        inverse = cv2.invertAffineTransform(matrix)
        return points @ inverse[:, :2].T + inverse[:, 2]


def default_model_dir() -> Path:
    config = Path(__file__).resolve().parents[1] / "bridge" / "config.json"
    if config.exists():
        custom = (json.loads(config.read_text(encoding="utf-8")).get("lipsync") or {}).get("landmark_dir")
        if custom:
            return Path(custom)
    return Path("D:/ComfyUI_lab/ComfyUI/custom_nodes/ComfyUI-LatentSyncWrapper/checkpoints/auxiliary/models/buffalo_l")


class FaceLandmarks:
    def __init__(self, model_dir=None):
        folder = Path(model_dir or default_model_dir())
        self.detector = Scrfd(folder / "det_10g.onnx")
        self.landmark = Landmark106(folder / "2d106det.onnx")

    def all(self, image, threshold=0.5) -> list[np.ndarray]:
        """BGR 图里每张脸的 106×2 关键点坐标（原图坐标），按面积从大到小。"""
        detections, _ = self.detector(image, threshold)
        faces = []
        for det in detections:
            x1, y1, x2, y2 = det[:4]
            faces.append((float(x2 - x1) * float(y2 - y1), self.landmark(image, det[:4])))
        return [points for _, points in sorted(faces, key=lambda item: -item[0])]

    def __call__(self, image, threshold=0.5) -> np.ndarray | None:
        """最大的一张脸的 106×2 关键点；没有脸返回 None。"""
        faces = self.all(image, threshold)
        return faces[0] if faces else None


def mouth_ratio(points: np.ndarray) -> float:
    """内唇之间的缝隙（上唇内缘到下唇内缘的垂直距离）÷ 嘴宽。闭着嘴接近 0，嘴越张越大。
    按嘴宽归一化，远近不同的镜头之间也能比。"""
    width = abs(points[CORNER_RIGHT, 0] - points[CORNER_LEFT, 0])
    gap = points[list(INNER_LOWER), 1].mean() - points[list(INNER_UPPER), 1].mean()
    return float(gap) / max(1.0, width)


def mouth_box(points: np.ndarray, margin: float = 0.35) -> tuple[int, int, int, int]:
    """嘴的方框 (x1, y1, x2, y2)，四周留 margin 倍嘴宽。"""
    xs, ys = points[list(OUTER_UPPER) + list(OUTER_LOWER) + [CORNER_LEFT, CORNER_RIGHT]].T
    side = max(float(xs.max() - xs.min()), 1.0) * margin
    return int(xs.min() - side), int(ys.min() - side), int(xs.max() + side), int(ys.max() + side)
