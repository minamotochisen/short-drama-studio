"""
人脸检测和 106 点关键点：直接跑 insightface 的两个 ONNX 模型（det_10g、2d106det），
不依赖 insightface 这个包——它在 Windows 上要自己编译，Python 3.13 没有现成的安装包。
模型放在 checkpoints/auxiliary/models/buffalo_l/。预处理照 insightface 原版的 model_zoo/landmark.py 抄。对外的接口和原版一致：
FaceDetector()(frame) 返回 (bbox, lmk)，lmk 是 106×2 的整数坐标；检测不到返回 (None, None)。
"""
import os

import cv2
import numpy as np
import onnxruntime as ort

DETECT_SIZE = 640  # det_10g.onnx 是按 640×640 导出的（12800 个锚点 = 80×80×2 + 40×40×2 + 20×20×2）
NMS_THRESHOLD = 0.4
# ArcFace 的 5 点模板（112×112），2d106det 用的是放大到 192 的同一套
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
STRIDES = (8, 16, 32)
ANCHORS = 2


def _dist_to_box(centers, dist):
    return np.stack([centers[:, 0] - dist[:, 0], centers[:, 1] - dist[:, 1],
                     centers[:, 0] + dist[:, 2], centers[:, 1] + dist[:, 3]], axis=-1)


def _dist_to_kps(centers, dist):
    points = np.stack([centers[:, 0:1] + dist[:, 0::2], centers[:, 1:2] + dist[:, 1::2]], axis=-1)
    return points.reshape(-1, 5, 2)


class Scrfd:
    """det_10g.onnx：三个步长的锚点，每个输出 1 个分数、4 个框偏移、5 个关键点偏移。"""

    def __init__(self, path):
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def __call__(self, image, threshold):
        height, width = image.shape[:2]
        scale = min(DETECT_SIZE / height, DETECT_SIZE / width)
        new_h, new_w = int(round(height * scale)), int(round(width * scale))
        canvas = np.zeros((DETECT_SIZE, DETECT_SIZE, 3), np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(image, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128, (DETECT_SIZE, DETECT_SIZE),
                                     (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.session.run(None, {self.session.get_inputs()[0].name: blob})
        # det_10g.onnx 的输出没有 batch 维：(12800, 1) (12800, 4) (12800, 10)，按三个步长各切一段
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
    """2d106det.onnx。预处理和 insightface 原版一致（model_zoo/landmark.py）：
    按检测框放大 1.5 倍居中裁成正方形，缩到 192×192；输入只转成 0–255 的浮点、通道转成 RGB——
    减均值和除方差已经在模型图的前两个节点里（insightface 就是按「开头有没有 Sub / Mul」来判断的）；
    输出 106 个点，范围 -1 到 1，加 1 再乘 96 还原到裁切坐标，最后用逆矩阵映射回原图。"""

    def __init__(self, path):
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.size = self.session.get_inputs()[0].shape[2]

    def __call__(self, image, bbox):
        width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        center = ((bbox[2] + bbox[0]) / 2, (bbox[3] + bbox[1]) / 2)
        scale = self.size / (max(width, height) * 1.5)
        matrix = np.array([[scale, 0.0, self.size / 2 - center[0] * scale],
                           [0.0, scale, self.size / 2 - center[1] * scale]], np.float32)
        crop = cv2.warpAffine(image, matrix, (self.size, self.size), borderValue=0.0)
        # 模型要 RGB。这条管线里的帧已经是 RGB（read_video_cv2 转过），所以这里不换通道
        blob = cv2.dnn.blobFromImage(crop, 1.0, (self.size, self.size), (0.0, 0.0, 0.0), swapRB=False)
        points = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0][0].reshape(-1, 2)
        points = (points + 1.0) * (self.size // 2)
        inverse = cv2.invertAffineTransform(matrix)
        return points @ inverse[:, :2].T + inverse[:, 2]

class Face:
    def __init__(self, bbox, det_score, landmark_2d_106):
        self.bbox = bbox
        self.det_score = det_score
        self.landmark_2d_106 = landmark_2d_106


class FaceDetector:
    def __init__(self, device="cuda"):  # device 只为兼容原接口；检测在 CPU 上跑，一帧几十毫秒
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "checkpoints", "auxiliary", "models", "buffalo_l")
        self.detector = Scrfd(os.path.normpath(os.path.join(folder, "det_10g.onnx")))
        self.landmark = Landmark106(os.path.normpath(os.path.join(folder, "2d106det.onnx")))

    def detect(self, frame, threshold=0.5):
        detections, keypoints = self.detector(frame, threshold)
        return [Face(det[:4], float(det[4]), self.landmark(frame, det[:4])) for det, kps in zip(detections, keypoints)]

    def __call__(self, frame, threshold=0.5):
        f_h, f_w, _ = frame.shape

        faces = self.detect(frame, threshold)

        get_face_store = None
        max_size = 0

        if len(faces) == 0:
            return None, None
        else:
            for face in faces:
                bbox = face.bbox.astype(np.int_).tolist()
                w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                if w < 50 or h < 80:
                    continue
                if w / h > 1.5 or w / h < 0.2:
                    continue
                if face.det_score < threshold:
                    continue
                size_now = w * h

                if size_now > max_size:
                    max_size = size_now
                    get_face_store = face

        if get_face_store is None:
            return None, None
        else:
            face = get_face_store
            lmk = np.round(face.landmark_2d_106).astype(np.int_)

            halk_face_coord = np.mean([lmk[74], lmk[73]], axis=0)  # lmk[73]

            sub_lmk = lmk[LMK_ADAPT_ORIGIN_ORDER]
            halk_face_dist = np.max(sub_lmk[:, 1]) - halk_face_coord[1]
            upper_bond = halk_face_coord[1] - halk_face_dist  # *0.94

            x1, y1, x2, y2 = (np.min(sub_lmk[:, 0]), int(upper_bond), np.max(sub_lmk[:, 0]), np.max(sub_lmk[:, 1]))

            if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
                x1, y1, x2, y2 = face.bbox.astype(np.int_).tolist()

            y2 += int((x2 - x1) * 0.1)
            x1 -= int((x2 - x1) * 0.05)
            x2 += int((x2 - x1) * 0.05)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(f_w, x2)
            y2 = min(f_h, y2)

            return (x1, y1, x2, y2), lmk


def cuda_to_int(cuda_str: str) -> int:
    """
    Convert the string with format "cuda:X" to integer X.
    """
    if cuda_str == "cuda":
        return 0
    import torch
    device = torch.device(cuda_str)
    if device.type != "cuda":
        raise ValueError(f"Device type must be 'cuda', got: {device.type}")
    return device.index


LMK_ADAPT_ORIGIN_ORDER = [
    1,
    10,
    12,
    14,
    16,
    3,
    5,
    7,
    0,
    23,
    21,
    19,
    32,
    30,
    28,
    26,
    17,
    43,
    48,
    49,
    51,
    50,
    102,
    103,
    104,
    105,
    101,
    73,
    74,
    86,
]
