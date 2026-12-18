# -*- coding: utf-8 -*-
"""
人脸质检：用 OpenCV 的 YuNet（检测）+ SFace（识别）算人脸嵌入，和角色的正脸锚点比余弦相似度。

为什么要有它：「只重做不合格的那一镜」需要一个不依赖人眼的客观判据。
这是在本机 CPU 上跑的，不消耗大模型额度；缺依赖或模型时会自动跳过，不影响出图。

依赖: pip install opencv-python-headless onnxruntime numpy
模型: models/qa/face_detection_yunet_2023mar.onnx, face_recognition_sface_2021dec.onnx
"""
from __future__ import annotations

import os
from pathlib import Path

# 「同一人」判定阈值（余弦相似度）。OpenCV 文档给的是 0.363，那是按真实照片标定的；
# AI 生成的脸普遍端正对称、棚拍光，嵌入空间更挤，不同角色之间也能到 0.4。
# 本项目实测（docs/05）：同一角色不同资产 0.51–0.94，不同角色 0.18–0.41，所以取中间的 0.45。
THRESHOLD = 0.45
YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"


class FaceQA:
    def __init__(self, model_dir, threshold: float | None = None):
        self.model_dir = Path(model_dir)
        self.threshold = float(threshold or THRESHOLD)
        self.ready = False
        self.reason = ""
        self._cache: dict[str, tuple[float, list]] = {}
        try:
            import cv2  # noqa: WPS433
            import numpy as np  # noqa: WPS433
        except ImportError as exc:
            self.reason = f"未安装依赖（{exc.name}），跳过人脸质检"
            return
        yunet, sface = self.model_dir / YUNET, self.model_dir / SFACE
        if not (yunet.exists() and sface.exists()):
            self.reason = f"缺少人脸模型（{self.model_dir}），跳过人脸质检"
            return
        self.cv2, self.np = cv2, np
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)  # 关掉 ONNX 后端的无害警告
        self.detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.6, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface), "")
        self.ready = True

    # ---------------------------------------------------------------- 检测
    def read(self, path) -> tuple[object, list]:
        """读图并检测人脸，按面积从大到小返回。"""
        img = self.cv2.imdecode(self.np.fromfile(str(path), dtype=self.np.uint8), self.cv2.IMREAD_COLOR)
        if img is None:
            return None, []
        height, width = img.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(img)
        if faces is None:
            return img, []
        return img, sorted(faces, key=lambda f: -(float(f[2]) * float(f[3])))

    def analyze(self, path) -> list:
        """返回 [(人脸框, 嵌入向量, 能否比对, 不能比对的原因), ...]，按人脸从大到小。带缓存。"""
        key = f"{path}:{os.path.getmtime(path):.0f}"
        hit = self._cache.get(key)
        if hit is not None:
            return hit[1]
        img, faces = self.read(path)
        result = []
        for face in faces[:6]:  # 最多看 6 张脸，够用
            aligned = self.recognizer.alignCrop(img, face)
            result.append((face, self.recognizer.feature(aligned).ravel(), *self.comparable(face, img.shape[1])))
        self._cache[key] = (os.path.getmtime(path), result)
        return result

    def embeddings(self, path) -> list:
        return [item[1] for item in self.analyze(path)]

    @staticmethod
    def comparable(face, image_width: int, min_width: int = 64) -> tuple[bool, str]:
        """这张脸能不能用来比对。识别网络是把脸裁出来放大到固定尺寸再算嵌入的，
        太小的脸放大后失真；太偏的侧脸、低仰头，嵌入也会跑偏。这些情况比了就是误判，不如不比。

        YuNet 每张脸给 15 个数：框 (x, y, w, h)、右眼 / 左眼 / 鼻尖 / 右嘴角 / 左嘴角五个关键点、置信度。"""
        scale = 1080 / max(1, image_width)  # 统一按 1080 宽的画面算
        width = float(face[2]) * scale
        if width < min_width:
            return False, f"人脸太窄（{width:.0f}px）"
        right_x, left_x, nose_x = float(face[4]), float(face[6]), float(face[8])
        eye_dist = abs(left_x - right_x)
        if eye_dist < 1e-3:
            return False, "只看到一只眼睛，是侧脸"
        if abs(nose_x - (right_x + left_x) / 2) / eye_dist > 0.45:
            return False, "侧脸角度太大"
        eye_y, nose_y = (float(face[5]) + float(face[7])) / 2, float(face[9])
        mouth_y = (float(face[11]) + float(face[13])) / 2
        pitch = (nose_y - eye_y) / max(1e-3, mouth_y - eye_y)  # 正脸约 0.5；低头变小，仰头变大
        if not 0.2 <= pitch <= 0.9:
            return False, "低头或仰头的角度太大"
        return True, ""

    def largest_box(self, path) -> tuple[int, int, int, int] | None:
        """最大那张脸的框 (x, y, w, h)，裁正脸锚点用。"""
        if not self.ready:
            return None
        _, faces = self.read(path)
        if not faces:
            return None
        return tuple(int(round(float(v))) for v in faces[0][:4])

    @staticmethod
    def cosine(a, b) -> float:
        import numpy as np
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    # ---------------------------------------------------------------- 比对
    def check(self, image_path, anchors: dict) -> dict:
        """把出图里的脸和各角色的正脸锚点比对。anchors: {角色ID: 锚点图路径}。

        脸和角色一对一分配（相似度最高的一对先配），一个角色不会和另一个角色抢同一张脸。

        返回 qa_status 的三种取值:
          pass  每个出镜角色都分到了一张脸，并且足够像
          fail  有角色分到的脸不够像
          skip  没法下结论（画面里没有可比对的脸：远景、侧脸、背影、局部特写，或依赖缺失）
        """
        if not self.ready:
            return {"qa_status": "skip", "qa_score": -1, "note": self.reason}
        found = self.analyze(image_path)
        usable = [item for item in found if item[2]]
        dropped = sorted({item[3] for item in found if not item[2]})
        common = {"faces": len(found), "per_character": {}, "threshold": self.threshold}
        if len(found) > len(anchors):
            # 流程里没有群演的概念：多出来的脸几乎都是「把同一个人画了两遍」或凭空多画的路人
            return {"qa_status": "fail", "qa_score": -1, **common,
                    "note": f"画面里检出 {len(found)} 张脸，出镜角色只有 {len(anchors)} 个，可能多画了人"}

        refs = {}
        for char_id, anchor in anchors.items():
            emb = self.embeddings(anchor) if anchor else []
            if emb:
                refs[char_id] = emb[0]
        pairs = sorted(((self.cosine(ref, item[1]), char_id, index)
                        for char_id, ref in refs.items() for index, item in enumerate(usable)), reverse=True)
        per, taken = {}, set()
        for score, char_id, index in pairs:
            if char_id in per or index in taken:
                continue
            per[char_id] = round(score, 3)
            taken.add(index)
        for char_id in refs:
            per.setdefault(char_id, None)

        common["per_character"] = per
        scores = [v for v in per.values() if v is not None]
        if not scores:
            note = "画面里没有可比对的人脸" + (f"（{'；'.join(dropped)}）" if dropped else "（远景 / 背影 / 局部特写）")
            return {"qa_status": "skip", "qa_score": -1, "note": note, **common}
        if len(scores) < len(refs):
            missing = [c for c, v in per.items() if v is None]
            note = (f"{'、'.join(missing)} 没有可比对的脸（画面里可比对的脸 {len(usable)} 张）"
                    + (f"：{'；'.join(dropped)}" if dropped else ""))
            return {"qa_status": "skip", "qa_score": -1, "best": max(scores), "note": note, **common}
        worst = min(scores)  # 每个出镜角色都得像，取最差的那个
        return {"qa_status": "pass" if worst >= self.threshold else "fail",
                "qa_score": worst, "best": max(scores), **common}

    def check_no_face(self, image_path) -> dict:
        """无人脸镜头（手部 / 道具 / 背影特写）：画面里本不该有脸，检出人脸即判不合格。"""
        if not self.ready:
            return {"qa_status": "skip", "qa_score": -1, "note": self.reason}
        faces = self.embeddings(image_path)
        if faces:
            return {"qa_status": "fail", "qa_score": -1, "faces": len(faces),
                    "note": f"本镜设定不出现人脸，却检出 {len(faces)} 张脸"}
        return {"qa_status": "pass", "qa_score": -1, "faces": 0, "note": "无人脸镜头，画面里没有出现人脸"}
