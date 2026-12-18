# -*- coding: utf-8 -*-
"""
管线编排：把「角色资产包」和「分镜关键帧」的完整流程串起来。

每个管线函数接收任务字典，返回结果字典；耗时步骤记到 job["timings"]，
这些数字最后会进入作品集的实测数据（docs/05）。
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from graphs import (QWEN_DEFAULTS, build_character_main, build_edit, build_expressions, build_portrait,
                    build_scene, build_shot, build_turnaround, build_wan_i2v)
from imaging import contact_sheet, crop_face, final_keyframe, image_size, latest_version, upper_body_crop
from jobs import JobStore
from project import CHAR_FILES, SCENE_FILES, safe_id
from prompt_compiler import (EXPRESSIONS, compile_expression_prompt, compile_keyframe_prompt,
                             compile_main_prompt, compile_portrait_prompt, compile_scene_prompt,
                             compile_view_prompt, plan_shot)

ASPECTS = {  # 画幅 -> (原生宽, 原生高, 成片宽, 成片高)
    "9:16": (720, 1280, 1080, 1920),
    "16:9": (1280, 720, 1920, 1080),
    "3:4": (960, 1280, 1440, 1920),
    "1:1": (1024, 1024, 1536, 1536),
}


def _seed(value=None) -> int:
    if value not in (None, "", 0):
        return int(value)
    return random.randint(100000, 999999)


class Pipelines:
    def __init__(self, client, project, config: dict, public_base: str):
        self.client = client
        self.project = project
        self.config = config
        self.public_base = public_base.rstrip("/")
        self.root = Path(config.get("project_root") or Path.cwd())
        self.output_dir = self.root / "output"
        self.qwen = {**QWEN_DEFAULTS, **(config.get("qwen") or {})}
        self.wan = config.get("wan") or {}

    # ------------------------------------------------------------ 基础工具
    def url(self, path: Path) -> str:
        path = Path(path).resolve()
        for kind in ("assets", "output"):
            base = (self.root / kind).resolve()
            if path.is_relative_to(base):
                rel = path.relative_to(base).as_posix()
                return f"{self.public_base}/files/{kind}/{rel}"
        return str(path)

    def _upload(self, local: Path) -> str:
        """上传到 ComfyUI 的 input/bridge/，返回 LoadImage 可用的名字。"""
        info = self.client.upload_image(str(local), subfolder="bridge")
        return f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else info["name"]

    def _resolve(self, ref: str) -> tuple[Path | None, str | None]:
        """图片引用可以是本地路径、http(s) URL，或 ComfyUI input 里已有的名字。"""
        if not ref:
            return None, None
        if str(ref).startswith(("http://", "https://")):
            dest = self.output_dir / "_downloads" / (str(abs(hash(ref)))[:16] + Path(str(ref)).suffix)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with urllib.request.urlopen(ref, timeout=60) as resp, open(dest, "wb") as fh:
                    shutil.copyfileobj(resp, fh)
            return dest, None
        path = Path(str(ref))
        if path.exists():
            return path, None
        return None, str(ref)  # 当作 ComfyUI input 目录下已有的文件名

    def _load_name(self, ref: str) -> str:
        path, name = self._resolve(ref)
        return self._upload(path) if path else name

    def _run(self, graph: dict, job: dict, label: str) -> list[Path]:
        """提交 → 等待 → 把所有输出下载到 output/_comfy/<task_id>/。"""
        started = time.time()
        JobStore.note(job, f"{label}：已提交 ComfyUI")
        prompt_id = self.client.queue(graph)
        entry = self.client.wait(prompt_id, timeout=3600, poll=1.0)
        status = (entry.get("status") or {})
        if status.get("status_str") == "error":
            messages = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
            detail = messages[0][1].get("exception_message") if messages else "未知错误"
            raise RuntimeError(f"ComfyUI 执行失败: {detail}")
        folder = self.output_dir / "_comfy" / job["task_id"] / label
        folder.mkdir(parents=True, exist_ok=True)
        saved = []
        for item, data in self.client.download_outputs(entry):
            target = folder / Path(item["filename"]).name
            target.write_bytes(data)
            saved.append(target)
        job.setdefault("timings", {})[label] = round(time.time() - started, 1)
        JobStore.note(job, f"{label}：完成，用时 {job['timings'][label]} 秒")
        return saved

    # ---------------------------------------------------------- 分镜（同步）
    def plan(self, params: dict) -> dict:
        """只编译不生成：返回参考图排位和提示词，用来检查和调试。"""
        plan = plan_shot(params.get("shot") or {}, self.project)
        return {"shot_id": plan.shot_id, "prompt": plan.prompt, "video_prompt": plan.video_prompt,
                "refs": [{"key": s.key, "path": s.path, "label": s.label} for s in plan.slots],
                "warnings": plan.warnings}

    # ---------------------------------------------------------- 分镜表（同步）
    def _shots(self, ep: str) -> list[dict]:
        path = self.project.assets / "shots" / f"{ep}.json"
        if not path.exists():
            raise LookupError(f"{ep} 还没有分镜表（assets/shots/{ep}.json）")
        return json.loads(path.read_text(encoding="utf-8"))

    def cards(self) -> dict:
        """角色卡、场景卡的简表：编号、名字、图片齐不齐（齐了才能当参考图用）。"""
        out = {}
        for kind, cover, files in (("characters", "main", CHAR_FILES), ("scenes", "plate", SCENE_FILES)):
            rows = []
            for card in self.project.all_cards(kind):
                folder = Path(card["_dir"])
                default, override = files[cover]
                image = folder / (card.get(override) or default)
                rows.append({"id": card.get("id") or folder.name.split("_")[0], "name": card.get("name", ""),
                             "ready": [key for key, (name, path_key) in files.items()
                                       if (folder / (card.get(path_key) or name)).exists()],
                             "image": self.url(image) if image.exists() else ""})
            out[kind] = rows
        return out

    def storyboard(self, ep: str) -> dict:
        """一集的分镜表和资产现状，只读不生成。出图、返工的工具都要完整的分镜对象，光有镜号不行，
        所以 Agent 要「照着 EP01 的分镜表重做某一镜」时，先用它把分镜对象拿到手。"""
        shots = self._shots(ep)
        out = self.root / "output" / ep
        state = []
        for shot in shots:
            shot_id = shot.get("shot_id") or "S00"
            keyframe = final_keyframe(out, shot_id)[0] if out.exists() else None
            clip = latest_version(out / "clips", shot_id, "mp4") if (out / "clips").exists() else None
            synced = out / "clips_lipsync" / clip.name if clip else None
            state.append({"shot_id": shot_id, "keyframe": self.url(keyframe) if keyframe else "",
                          "video": self.url(clip) if clip else "",
                          "lipsync_done": bool(synced and synced.exists())})
        return {"ep": ep, "shots": shots, "state": state, **self.cards()}

    def save_storyboard(self, params: dict) -> dict:
        """把 Agent 写好的分镜表存成 assets/shots/<ep>.json——出图、配音、出片都从这里读。
        存之前逐镜过一遍规则（景别、台词长度、对口型的条件、参考图找不找得到），提醒原样带回，不拦着存：
        分镜表是创作的东西，硬拦反而没法迭代。旧的一份挪到 assets/shots/_history/ 留底。"""
        ep = safe_id(params.get("ep"), "EP01")
        shots = params.get("shots")
        if not isinstance(shots, list) or not shots:
            raise ValueError("shots 要是一个非空的数组（分镜表，每一项是一镜）")
        seen, report = set(), []
        for shot in shots:
            if not isinstance(shot, dict):
                raise ValueError("shots 里的每一项都要是分镜对象")
            if not str(shot.get("shot_id") or "").strip():
                raise ValueError("每一镜都要有 shot_id（镜号，形如 S01）")
            shot_id = safe_id(shot.get("shot_id"), "")
            if shot_id in seen:
                raise ValueError(f"镜号重复：{shot_id}")
            seen.add(shot_id)
            shot["ep"] = ep
            plan = plan_shot(shot, self.project)
            keys = [slot.key for slot in plan.slots]
            report.append({"shot_id": shot_id, "refs": keys, "warnings": plan.warnings + self._missing_refs(shot, keys)})
        folder = self.project.assets / "shots"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{ep}.json"
        if target.exists():
            history = folder / "_history"
            history.mkdir(exist_ok=True)
            shutil.copyfile(target, history / f"{ep}.{time.strftime('%Y%m%d-%H%M%S')}.json")
        target.write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ep": ep, "count": len(shots), "path": str(target), "shots": report}

    def _missing_refs(self, shot: dict, keys: list[str]) -> list[str]:
        """排参考图时，找不到的资产是静默跳过的——要到出图才发现没挂上。这里把它们点名。"""
        notes = []
        if shot.get("refs"):
            return notes  # 手动指定了参考图，尊重它
        scene_id = shot.get("scene_id")
        if scene_id and f"scene:{scene_id}" not in keys and not self.project.asset_path(f"scene:{scene_id}", "plate_path"):
            notes.append(f"场景 {scene_id} 还没有空镜图，这一镜挂不上场景参考：先用 create_scene 生成")
        if not shot.get("no_face"):
            for char in shot.get("characters") or []:
                char_id = char.get("id")
                if char_id and not any(key.startswith(f"char:{char_id}:") for key in keys):
                    state = "还没有生成定妆图" if self.project.character(char_id) is None else "的定妆图不完整（缺正脸锚点或三视图）"
                    notes.append(f"角色 {char_id} {state}，这一镜挂不上人物参考，脸会不受控：先用 create_character 生成")
        return notes

    # -------------------------------------------------------------- 场景
    def scene(self, job: dict, params: dict) -> dict:
        """场景空镜：纯文字生成一张没有人物的背景图，给分镜当第三张参考图。"""
        incoming = params.get("scene") or {}
        scene_id = incoming.get("id") or params.get("id")
        if not scene_id:
            raise ValueError("场景卡缺少 id（形如 SCN_001）")
        folder = self.project.scene_dir(scene_id)
        existing = self.project.scene(scene_id) or {}
        self.project.save_card(folder, {**existing, **incoming})
        card = self.project.scene(scene_id)
        seed = _seed(params.get("seed") or card.get("seed"))
        aspect = params.get("aspect", self.project.opt("aspect", "9:16"))
        width, height = ASPECTS[aspect][:2]
        prompt = params.get("prompt") or compile_scene_prompt(card, self.project)
        JobStore.note(job, f"生成场景空镜 {scene_id}（seed={seed}）")
        outputs = self._run(build_scene(
            self.qwen, prompt=prompt, seed=seed, width=width, height=height,
            prefix=f"drama/{job['task_id']}/scene"), job, "scene")
        plate = folder / "empty_plate.png"
        shutil.copyfile(outputs[0], plate)
        fix = card.get("edit") or {}
        if fix.get("prompt"):  # 底图带着系统性问题（比如灯下画了雨丝）：卡里记一条修正指令，每次重出都自动套用
            JobStore.note(job, "按场景卡的 edit 修正底图")
            outputs = self._run(build_edit(
                self.qwen, image=self._upload(plate), prompt=fix["prompt"], seed=_seed(fix.get("seed")),
                width=width, height=height, out_width=0, out_height=0,
                prefix=f"drama/{job['task_id']}/scene_edit"), job, "scene_edit")
            shutil.copyfile(outputs[0], plate)
        card["seed"] = seed
        self.project.save_card(folder, card)
        return {"scene": {"id": scene_id, "name": card.get("name", ""),
                          "plate": self.url(plate), "local_path": str(plate), "seed": seed}}

    # -------------------------------------------------------------- 角色
    def main_candidates(self, job: dict, params: dict) -> dict:
        """选角：一次出几张全身母版候选，拼成一张对比图。

        母版这一步本质上是选演员，随机性大（会出重影、会截成半身、会冒出角标），
        靠一次出图不现实。人挑中一张后，用它的种子跑 character，母版会原样复现。"""
        incoming = params.get("character") or {}
        char_id = incoming.get("id") or params.get("id")
        if not char_id:
            raise ValueError("角色卡缺少 id（形如 CHAR_001）")
        card = self.project.character(char_id) or {}
        prompt = params.get("prompt") or compile_main_prompt(card, self.project)
        count = max(1, min(8, int(params.get("count", 4))))
        base = _seed(params.get("seed") or card.get("seed"))
        width, height = ASPECTS[params.get("aspect", self.project.opt("aspect", "9:16"))][:2]
        folder = self.output_dir / "_candidates" / char_id
        folder.mkdir(parents=True, exist_ok=True)
        seeds = []
        for index in range(count):
            seed = base + index
            JobStore.note(job, f"候选 {index + 1}/{count}（seed={seed}）")
            outputs = self._run(build_character_main(
                self.qwen, prompt=prompt, seed=seed, width=width, height=height,
                prefix=f"drama/{job['task_id']}/cand{index}"), job, "candidates")
            shutil.copyfile(outputs[0], folder / f"main_{seed}.png")
            seeds.append(seed)
        sheet = folder / "contact_sheet.png"
        contact_sheet([folder / f"main_{s}.png" for s in seeds], sheet, labels=[f"seed {s}" for s in seeds])
        return {"character_id": char_id, "seeds": seeds, "prompt": prompt,
                "images": [self.url(folder / f"main_{s}.png") for s in seeds],
                "contact_sheet": self.url(sheet),
                "next": f"python bridge/batch_runner.py character --id {char_id} --seed <选中的种子>"}

    def character(self, job: dict, params: dict) -> dict:
        """角色资产包：全身主图 → 正脸特写 → 正脸锚点 → 全身侧面 + 定妆卡 → 表情库。

        分两步走的原因：模型出的主图是全身照，脸只有一百多像素，直接裁出来的锚点是糊的；
        先推出一张正脸特写，锚点和表情库都从特写派生，脸的分辨率和构图才够用。"""
        incoming = params.get("character") or {}
        char_id = incoming.get("id") or params.get("id")
        if not char_id:
            raise ValueError("角色卡缺少 id（形如 CHAR_001）")
        folder = self.project.char_dir(char_id)
        existing = self.project.character(char_id) or {}
        merged = {**existing, **{k: v for k, v in incoming.items() if not k.startswith("_")}}
        self.project.save_card(folder, merged)
        card = self.project.character(char_id)
        seed = _seed(params.get("seed") or card.get("seed"))
        main = folder / "main.png"
        portrait = folder / "portrait.png"

        supplied = params.get("main_image")  # 直接拿现成的图当母版：选角选中的候选，或自己准备的参考照
        if supplied:
            shutil.copyfile(supplied, main)
            portrait.unlink(missing_ok=True)
        elif params.get("regenerate_main", True) or not main.exists():
            prompt = params.get("prompt") or compile_main_prompt(card, self.project)
            JobStore.note(job, f"生成全身母版（seed={seed}）")
            outputs = self._run(build_character_main(
                self.qwen, prompt=prompt, seed=seed, prefix=f"drama/{job['task_id']}/main"), job, "main")
            shutil.copyfile(outputs[0], main)
            portrait.unlink(missing_ok=True)  # 母版换了，特写必须重做

        portrait_score = None
        if params.get("regenerate_portrait", True) or not portrait.exists():
            portrait_score = self._portrait(job, card, main, portrait, seed)

        JobStore.note(job, "裁切正脸锚点")
        _, _, how = crop_face(portrait, folder / "face_anchor.png")
        JobStore.note(job, f"正脸锚点：{'人脸检测定位' if how == 'face-detect' else '未检出人脸，按构图经验裁切'}")

        if params.get("with_turnaround", True):
            JobStore.note(job, "生成全身侧面并拼成定妆卡")
            outputs = self._run(build_turnaround(
                self.qwen, main_image=self._upload(main),
                prompt_side=compile_view_prompt(card, "side"),
                seed=seed + 7, prefix=f"drama/{job['task_id']}/turn"), job, "turnaround")
            by_name = {p.name: p for p in outputs}
            for key, marker in (("turnaround", "_sheet"), ("full_side", "_side")):
                hit = next((p for name, p in by_name.items() if marker in name), None)
                if hit:
                    shutil.copyfile(hit, folder / f"{key}.png")
            shutil.copyfile(main, folder / "full_front.png")

        expressions = {}
        if params.get("with_expressions", True):
            JobStore.note(job, "生成表情库")
            wanted = params.get("expressions") or EXPRESSIONS
            outputs = self._run(build_expressions(
                self.qwen, source_image=self._upload(portrait),
                prompts=[(e, compile_expression_prompt(card, e)) for e in wanted],
                seed=seed + 20, prefix=f"drama/{job['task_id']}/expr"), job, "expressions")
            for path in outputs:
                for emotion in wanted:
                    if f"_{emotion}" in path.name:
                        target = folder / f"expr_{emotion}.png"
                        shutil.copyfile(path, target)
                        expressions[emotion] = self.url(target)

        card["seed"] = seed
        self.project.save_card(folder, card)
        (folder / "params.json").write_text(json.dumps({
            "model": self.qwen, "seed": seed, "portrait_score": portrait_score,
            "timings": job.get("timings", {}),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"character": {
            "id": char_id, "name": card.get("name", ""),
            "main": self.url(main), "portrait": self.url(portrait),
            "portrait_score": portrait_score,
            "face_anchor": self.url(folder / "face_anchor.png"),
            "turnaround": self.url(folder / "turnaround.png"),
            "full_front": self.url(folder / "full_front.png"),
            "full_side": self.url(folder / "full_side.png"),
            "expressions": expressions, "seed": seed,
        }}

    def _portrait(self, job: dict, card: dict, main: Path, portrait: Path, seed: int) -> float | None:
        """正脸特写。参考图是主图的头肩裁切，构图被锁死；每出一张就和主图比一次人脸相似度，
        低于阈值就换种子重试，最后留最像的一张。返回相似度（没有人脸模型时返回 None）。"""
        head = self.output_dir / "_comfy" / job["task_id"] / "head_ref.png"
        _, _, how = upper_body_crop(main, head)
        JobStore.note(job, f"裁出头肩参考图（{'人脸检测定位' if how == 'face-detect' else '按构图经验裁切'}）")
        ref = self._upload(head)
        prompt = compile_portrait_prompt(card)
        attempts = max(1, int(self.config.get("portrait_attempts", 3)))
        threshold = self.face_qa().threshold
        best: tuple[float | None, Path] = (None, None)
        for attempt in range(attempts):
            JobStore.note(job, f"生成正脸特写（第 {attempt + 1}/{attempts} 次）")
            outputs = self._run(build_portrait(
                self.qwen, ref_image=ref, prompt=prompt, seed=seed + 100 + attempt,
                prefix=f"drama/{job['task_id']}/portrait"), job, "portrait")
            score = self._identity(main, outputs[0])
            if score is None:  # 没法打分：只能信第一张
                shutil.copyfile(outputs[0], portrait)
                return None
            JobStore.note(job, f"特写与主图的人脸相似度 {score:.3f}（阈值 {threshold:.3f}）")
            if best[0] is None or score > best[0]:
                best = (score, outputs[0])
            if score >= threshold:
                break
        shutil.copyfile(best[1], portrait)
        return best[0]

    def _identity(self, path_a: Path, path_b: Path) -> float | None:
        """两张图里最像的那一对脸的余弦相似度。没有人脸模型、或任一张图没检出脸时返回 None。"""
        qa = self.face_qa()
        if not qa.ready:
            return None
        faces_a, faces_b = qa.embeddings(path_a), qa.embeddings(path_b)
        if not faces_a or not faces_b:
            return None
        return round(max(qa.cosine(a, b) for a in faces_a for b in faces_b), 3)

    # ------------------------------------------------------------ 分镜关键帧
    def shot(self, job: dict, params: dict) -> dict:
        shot = params.get("shot") or {}
        ep = params.get("ep") or shot.get("ep") or "EP01"
        plan = plan_shot(shot, self.project)
        no_refs = bool(params.get("no_refs"))  # 对照实验用：不给参考图，纯文生图
        if no_refs:
            ep = f"{ep}_norefs"
            plan.slots = []
            plan.prompt = compile_keyframe_prompt(shot, self.project, [])
        for warning in plan.warnings:
            JobStore.note(job, f"提示：{warning}")
        w, h, ow, oh = ASPECTS[params.get("aspect", "9:16")]
        seed = _seed(params.get("seed") or shot.get("seed"))
        refs = [self._load_name(slot.path) for slot in plan.slots]
        manual = (shot.get("keyframe_prompt") or "").strip()  # 自动编译反复出错的镜头：分镜表里直接写整段提示词
        prompt = params.get("prompt") or manual or plan.prompt
        if manual and not params.get("prompt"):
            JobStore.note(job, "使用分镜表里的 keyframe_prompt（手动提示词）")
        JobStore.note(job, f"生成关键帧 {plan.shot_id}（参考图 {len(refs)} 张，seed={seed}）")
        outputs = self._run(build_shot(
            self.qwen, refs=refs, prompt=prompt, seed=seed, width=w, height=h,
            out_width=ow, out_height=oh, prefix=f"drama/{job['task_id']}/shot"), job, "shot")

        folder = self.output_dir / ep
        folder.mkdir(parents=True, exist_ok=True)
        version = 1
        while (folder / f"{plan.shot_id}_v{version}.png").exists():
            version += 1
        final = folder / f"{plan.shot_id}_v{version}.png"
        shutil.copyfile(outputs[0], final)

        qa = self._face_check(shot, final)
        detail = qa.get("note") or (f"相似度 {qa.get('qa_score')}，阈值 {qa.get('threshold')}，"
                                    f"检出人脸 {qa.get('faces')} 张")
        JobStore.note(job, f"人脸质检：{qa.get('qa_status')}（{detail}）")

        meta = {"ep": ep, "shot_id": plan.shot_id, "version": version, "seed": seed,
                "prompt": prompt, "video_prompt": plan.video_prompt,
                "refs": [slot.label for slot in plan.slots], "warnings": plan.warnings,
                "size": image_size(final), "timings": job.get("timings", {}), "qa": qa}
        (folder / f"{plan.shot_id}_v{version}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        result = {"shot_id": plan.shot_id, "ep": ep, "version": version,
                  "image": self.url(final), "local_path": str(final),
                  "prompt": prompt, "video_prompt": plan.video_prompt,
                  "refs": meta["refs"], "warnings": plan.warnings, "seed": seed, "qa": qa}
        if self._wants_enhance(params):
            result.update(self._enhance_keyframe(shot, final, ep, job))
        return result

    def _wants_enhance(self, params: dict) -> bool:
        """出完关键帧要不要接着做超分：请求里的 enhance 说了算，没说就看配置里的 enhance_keyframes。"""
        return bool(params["enhance"]) if "enhance" in params else bool(self.config.get("enhance_keyframes"))

    def _enhance_keyframe(self, shot: dict, raw: Path, ep: str, job: dict) -> dict:
        """关键帧交付前的画质链路：缩回原生分辨率，用 SeedVR2 整张放大 2 倍，另存成片尺寸的那一张。

        结果放 output/<ep>/enhanced/，返回的 image 指向它。生图模型直接出的原图不动：视频的首帧、局部返工都还用它。
        这里和 tools/seedvr2.py --keyframes 是同一份实现，那个命令行入口用来给已经出过的关键帧批量补做。
        不再单独裁出脸来修：试过，单独修反而更糊（tools/face_restore_bench.py，结论见 docs/05）。
        """
        sys.path.insert(0, str(self.root / "tools"))
        width, height = image_size(raw)
        if (width, height) != ASPECTS["9:16"][2:]:  # 这条链路写死了 9:16：1080×1920 缩回 720×1280 再放大 2 倍
            JobStore.note(job, f"跳过超分：这条链路是按 9:16 竖屏调的，这一张是 {width}×{height}")
            return {}
        import seedvr2  # noqa: PLC0415  懒加载：会拖进 cv2
        from graphs import SEEDVR2_DEFAULTS
        settings = {**SEEDVR2_DEFAULTS, **(self.config.get("seedvr2") or {})}
        started = time.time()
        info = seedvr2.enhance_keyframe(self, raw, shot, self.output_dir / ep / "enhanced", settings, "lab")
        JobStore.note(job, f"SeedVR2 超分：{width}×{height} 缩回原生分辨率再放大 2 倍，与锚点相似度 "
                           f"{info['qa_before']} → {info['qa_after']}"
                          + ("   ⚠ 和锚点的相似度掉了 0.05 以上，要人工看一眼" if info["identity_dropped"] else ""))
        return {"image": self.url(self.output_dir / ep / "enhanced" / info["file"]),
                "local_path": str(self.output_dir / ep / "enhanced" / info["file"]), "raw_image": self.url(raw),
                "enhance": {"upscale": info, "seconds": round(time.time() - started, 1)}}

    def _face_check(self, shot: dict, final: Path) -> dict:
        """一致性质检：出图里的脸 vs 各出镜角色的正脸锚点（本机完成，不花大模型额度）"""
        if shot.get("no_face"):
            return self.face_qa().check_no_face(final)
        anchors = {}
        for char in shot.get("characters") or []:
            anchor = self.project.asset_path(f"char:{char.get('id')}:face", "face_path")
            if anchor:
                anchors[char.get("id")] = anchor
        if anchors:
            return self.face_qa().check(final, anchors)
        return {"qa_status": "skip", "qa_score": -1, "note": "本镜没有出镜角色"}

    def edit(self, job: dict, params: dict) -> dict:
        """局部返工：拿一张现成的图和一句修改指令，让编辑模型只改要改的地方。

        比如去掉画面里的雨丝、擦掉多出来的道具。整张重出（shot）从空白画布开始，构图会跟着变；
        这里原图既是参考图也是起点，构图、人物、光线都由原图兜底。

        给了 shot（分镜表里的这一镜）就另存为这一镜的新版本并重做人脸质检，旧版本保留；
        否则只返回改好的图片，由调用方决定放哪（比如拿去替换场景底图）。
        """
        shot = params.get("shot") or None
        prompt = (params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("edit 需要 prompt：一句修改指令，例如「去掉画面里室内的雨丝」")
        ep = params.get("ep") or (shot or {}).get("ep") or "EP01"
        image = params.get("image")
        if not image and shot:
            image = latest_version(self.output_dir / ep, shot["shot_id"], "png")
        if not image:
            raise ValueError("edit 需要 image：要改的图片路径（或用 --shot 取这一镜的最新关键帧）")
        w, h, ow, oh = ASPECTS[params.get("aspect", "9:16")]
        seed = _seed(params.get("seed"))
        JobStore.note(job, f"编辑 {Path(str(image)).name}：{prompt}")
        outputs = self._run(build_edit(
            self.qwen, image=self._load_name(image), prompt=prompt, seed=seed,
            width=w, height=h, out_width=ow, out_height=oh, prefix=f"drama/{job['task_id']}/edit"), job, "edit")

        if not shot:
            folder = self.output_dir / "_edits"
            folder.mkdir(parents=True, exist_ok=True)
            final = folder / f"{Path(str(image)).stem}_{seed}.png"
            shutil.copyfile(outputs[0], final)
            return {"image": self.url(final), "local_path": str(final), "prompt": prompt, "seed": seed}

        folder = self.output_dir / ep
        source = Path(str(image))  # 可能是这一镜的旧版本：比如想回到裁切之前的整幅构图
        sidecar = source.with_suffix(".json")
        old = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        version = 1
        while (folder / f"{shot['shot_id']}_v{version}.png").exists():
            version += 1
        final = folder / f"{shot['shot_id']}_v{version}.png"
        shutil.copyfile(outputs[0], final)
        qa = self._face_check(shot, final)
        detail = qa.get("note") or (f"相似度 {qa.get('qa_score')}，阈值 {qa.get('threshold')}，"
                                    f"检出人脸 {qa.get('faces')} 张")
        JobStore.note(job, f"人脸质检：{qa.get('qa_status')}（{detail}）")
        # 提示词和参考图沿用原图那一版：这一版是在那张图的基础上改的，不是从空白画布重出的
        meta = {**old, "ep": ep, "shot_id": shot["shot_id"], "version": version, "seed": seed,
                "edited_from": source.name, "edit_prompt": prompt,
                "size": image_size(final), "timings": job.get("timings", {}), "qa": qa}
        (folder / f"{shot['shot_id']}_v{version}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        result = {"shot_id": shot["shot_id"], "ep": ep, "version": version,
                  "image": self.url(final), "local_path": str(final),
                  "edited_from": source.name, "edit_prompt": prompt, "seed": seed, "qa": qa}
        if self._wants_enhance(params):
            result.update(self._enhance_keyframe(shot, final, ep, job))
        return result

    def face_qa(self):
        if getattr(self, "_qa", None) is None:
            from qa import FaceQA
            self._qa = FaceQA(self.root / "models" / "qa", self.config.get("qa_threshold"))
        return self._qa

    # ---------------------------------------------------------------- 视频
    def video(self, job: dict, params: dict) -> dict:
        shot = params.get("shot") or {}
        ep = params.get("ep") or shot.get("ep") or "EP01"
        image = self._load_name(params.get("image"))
        prompt = params.get("prompt") or shot.get("video_prompt") or plan_shot(shot, self.project).video_prompt
        seed = _seed(params.get("seed") or shot.get("seed"))
        length = int(params.get("length") or 81)
        fps = int(params.get("fps") or 16)
        JobStore.note(job, f"生成视频 {shot.get('shot_id', '')}（{length} 帧 @ {fps}fps，seed={seed}）")
        outputs = self._run(build_wan_i2v(
            self.wan, image=image, prompt=prompt, seed=seed, length=length, fps=fps,
            prefix=f"drama/{job['task_id']}/video"), job, "video")
        folder = self.output_dir / ep / "clips"
        folder.mkdir(parents=True, exist_ok=True)
        shot_id = shot.get("shot_id", "clip")
        version = 1  # 版本号递增，合成时按名字取最后一个就是最新的
        while (folder / f"{shot_id}_v{version}.mp4").exists():
            version += 1
        final = folder / f"{shot_id}_v{version}.mp4"
        shutil.copyfile(outputs[0], final)
        (folder / f"{shot_id}_v{version}.json").write_text(json.dumps({
            "ep": ep, "shot_id": shot_id, "version": version, "seed": seed, "prompt": prompt,
            "first_frame": Path(str(image)).name, "frames": length, "fps": fps,
            "duration": round(length / fps, 2), "timings": job.get("timings", {}),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"shot_id": shot_id, "ep": ep, "version": version, "video": self.url(final),
                "local_path": str(final), "prompt": prompt, "seed": seed,
                "frames": length, "fps": fps}

    # -------------------------------------------------------------- 出片（长任务）
    def film(self, job: dict, params: dict) -> dict:
        """一键出片：配音 → 视频 → 对口型 → 超分 → 成片，就是命令行的 make_episode.py 换了个入口给扣子用。
        一集要一个多小时，插件节点最多等 10 分钟，所以「提交后立刻返回、后台慢慢跑」；每一步已经有结果就跳过，
        中途断了再提交一次会接着做。"""
        ep = params["ep"]
        only = [s for s in (params.get("shots") or "").split(",") if s]
        sr = params.get("sr", params.get("enhance", True)) is not False  # 名字和 create_shot 的 enhance 对齐，两个都认
        lipsync = params.get("lipsync", True) is not False
        out = self.output_dir / ep
        code_root = Path(__file__).resolve().parent.parent
        cmd = [sys.executable, str(code_root / "bridge" / "make_episode.py"), "--ep", ep]
        if only:
            cmd += ["--shots", ",".join(only)]
        if sr:
            cmd.append("--sr")
        if not lipsync:
            cmd.append("--no-lipsync")
        if params.get("bgm"):
            cmd += ["--bgm", str(params["bgm"])]  # 增益不给就用默认值；背景音不给就沿用上一次出片用的（make_episode.py）
            if params.get("bgm_gain") is not None:
                cmd += ["--bgm-gain", str(params["bgm_gain"])]
        if params.get("no_bgm"):
            cmd.append("--no-bgm")
        if self.config.get("comfy_url") == "mock":
            cmd.append("--mock")
        # 告诉 make_episode 和它拉起的每个命令行工具：项目在哪、用哪份配置（项目可以不在代码目录里）
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
               "DRAMA_PROJECT_ROOT": str(self.root)}
        if self.config.get("config_path"):
            env["DRAMA_CONFIG"] = self.config["config_path"]
        JobStore.note(job, f"出片 {ep}（{'、'.join(only) if only else '整集'}"
                           + ("，关键帧和视频做 SeedVR2 超分" if sr else "") + ("，对白镜头对口型" if lipsync else "，不对口型") + "）")
        log_dir = out / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"film_{job['task_id']}.log"
        started = time.time()
        tail: list[str] = []   # 最后几行输出：失败时把原因直接写进 error，不用再翻 steps
        with open(log_path, "w", encoding="utf-8") as log:
            process = subprocess.Popen(cmd, cwd=code_root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", bufsize=1)
            for line in process.stdout:
                line = line.rstrip()
                log.write(line + "\n")
                if line and "it/s" not in line:  # 进度条不记进任务日志；完整的输出在日志文件里
                    JobStore.note(job, line.strip("━ ")[:200])
                    tail = (tail + [line.strip("━ ")])[-3:]
            process.wait()
        del job["steps"][:-60]  # 给插件看的日志只留最后 60 行
        if process.returncode != 0:
            raise RuntimeError("出片中途失败：" + " / ".join(tail) + f"。完整的输出在 {log_path}")
        record_path = out / "make_episode.json"
        record = {}
        if record_path.exists() and record_path.stat().st_mtime >= started - 1:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        film = Path(record.get("film") or (out / f"{ep}_final.mp4"))
        if not film.exists():
            raise RuntimeError(f"没有找到成片文件，完整的输出在 {log_path}")
        job.setdefault("timings", {})["film"] = round(time.time() - started, 1)
        from tts import duration_of
        return {"ep": ep, "shots": only, "video": self.url(film), "local_path": str(film), "log": str(log_path),
                "duration": round(duration_of(film), 2), "sr": bool(sr), "lipsync": bool(lipsync),
                "bgm": record.get("bgm"), "bgm_gain": record.get("bgm_gain"),
                "steps": record.get("steps", []), "timeline": [] if only else self._timeline(out),
                "warnings": self._film_warnings(out, only), "timings": job.get("timings", {})}

    def last_film(self, ep: str) -> dict | None:
        """桥接服务重启之后内存里的任务记录就没了。拿磁盘上的出片记录（make_episode.py 写的 make_episode.json）
        顶上，「成片好了吗」照样答得出来。返回一个长得像任务记录的字典；这一集从没出过片返回 None。"""
        out = self.output_dir / ep
        record_path, final = out / "make_episode.json", out / f"{ep}_final.mp4"
        if not record_path.exists():
            return None
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except ValueError:
            return None
        if record.get("ep") != ep:
            return None
        film = Path(record["film"]) if record.get("film") else None
        if film is None or not film.exists():  # 上一次没做完（或者只留了预览、预览又被删了）：看有没有更早的整集成片
            film = final if final.exists() else None
        if film is None:
            return None
        from tts import duration_of
        steps = record.get("steps") or []
        partial = film.name != final.name  # 上一次只出了部分镜头：这是预览
        notes = [f"（这是磁盘上的出片记录，{time.strftime('%Y-%m-%d %H:%M', time.localtime(record_path.stat().st_mtime))} 写的："
                 "桥接服务重启过，任务号已经查不到了）"]
        if partial:
            notes.append("上一次只出了部分镜头，下面给的是预览的成片，整集的成片没有动")
        error = None
        if not record.get("ok"):
            failed = "、".join(str(step.get("name")) for step in steps if step.get("status") == "failed") or "某一步"
            error = (f"上一次出片没有做完（{failed}）。再提交一次 make_film 会从停下的地方接着做"
                     + ("" if partial else "；下面给的成片是更早一次出片留下的"))
        result = {"ep": ep, "shots": [], "video": self.url(film), "duration": round(duration_of(film), 2),
                  "sr": None, "lipsync": None, "bgm": record.get("bgm"), "bgm_gain": record.get("bgm_gain"),
                  "steps": steps, "timeline": self._timeline(out), "warnings": self._film_warnings(out, []) + notes,
                  "timings": {"film": record.get("seconds")}}
        lines = [f"{step.get('name')}：{step.get('status')}" + (f"（{step.get('why')}）" if step.get("why") else "")
                 for step in steps] + notes
        return {"task_id": "", "kind": "film", "status": "error" if error else "done", "finished": True,
                "created_at": None, "started_at": None, "finished_at": None, "elapsed_sec": record.get("seconds"),
                "result": result, "error": error, "steps": lines}

    @staticmethod
    def _timeline(out: Path) -> list[dict]:
        """成片里每一镜的起止时间（assemble.py 写的 timeline.json）。"""
        path = out / "timeline.json"
        if not path.exists():
            return []
        shots = json.loads(path.read_text(encoding="utf-8")).get("shots", [])
        return [{key: shot.get(key) for key in ("shot_id", "start", "end", "source")} for shot in shots]

    @staticmethod
    def _film_warnings(out: Path, only: list[str]) -> list[str]:
        """把各步记录里值得人看一眼的事汇总：对口型偏弱的、超分后和锚点相似度掉了的。"""
        warnings = []
        wanted = set(only)

        def items(path: Path) -> list[dict]:
            if not path.exists():
                return []
            data = json.loads(path.read_text(encoding="utf-8"))
            return [item for item in data.get("clips", []) if not wanted or item.get("shot_id") in wanted]

        for item in items(out / "clips_lipsync" / "lipsync.json"):
            after = (item.get("qa") or {}).get("syncnet_after") or {}
            score = after.get("sync_similarity")
            if item.get("qa_status") != "pass" or (score is not None and score < 0.8):
                warnings.append(f"对口型 {item['shot_id']}：口型和声音的相似度 {score}，声音错位判定命中 "
                                f"{after.get('av_offset_accuracy')}，要人工看一遍")
        for item in items(out / "enhanced" / "seedvr2.json"):
            before, after = item.get("qa_before"), item.get("qa_after")
            dropped = item.get("identity_dropped")
            if dropped is None and isinstance(before, (int, float)) and isinstance(after, (int, float)) and before >= 0:
                dropped = after < before - 0.05  # 早期记录没有这个字段，按分数现算（阈值和 tools/seedvr2.py 一样）
            if dropped:
                warnings.append(f"关键帧 {item['shot_id']}：超分后和正脸锚点的相似度从 {before} 掉到 "
                                f"{after}，放大前后要人工看一眼")
        if only:
            warnings.append("只出了部分镜头：成片是预览，整集的成片没有动")
        return warnings
