# -*- coding: utf-8 -*-
"""
本地批量模式：不经过扣子，直接在命令行跑完整流程。

适合：第一次跑通、批量出图、做对比实验、模型调试。
与扣子模式共用同一套管线，行为完全一致。

用法:
    python bridge/batch_runner.py install demo/EP01_修车厂.json        # 把剧本里的角色卡/场景卡装进 assets/
    python bridge/batch_runner.py plan --shot S03                       # 只看编译后的提示词
    python bridge/batch_runner.py candidates --id CHAR_001              # 选角：一次出 4 张全身母版候选
    python bridge/batch_runner.py character --id CHAR_001 --seed 223346 # 用选中的种子走完整流程
    python bridge/batch_runner.py character --id CHAR_001 --keep-main   # 母版不动，只重做特写之后的步骤
    python bridge/batch_runner.py shot --shot S03                       # 生成一镜关键帧
    python bridge/batch_runner.py shot --shot S03 --enhance             # 出完接着做 SeedVR2 超分
    python bridge/batch_runner.py shot --all                            # 整集关键帧
    python bridge/batch_runner.py edit --shot S03 --prompt "去掉室内的雨丝"  # 局部返工：只改一张现成的关键帧
    加 --mock 用假客户端跑通流程；--config 指定配置文件
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from comfy_client import ComfyError  # noqa: E402
from imaging import latest_version  # noqa: E402
from pipelines import Pipelines  # noqa: E402
from project import DEFAULT_STYLE, Project  # noqa: E402
from server import load_config, make_client  # noqa: E402


def _fake_job(kind: str, params: dict) -> dict:
    return {"task_id": "local", "kind": kind, "status": "running", "params": params,
            "result": None, "error": None, "steps": [], "timings": {}}


class Runner:
    def __init__(self, args):
        self.config_path = Path(args.config)
        self.config = load_config(self.config_path)
        if self.config.get("project_root") in (".", "", None):
            self.config["project_root"] = str(self.config_path.resolve().parent.parent)
        self.project = Project(self.config["project_root"])
        self.client = make_client(self.config, mock=args.mock)
        self.pipes = Pipelines(self.client, self.project, self.config,
                               self.config["public_base_url"] or "http://127.0.0.1:8190")
        self.ep = args.ep
        self.shots = self._load_shots()

    def _load_shots(self) -> list[dict]:
        path = self.project.assets / "shots" / f"{self.ep}.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))

    def _report(self, job: dict, result: dict) -> None:
        for line in job["steps"]:
            print("   ", line)
        timings = job.get("timings") or {}
        if timings:
            print("    耗时:", "，".join(f"{k} {v}s" for k, v in timings.items()))

    # ---------------------------------------------------------------- 命令
    def install(self, args) -> int:
        data = json.loads(Path(args.script).read_text(encoding="utf-8"))
        style = data.get("style_sentence") or DEFAULT_STYLE
        settings = {"title": data.get("title", ""), "style_sentence": style,
                    "aspect": data.get("aspect", "9:16")}
        self.project.assets.mkdir(parents=True, exist_ok=True)
        (self.project.assets / "project.json").write_text(
            json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
        for card in data.get("characters") or []:
            folder = self.project.assets / "characters" / f"{card['id']}_{card.get('name', '')}"
            self.project.save_card(folder, card)
            print(f"角色卡 {card['id']} {card.get('name', '')} -> {folder}")
        for card in data.get("scenes") or []:
            folder = self.project.assets / "scenes" / f"{card['id']}_{card.get('name', '')}"
            self.project.save_card(folder, card)
            print(f"场景卡 {card['id']} {card.get('name', '')} -> {folder}")
        shots = data.get("shots") or []
        if shots:
            folder = self.project.assets / "shots"
            folder.mkdir(parents=True, exist_ok=True)
            ep = shots[0].get("ep", "EP01")
            (folder / f"{ep}.json").write_text(
                json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"分镜表 {ep} 共 {len(shots)} 镜 -> {folder / (ep + '.json')}")
        return 0

    def plan(self, args) -> int:
        shot = next((s for s in self.shots if s["shot_id"] == args.shot), None) if args.shot else None
        if shot is None:
            print(f"没有找到镜头 {args.shot}（先执行 install）")
            return 1
        plan = self.pipes.plan({"shot": shot})
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    def candidates(self, args) -> int:
        job = _fake_job("candidates", {"id": args.id})
        result = self.pipes.main_candidates(job, {"id": args.id, "seed": args.seed, "count": args.count})
        self._report(job, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"\n挑中哪张，就用它的种子跑完整流程：character --id {args.id} --seed <种子>")
        return 0

    def character(self, args) -> int:
        job = _fake_job("character", {"id": args.id})
        started = time.time()
        result = self.pipes.character(job, {"id": args.id, "seed": args.seed, "main_image": args.main,
                                            "regenerate_main": not args.keep_main,
                                            "regenerate_portrait": not args.keep_main,
                                            "with_turnaround": not args.no_extras,
                                            "with_expressions": not args.no_extras})
        self._report(job, result)
        print(f"完成，总用时 {time.time() - started:.0f} 秒")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    def scene(self, args) -> int:
        job = _fake_job("scene", {"id": args.id})
        result = self.pipes.scene(job, {"id": args.id, "seed": args.seed})
        self._report(job, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    def _targets(self, args) -> list[dict]:
        """--all 取整集；否则按 --shot 取，支持逗号分隔多个镜号。"""
        wanted = {s.strip() for s in (getattr(args, "shot", "") or "").split(",") if s.strip()}
        return self.shots if getattr(args, "all", False) else [s for s in self.shots if s["shot_id"] in wanted]

    def video(self, args) -> int:
        targets = self._targets(args)
        if not targets:
            print(f"没有找到镜头 {args.shot}（先执行 install）")
            return 1
        for shot in targets:
            frame = latest_version(self.pipes.output_dir / self.ep, shot["shot_id"], "png")
            if not frame:
                print(f"跳过 {shot['shot_id']}：还没有关键帧，先执行 shot")
                continue
            print(f"\n== 视频 {shot['shot_id']} · 首帧 {frame.name}")
            job = _fake_job("video", {"shot": shot})
            length = args.length or int(round(float(shot.get("duration_sec") or 5) * args.fps / 4)) * 4 + 1  # 4n+1
            result = self.pipes.video(job, {"shot": shot, "ep": self.ep, "image": str(frame),
                                            "length": length, "fps": args.fps, "seed": args.seed})
            self._report(job, result)
            print(f"    -> {result['video']}")
        return 0

    def edit(self, args) -> int:
        shot = next((s for s in self.shots if s["shot_id"] == args.shot), None) if args.shot else None
        if args.shot and shot is None:
            print(f"没有找到镜头 {args.shot}（先执行 install）")
            return 1
        image = args.image
        if not image and shot:
            image = str(latest_version(self.pipes.output_dir / self.ep, shot["shot_id"], "png") or "")
        if not image:
            print("要改哪张图：给 --shot（这一镜的最新关键帧）或 --image（图片路径）")
            return 1
        print(f"\n== 局部返工 {args.shot or Path(image).stem} · 原图 {Path(image).name}")
        job = _fake_job("edit", {"shot": shot} if shot else {"image": image})
        result = self.pipes.edit(job, {"shot": shot, "ep": self.ep, "image": image,
                                       "prompt": args.prompt, "seed": args.seed, "enhance": args.enhance})
        self._report(job, result)
        print(f"    -> {result['image']}")
        return 0

    def shot(self, args) -> int:
        targets = self._targets(args)
        if not targets:
            print(f"没有找到镜头 {args.shot}（先执行 install）")
            return 1
        for shot in targets:
            print(f"\n== {shot['shot_id']} {shot.get('shot_size', '')} · {shot.get('action', '')}")
            job = _fake_job("shot", {"shot": shot})
            result = self.pipes.shot(job, {"shot": shot, "ep": self.ep, "seed": args.seed,
                                           "prompt": args.prompt, "no_refs": args.no_refs,
                                           "enhance": args.enhance})
            self._report(job, result)
            print(f"    -> {result['image']}")
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 本地批量模式")
    parser.add_argument("--config", default=os.environ.get("DRAMA_CONFIG") or str(HERE / "config.json"))
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--mock", action="store_true", help="用假客户端")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("install", help="把剧本 JSON 里的角色卡、场景卡、分镜表装进 assets/")
    p.add_argument("script")
    p.set_defaults(fn="install")
    p = sub.add_parser("plan", help="查看编译后的提示词")
    p.add_argument("--shot", required=True)
    p.set_defaults(fn="plan")
    p = sub.add_parser("candidates", help="选角：一次出几张全身母版候选并拼成对比图")
    p.add_argument("--id", required=True)
    p.add_argument("--count", type=int, default=4, help="候选张数，默认 4")
    p.add_argument("--seed", help="起始种子，默认取角色卡里的")
    p.set_defaults(fn="candidates")
    p = sub.add_parser("character", help="生成角色资产包")
    p.add_argument("--id", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--no-extras", action="store_true", help="只出全身母版、正脸特写和正脸锚点")
    p.add_argument("--keep-main", action="store_true", help="主图满意时不动它，只重做特写及之后的步骤")
    p.add_argument("--main", help="用现成的图片当全身母版：选角选中的那张，或自己准备的参考照")
    p.set_defaults(fn="character")
    p = sub.add_parser("scene", help="生成场景空镜")
    p.add_argument("--id", required=True)
    p.add_argument("--seed", type=int)
    p.set_defaults(fn="scene")
    p = sub.add_parser("shot", help="生成分镜关键帧")
    p.add_argument("--shot", help="镜号，如 S03；多个用逗号分隔")
    p.add_argument("--all", action="store_true", help="整集")
    p.add_argument("--seed", type=int)
    p.add_argument("--prompt", help="手动覆盖提示词")
    p.add_argument("--no-refs", action="store_true", help="对照实验：不给参考图，结果存到 <集号>_norefs")
    p.add_argument("--enhance", action="store_true",
                   help="出完接着做 SeedVR2 超分，返回放大后的那一张（output/<集号>/enhanced/）")
    p.set_defaults(fn="shot")
    p = sub.add_parser("edit", help="局部返工：用编辑模型改一张现成的关键帧，只改指令提到的内容")
    p.add_argument("--shot", help="镜号，如 S03；默认改这一镜的最新关键帧，结果另存为新版本")
    p.add_argument("--image", help="要改的图片路径。单独用时结果放到 output/_edits/；和 --shot 一起用表示拿这一镜的指定版本当原图")
    p.add_argument("--prompt", required=True, help="修改指令，如「去掉画面里室内的雨丝」")
    p.add_argument("--seed", type=int)
    p.add_argument("--enhance", action="store_true", help="改完接着做 SeedVR2 超分")
    p.set_defaults(fn="edit")
    p = sub.add_parser("video", help="由关键帧生成视频片段（本地 Wan 草稿）")
    p.add_argument("--shot", help="镜号，如 S03；多个用逗号分隔")
    p.add_argument("--all", action="store_true", help="整集")
    p.add_argument("--length", type=int, help="帧数，4n+1。不填则按分镜表里每镜的 duration_sec 换算")
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--seed", type=int)
    p.set_defaults(fn="video")

    args = parser.parse_args()
    try:
        return getattr(Runner(args), args.fn)(args)
    except ComfyError as exc:
        print(f"ComfyUI 调用失败: {exc}\n  详情: {exc.details}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
