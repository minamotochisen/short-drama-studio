# -*- coding: utf-8 -*-
"""
一键出片：关键帧 → 配音 → 视频 → 对口型 → 放大 → 成片。任何一步已经有结果就跳过。

    python bridge/make_episode.py --ep EP01                # 全流程
    python bridge/make_episode.py --ep EP01 --sr           # 放大后再合成：关键帧和视频都做 SeedVR2 超分
    python bridge/make_episode.py --ep EP01 --bgm 雨声.wav --bgm-gain 0.35   # 铺环境音
    python bridge/make_episode.py --ep EP01 --no-video     # 只做关键帧 + 配音 + 动态剧照版成片
    python bridge/make_episode.py --ep EP01 --shots S03,S03A
    python bridge/make_episode.py --ep EP01 --force        # 关键帧全部重做
    python bridge/make_episode.py --ep EP01 --no-lipsync   # 跳过对口型（实验环境没开的时候）

对口型只做分镜表里标了 "lipsync": true 的对白镜头，要在实验环境的 ComfyUI（8189）里跑；
放大优先建立在对口型后的片段上。这两个环境怎么开见 docs/03。

只做部分镜头（--shots 没给全）的时候，成片另存为 output/<ep>/<ep>_<镜号>.mp4 当预览，不覆盖整集的
EP01_final.mp4 和 timeline.json。每跑一次，把做了哪些步骤写进 output/<ep>/make_episode.json。

背景音没指定（--bgm）就沿用上一次出片用的，这次不铺要写明 --no-bgm：在扣子里点一下「出片」，
不该因为少填一个参数就丢掉环境音。

扣子里也能点：桥接服务的 POST /drama/v1/film（插件工具 make_film）跑的就是这个命令，用环境变量
DRAMA_PROJECT_ROOT 告诉它项目在哪（项目的 assets/ 和 output/ 可以不在代码目录里）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = sys.executable
sys.path.insert(0, str(HERE))
from imaging import latest_version  # noqa: E402
from project import data_root  # noqa: E402

RECORD: list[dict] = []   # 这一趟做了哪些步骤


def step(title: str, cmd: list[str]) -> bool:
    print(f"\n━━━━━━ {title} " + "━" * max(0, 40 - len(title) * 2))
    started = time.time()
    result = subprocess.run(cmd, cwd=ROOT)
    RECORD.append({"name": title, "status": "done" if result.returncode == 0 else "failed",
                   "seconds": round(time.time() - started, 1)})
    if result.returncode != 0:
        print(f"这一步失败（退出码 {result.returncode}），后面的步骤不再执行")
        return False
    return True


def skipped(title: str, why: str = "都已存在") -> None:
    print(f"{title}：{why}，跳过")
    RECORD.append({"name": title, "status": "skipped", "why": why})


def finish(out: Path, ep: str, ok: bool, film: Path | None, started: float, bgm: str | None, bgm_gain: float) -> None:
    """把这一趟的经过写成 output/<ep>/make_episode.json：桥接服务靠它给扣子回话，命令行下也留着当记录。
    背景音也记在这里，下一次没指定的时候就沿用（见 previous_bgm）。"""
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "make_episode.json").write_text(json.dumps(
            {"ep": ep, "ok": ok, "seconds": round(time.time() - started, 1), "film": str(film) if film else None,
             "bgm": bgm, "bgm_gain": bgm_gain, "steps": RECORD}, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:  # 记录写不进去不该让出片失败
        print(f"（出片记录没有写进去：{exc}）")


def locate_bgm(bgm: str) -> Path | None:
    """背景音文件：相对路径先按项目目录找，再按当前目录找。返回绝对路径，找不到返回 None。"""
    path = Path(bgm)
    if path.is_absolute():
        return path if path.exists() else None
    for base in (data_root(), Path.cwd()):
        if (base / path).exists():
            return (base / path).resolve()
    return None


def previous_bgm(out: Path, ep: str) -> tuple[str | None, float]:
    """上一次出片用的背景音和增益。没记录过、或者那个文件已经不在了，就当没有。"""
    path = out / "make_episode.json"
    if not path.exists():
        return None, 0.25
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None, 0.25
    found = locate_bgm(record["bgm"]) if record.get("ep") == ep and record.get("bgm") else None
    if not found:
        return None, 0.25
    return str(found), float(record.get("bgm_gain") or 0.25)


def newer(a: Path | None, b: Path | None) -> bool:
    return bool(a and b and a.exists() and b.exists() and a.stat().st_mtime > b.stat().st_mtime)


def sr_pending(out: Path, shots: list[str]) -> list[str]:
    """还没有放大片段、或视频重出过（放大片段的文件名对不上、或者比视频旧）的镜头。"""
    pending = []
    for sid in shots:
        clip = latest_version(out / "clips", sid, "mp4") if (out / "clips").exists() else None
        if not clip:
            continue
        sr = latest_version(out / "clips_seedvr", sid, "mp4") if (out / "clips_seedvr").exists() else None
        plain = latest_version(out / "clips_sr", sid, "mp4") if (out / "clips_sr").exists() else None
        if not ((sr and sr.name == clip.name) or (plain and plain.name == clip.name)) or newer(clip, sr):
            pending.append(sid)
    return pending


def video_pending(out: Path, shots: list[str]) -> list[str]:
    """还没有视频片段的镜头，和关键帧改过之后没重出的。视频只能从关键帧那一帧往下动：关键帧换了（返工、重出），
    旧片段的首帧就对不上了，按文件时间认。"""
    pending = []
    for sid in shots:
        clip = latest_version(out / "clips", sid, "mp4") if (out / "clips").exists() else None
        if not clip or newer(latest_version(out, sid, "png"), clip):
            pending.append(sid)
    return pending


def keyframe_pending(out: Path, shots: list[dict]) -> list[str]:
    """关键帧还没放大的镜头：enhanced/ 里没有和最新版本同名的结果（没做过，或关键帧重出过、版本号对不上）。"""
    pending = []
    for shot in shots:
        raw = latest_version(out, shot["shot_id"], "png")
        if raw and not (out / "enhanced" / raw.name).exists():
            pending.append(shot["shot_id"])
    return pending


def run(args, shots: list[dict], todo: list[str], only: list[str], out: Path) -> tuple[int, Path | None]:
    partial = bool(only) and len(todo) < len(shots)   # 只做了部分镜头：成片另存预览，不动整集的
    # 背景音：指定了就用指定的；明确说不要（--no-bgm）就不铺；没说就沿用上一次的——
    # 在扣子里点一下「出片」不该因为少填一个参数就丢掉环境音
    bgm, bgm_gain = args.bgm, args.bgm_gain
    if bgm:
        found = locate_bgm(bgm)
        if not found:
            print(f"背景音文件找不到：{bgm}（相对路径先按项目目录找，再按当前目录找）")
            return 1, None
        bgm = str(found)
    if bgm and bgm_gain is None:
        bgm_gain = 0.25
    if not bgm and not args.no_bgm:
        old, old_gain = previous_bgm(out, args.ep)
        if old:
            bgm, bgm_gain = old, (bgm_gain if bgm_gain is not None else old_gain)
            print(f"背景音沿用上一次出片的：{old}（增益 {bgm_gain}）")
    elif not bgm:
        print("这次不铺背景音（--no-bgm）")
    args.bgm_resolved, args.bgm_gain_resolved = bgm, (bgm_gain if bgm_gain is not None else 0.25)

    missing = [] if args.force else [sid for sid in todo if not list(out.glob(f"{sid}_v*.png"))]
    targets = todo if args.force else missing
    if targets:  # 只补缺的镜头，已有的关键帧不重做
        if not step("关键帧", [PY, "bridge/batch_runner.py", "--ep", args.ep] + (["--mock"] if args.mock else [])
                    + ["shot", "--shot", ",".join(targets)]):
            return 1, None
    else:
        skipped("关键帧")

    if args.sr and args.mock:
        skipped("关键帧超分（SeedVR2）", "假客户端模式不跑模型")
    elif args.sr:
        pending = keyframe_pending(out, [s for s in shots if s["shot_id"] in todo])
        if not pending:
            skipped("关键帧超分（SeedVR2）")
        elif not step("关键帧超分（SeedVR2）",
                      [PY, "tools/seedvr2.py", "--ep", args.ep, "--keyframes", "--shots", ",".join(pending)]):
            return 1, None

    if args.mock:
        skipped("配音", "假客户端模式不联网")
    elif not step("配音", [PY, "bridge/tts.py", "--ep", args.ep] + (["--shots", ",".join(todo)] if only else [])):
        return 1, None

    if not args.no_video:
        clips = out / "clips"
        pending = [] if args.mock else video_pending(out, todo)
        if pending:
            print("要出视频的镜头：" + "、".join(pending) + "（没有片段，或者关键帧改过了）")
            if not step("图生视频", [PY, "bridge/batch_runner.py", "--ep", args.ep]
                        + (["--mock"] if args.mock else []) + ["video", "--shot", ",".join(pending)]):
                return 1, None
        else:
            skipped("视频片段")

        syncing = [s["shot_id"] for s in shots if s["shot_id"] in todo and s.get("lipsync")]
        stale = []
        for sid in syncing:
            clip = latest_version(clips, sid, "mp4")
            synced = out / "clips_lipsync" / clip.name if clip else None
            audio = out / "audio" / f"{sid}.mp3"
            # 没做过的、视频换过的、配音换过的（重新合成过，口型就对不上了）都要重做
            if not synced or not synced.exists() or newer(audio, synced) or newer(clip, synced):
                stale.append(sid)
        if syncing and not (args.no_lipsync or args.mock):
            if stale and not step("对口型", [PY, "tools/lipsync.py", "--ep", args.ep, "--shots", ",".join(stale)]):
                return 1, None
            elif not stale:
                skipped("对口型片段")
        elif syncing:
            skipped("对口型", "跳过对口型" if args.no_lipsync else "假客户端模式没有实验环境")

        if args.sr and args.mock:
            skipped("放大（SeedVR2）", "假客户端模式不跑模型")
        elif args.sr:
            pending = sr_pending(out, todo)
            if pending:
                if not step("放大（SeedVR2）", [PY, "tools/seedvr2.py", "--ep", args.ep, "--shots", ",".join(pending)]):
                    return 1, None
            else:
                skipped("放大片段")

    film = out / (f"{args.ep}_{'-'.join(todo)[:60]}.mp4" if partial else f"{args.ep}_final.mp4")
    cmd = [PY, "bridge/assemble.py", "--ep", args.ep] + (["--shots", ",".join(todo)] if only else [])
    if args.no_video or args.mock:
        cmd.append("--keyframes")
    if args.sr and not args.mock:  # 剧照版也认：有关键帧就用放大过的那张
        cmd.append("--sr")
    if bgm:
        cmd += ["--bgm", bgm, "--bgm-gain", str(bgm_gain)]
    if partial:
        print(f"只做了部分镜头：成片另存为预览 {film.name}，整集的 {args.ep}_final.mp4 没有动")
        cmd += ["--out", str(film)]
    if not step("成片", cmd):
        return 1, None
    return 0, film


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 一键出片")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--shots", help="只做这些镜头，逗号分隔（没给全时成片另存为预览，不覆盖整集的）")
    parser.add_argument("--no-video", action="store_true", help="不做图生视频，用关键帧做动态剧照")
    parser.add_argument("--no-lipsync", action="store_true", help="跳过对口型")
    parser.add_argument("--force", action="store_true", help="关键帧全部重做")
    parser.add_argument("--mock", action="store_true", help="用假客户端，不连 ComfyUI、不联网")
    parser.add_argument("--sr", action="store_true",
                        help="放大后再合成：关键帧做 SeedVR2 超分，视频片段做 SeedVR2 超分，成片用放大后的素材")
    parser.add_argument("--bgm", help="背景音乐或环境音文件，可选；不给就沿用上一次出片用的（记在 make_episode.json 里）")
    parser.add_argument("--no-bgm", action="store_true", help="这次不铺背景音，也不用沿用上一次的")
    parser.add_argument("--bgm-gain", type=float,
                        help="背景音的增益，默认 0.25（适合正常电平的音乐；程序合成的环境音电平偏低，用 0.35 左右）")
    args = parser.parse_args()

    project = data_root()
    shots = json.loads((project / "assets" / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))
    only = [s.strip() for s in (args.shots or "").split(",") if s.strip()]
    todo = [s["shot_id"] for s in shots if not only or s["shot_id"] in only]
    out = project / "output" / args.ep

    started, film, code = time.time(), None, 1
    keep = previous_bgm(out, args.ep)  # run() 没走到定背景音那一步就出错时，记录里留着上一次的
    try:
        code, film = run(args, shots, todo, only, out)
    finally:
        finish(out, args.ep, code == 0, film, started,
               getattr(args, "bgm_resolved", keep[0]), getattr(args, "bgm_gain_resolved", keep[1]))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
