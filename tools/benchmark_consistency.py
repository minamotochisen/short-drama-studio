# -*- coding: utf-8 -*-
"""
对比实验：有参考图 vs 无参考图，各镜的「人脸相似度」差多少；并给出质检阈值的校准依据。

数据来源是每次出图时写下的 output/<集号>/<镜号>_v<N>.json（里面有 qa.per_character）。
用法:
    python bridge/batch_runner.py shot --all                 # 有参考图的一组
    python bridge/batch_runner.py shot --all --no-refs       # 无参考图的对照组
    python tools/benchmark_consistency.py --ep EP01          # 汇总成表
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))

# 角色资产里带人脸的图：用来做阈值校准
SAME_ASSETS = [
    ("main.png", "全身母版"), ("portrait.png", "正脸特写"), ("full_side.png", "全身侧面"),
    ("expr_开心.png", "表情·开心"), ("expr_愤怒.png", "表情·愤怒"),
    ("expr_悲伤.png", "表情·悲伤"), ("expr_惊讶.png", "表情·惊讶"),
]


def load_shots(ep: str) -> dict[str, list[dict]]:
    folder = ROOT / "output" / ep
    found: dict[str, list[dict]] = {}
    if not folder.exists():
        return found
    for path in sorted(folder.glob("S*_v*.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        found.setdefault(meta["shot_id"], []).append(meta)
    for metas in found.values():  # 按数字排版本号，保证 [-1] 取到的是最新一版
        metas.sort(key=lambda m: int(m.get("version") or 0))
    return found


def score_of(meta: dict) -> tuple[float | None, str]:
    qa = meta.get("qa") or {}
    per = [v for v in (qa.get("per_character") or {}).values() if v is not None]
    return (min(per) if per else None), qa.get("qa_status", "skip")


def calibration(project, qa) -> tuple[list[list[str]], float | None, float | None]:
    """阈值校准：同一角色的不同资产 vs 自己的正脸锚点应该高；不同角色的资产 vs 这个锚点应该低。

    基准只用平静表情的正脸锚点。实测表情会主导嵌入相似度——两个人的愤怒脸之间就有 0.56，
    比同一个人的侧面照还高，所以把表情图也当参考会让两类完全重叠。"""
    rows = [["样本", "含义", "与正脸锚点的相似度"]]
    chars = sorted(d for d in (project.assets / "characters").glob("CHAR_*") if d.is_dir())
    same, cross = [], []
    for folder in chars:
        anchor = folder / "face_anchor.png"
        emb = qa.embeddings(anchor) if anchor.exists() else []
        if not emb:
            continue
        short = folder.name.split("_", 1)[-1]
        for name, label in SAME_ASSETS:
            path = folder / name
            faces = qa.embeddings(path) if path.exists() else []
            if faces:
                score = max(qa.cosine(emb[0], f) for f in faces)
                same.append(score)
                rows.append([f"{short}/{name}", f"同一角色·{label}", f"{score:.3f}"])
        for other in chars:
            if other == folder:
                continue
            other_short = other.name.split("_", 1)[-1]
            for name, label in SAME_ASSETS:
                path = other / name
                faces = qa.embeddings(path) if path.exists() else []
                if faces:
                    score = max(qa.cosine(emb[0], f) for f in faces)
                    cross.append(score)
                    rows.append([f"{other_short}/{name} ↔ {short}的锚点", "不同角色", f"{score:.3f}"])
    return rows, (min(same) if same else None), (max(cross) if cross else None)


def cross_shot(shots: list[dict], metas: dict[str, dict], qa) -> dict[str, list[float]]:
    """镜间一致性：同一角色在不同镜头里的脸，两两比对相似度。只统计单人镜头里可比对的（够大、够正的）那张脸。

    「与锚点的相似度」在 AI 脸上区分度有限——纯文字出图的对照组也能到 0.5。观众真正感受到的是
    「上一镜和这一镜是不是同一个人」，所以再算一遍镜头与镜头之间的相似度。"""
    faces: dict[str, list] = {}
    for shot in shots:
        meta = (metas.get(shot["shot_id"]) or [None])[-1]  # 取最新的一版
        chars = [c for c in shot.get("characters") or [] if c.get("id")]
        if not meta or shot.get("no_face") or len(chars) != 1:
            continue
        found = [item for item in qa.analyze(ROOT / "output" / meta["ep"] / f"{shot['shot_id']}_v{meta['version']}.png")
                 if item[2]]
        if found:
            faces.setdefault(chars[0]["id"], []).append(found[0][1])
    result = {}
    for char_id, embeddings in faces.items():
        result[char_id] = [qa.cosine(a, b) for i, a in enumerate(embeddings) for b in embeddings[i + 1:]]
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--baseline", default=None, help="对照组集号，默认 <ep>_norefs")
    args = parser.parse_args()
    baseline = args.baseline or f"{args.ep}_norefs"

    with_refs, without = load_shots(args.ep), load_shots(baseline)
    if not with_refs:
        print(f"没有找到 {args.ep} 的出图记录")
        return 1
    shots = json.loads((ROOT / "assets" / "shots" / f"{args.ep}.json").read_text(encoding="utf-8"))

    lines = ["| 镜号 | 景别 | 参考图 | 有参考图：相似度 / 结果 | 无参考图：相似度 / 结果 | 用时 |",
             "|---|---|---|---|---|---|"]
    pairs = []
    times = []
    for shot in shots:
        sid = shot["shot_id"]
        a = with_refs.get(sid, [None])[-1]
        b = without.get(sid, [None])[-1]
        sa, ra = score_of(a) if a else (None, "—")
        sb, rb = score_of(b) if b else (None, "—")
        fa = f"{sa:.3f}" if sa is not None else "—"
        fb = f"{sb:.3f}" if sb is not None else "—"
        refs = f"{len(a['refs'])} 张" if a else "—"
        took = round(sum(a["timings"].values())) if a and a.get("timings") else None  # 局部返工过的记在 edit 里
        secs = f"{took}s" if took is not None else "—"
        if took is not None:
            times.append(took)
        if sa is not None and sb is not None:
            pairs.append((sa, sb))
        lines.append(f"| {sid} | {shot.get('shot_size', '')} | {refs} | {fa} / {ra} | {fb} / {rb} | {secs} |")

    print("\n".join(lines))
    print()
    if pairs:
        ga = [p[0] for p in pairs]
        gb = [p[1] for p in pairs]
        print(f"可比样本 {len(pairs)} 镜：")
        print(f"  有参考图   平均 {statistics.mean(ga):.3f}，最低 {min(ga):.3f}，逐镜都高于对照组的 {sum(a > b for a, b in pairs)}/{len(pairs)}")
        print(f"  无参考图   平均 {statistics.mean(gb):.3f}，最高 {max(gb):.3f}")
    if times:
        print(f"  单镜出图用时：平均 {statistics.mean(times):.0f}s，最快 {min(times):.0f}s，最慢 {max(times):.0f}s")

    try:
        from qa import THRESHOLD, FaceQA
        from project import Project
        qa = FaceQA(ROOT / "models" / "qa")
        if qa.ready:
            with_a = cross_shot(shots, with_refs, qa)
            with_b = cross_shot(shots, without, qa)
            names = {c["id"]: c.get("name", c["id"])
                     for d in Project(ROOT).assets.glob("characters/CHAR_*/card.json")
                     for c in [json.loads(d.read_text(encoding="utf-8"))]}
            print("\n镜间一致性（同一角色在单人镜头里的脸两两比对；括号内是样本对数）：")
            print(f"  {'角色':6} {'有参考图：平均 / 最低':24} {'无参考图：平均 / 最低':24}")
            for char_id in sorted(set(with_a) | set(with_b)):
                cells = []
                for group in (with_a, with_b):
                    values = group.get(char_id) or []
                    cells.append(f"{statistics.mean(values):.3f} / {min(values):.3f} ({len(values)})" if values else "—")
                print(f"  {names.get(char_id, char_id):6} {cells[0]:24} {cells[1]:24}")

            rows, same_min, cross_max = calibration(Project(ROOT), qa)
            print("\n阈值校准（都以平静表情的正脸锚点为基准）：")
            for row in rows:
                print("  " + " | ".join(row))
            if same_min is not None and cross_max is not None:
                print(f"\n  同一角色最低 {same_min:.3f}，不同角色最高 {cross_max:.3f}")
                if same_min > cross_max:
                    middle = (same_min + cross_max) / 2
                    print(f"  两类之间有间隔，分界点在 {middle:.3f}；当前阈值 {qa.threshold:.3f}"
                          f"（{'默认值' if qa.threshold == THRESHOLD else '配置文件里指定的'}）")
                else:
                    print("  两类重叠，这套识别模型分不开这两个角色，单靠人脸相似度不可靠，要以人工复核为主")
    except Exception as exc:
        print(f"阈值校准跳过: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
