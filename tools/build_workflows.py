# -*- coding: utf-8 -*-
"""
生成 ComfyUI 可拖入的工作流文件（界面格式）和对应的 API 模板。

界面文件与桥接服务提交的图出自同一份定义（bridge/graphs.py），
所以「在界面里手动跑」和「扣子自动跑」用的是同一套连线与参数。

    python tools/build_workflows.py            # 生成到 comfyui/workflows/ 与 comfyui/api_templates/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bridge"))
sys.path.insert(0, str(ROOT / "tools"))
from graphs import (QWEN_DEFAULTS, build_character_sheet, build_scene, build_shot, build_upscale,  # noqa: E402
                    build_wan_i2v)
from prompt_compiler import (EXPRESSIONS, compile_expression_prompt, compile_main_prompt,  # noqa: E402
                             compile_portrait_prompt, compile_view_prompt)
from wf_convert import api_to_ui, load_info  # noqa: E402

OUT_UI = ROOT / "comfyui" / "workflows"
OUT_API = ROOT / "comfyui" / "api_templates"
EXAMPLE = "example.png"
NOTE_W, NOTE_H = 760, 300

HEADER = """## {title}

{body}

---
**文件去向**：ComfyUI 的 `output/drama/...` 目录。模型放在 `ComfyUI/models/` 下对应的子目录。
**自动跑**：`python bridge/batch_runner.py ...` 或通过扣子调用桥接服务，用的是同一套连线与参数。"""


def _write(name: str, ui: dict, api_graph: dict | None) -> None:
    (OUT_UI / name).write_text(json.dumps(ui, ensure_ascii=False, indent=2), encoding="utf-8")
    if api_graph is not None:
        (OUT_API / name).write_text(json.dumps(api_graph, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {name}  节点 {len(ui['nodes'])} 个")


def _with_note(ui: dict, title: str, body: str) -> dict:
    for node in ui["nodes"]:
        node["pos"][1] += NOTE_H + 60
    ui["last_node_id"] += 1
    ui["nodes"].append({
        "id": ui["last_node_id"], "type": "MarkdownNote", "pos": [40, 40], "size": [NOTE_W, NOTE_H],
        "flags": {}, "order": 0, "mode": 0, "inputs": [], "outputs": [], "properties": {},
        "widgets_values": [HEADER.format(title=title, body=body.strip())],
    })
    return ui


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--install", action="store_true",
                        help="同时装进 ComfyUI 的工作流侧边栏（用户 workflows 目录）")
    parser.add_argument("--comfy-dir", default="D:/ComfyUI_windows_portable/ComfyUI")
    args = parser.parse_args()

    info = load_info()
    OUT_UI.mkdir(parents=True, exist_ok=True)
    OUT_API.mkdir(parents=True, exist_ok=True)
    qwen = QWEN_DEFAULTS
    card = {"name": "林夏", "age_range": "24岁左右", "gender": "女", "hair": "黑色微卷齐肩短发",
            "key_features": ["左眉尾一颗小痣", "薄唇", "轻微黑眼圈"],
            "outfits": [{"id": "OUT_A", "desc": "深炭灰工装外套内搭米白T恤"}],
            "forbidden": ["眼镜", "浓妆"]}
    expressions = [(e, compile_expression_prompt(card, e)) for e in EXPRESSIONS]
    print("生成界面工作流:")

    sheet_graph = build_character_sheet(
        qwen, main_prompt=compile_main_prompt(card, None), portrait_prompt=compile_portrait_prompt(card),
        side_prompt=compile_view_prompt(card, "side"), expr_prompts=expressions, seed=123456)
    _write("01-角色定妆卡.json", _with_note(api_to_ui(sheet_graph, info), "01 角色定妆卡", """
一张图做完角色资产包：**全身主图 → 正脸特写 → 全身侧面 → 与主图拼成定妆卡 → 4 张表情**。

1. 改「主图提示词」节点：写清年龄段、发型、3–5 个不变的特征点、套装（颜色+材质+版型）
2. 其余提示词节点里的角色名改成你的角色名
3. 点 Run。主图、正脸特写、定妆卡、侧面、4 张表情共 8 张图

**为什么要先出特写**：模型出的主图是全身照，脸只有一百多像素，直接裁出来当参考是糊的。
近景的身份参考要用「正脸特写」那张，中远景用「定妆卡」那张。

界面版的特写以整张主图为参考，构图偶尔会跑成全身——跑成全身就换一个种子重跑。
桥接服务没有这个问题：它先把主图的头肩区域裁出来当参考，构图是锁死的，还会自动比对相似度。"""), None)

    scene_graph = build_scene(qwen, prompt=(
        "【画面】生成一张短剧空镜头，画面中没有任何人物：老城区修车厂二楼的休息区，铁皮墙面，一张旧沙发，"
        "窗外能看到楼下的举升机，阴天午后。【镜头】竖屏构图，平视，广角镜头，景深自然。"
        "【环境】窗边散射光，主光源来自画面左侧的窗，色温偏冷。【约束】画面中不出现人物、文字、水印。"),
        seed=100001, prefix="drama/SCN_001/empty_plate")
    _write("02-场景空镜.json", _with_note(api_to_ui(scene_graph, info), "02 场景空镜", """
每个场景一张**没有人物的背景图**，给分镜当参考图，用来锚定环境。

改「提示词」节点：地点 + 时间天气 + 主光源方向和色温。约束里保留「不出现人物」。
**为什么需要它**：同一场景的所有分镜共用同一张空镜，光线方向和色温才不会镜与镜之间跳。

**不要写具体焦距**（35mm、85mm）：模型会把这个数字画在画面上，像相机取景器。"""), scene_graph)

    shot_graph = build_shot(qwen, refs=[EXAMPLE] * 2, prompt=(
        "【参考】图1是林夏的正脸定妆照，图2是修车厂休息区的空景。\n"
        "【人物】林夏（与图1是同一个人，深炭灰工装外套内搭米白T恤）。\n"
        "【画面】竖屏短剧画面：林夏抬手把湿发别到耳后，目光避开镜头，神情隐忍。\n"
        "【镜头】近景：胸部以上的近景，头顶靠近画面上缘，45° 侧，人物位于画面中央。\n"
        "【环境】修车厂休息区，阴天午后，窗边散射光，一侧脸颊受光。\n"
        "【风格】写实风格短剧剧照，电影感，自然皮肤质感，细节清晰。\n"
        "【约束】林夏：不戴眼镜，没有胡子，不化浓妆；林夏嘴唇闭合，不说话；画面干净，不出现文字、水印、字幕、logo。"),
        seed=777001, prefix="drama/EP01/S04")
    _write("03-分镜关键帧.json", _with_note(api_to_ui(shot_graph, info), "03 分镜关键帧", """
「Load Image」从上到下依次是 **图1 / 图2 / 图3**（排在前面的参考图影响更大）。用不到的参考位删掉即可：

| 镜头 | 图1 | 图2 | 图3 |
|---|---|---|---|
| 单人近景 / 特写 | 正脸锚点 | 场景空镜 | — |
| 全景 / 中景 | 定妆卡（全身） | 正脸锚点 | 场景空镜 |
| 双人同框 | 说话者正脸 | 另一人正脸 | 场景空镜 |
| 手部 / 道具特写 | 场景空镜 | — | — |

示例是一个胸上近景。四条实测出来的规则：

1. **景别要翻译成「画面里拍到什么」**：「胸部以上」「只有头部和肩膀」，只写「近景」模型会出全身
2. **近景 / 特写的套装句只写上衣**：写了裤子和鞋，模型为了画出它们就一定给全身
3. **近景不要挂定妆卡**（它是全身照，模型照着出全身）
4. **手部特写不要挂任何人物参考图**，否则整个人会被画进画面

**提示词只写动作、机位、光线、环境，不要描写五官**，重复描写长相会与参考图打架。
对白镜写「正在说话」，旁白镜写「嘴唇闭合，不说话」。

空白画布节点决定出图分辨率（默认 720×1280），最后的放大节点把它变成 1080×1920。"""), shot_graph)

    wan_graph = build_wan_i2v(
        {"unet": "wan2.2_ti2v_5B_fp16.safetensors", "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
         "vae": "wan2.2_vae.safetensors"}, image=EXAMPLE, prompt=(
            "缓慢推近。林夏缓缓抬手把湿发别到耳后，视线从镜头方向移开。嘴唇闭合，不说话。"
            "人物外貌、服装与首帧保持一致。"), seed=777001, prefix="drama/EP01/clips/S04")
    _write("04-图生视频-本地Wan.json", _with_note(api_to_ui(wan_graph, info), "04 图生视频（本地 Wan 2.2 草稿）", """
上传一张**已通过质检的关键帧**作为首帧。提示词**只写运动**：运镜 + 动作的进行时描述。

- 帧数要满足 4n+1：49 帧 @ 16fps ≈ 3 秒，81 帧 ≈ 5 秒
- 分辨率 704×1280，16GB 显存可以完整装下模型；实测 3 秒片段约 2.5 分钟、5 秒片段约 5 分钟
- 这是草稿档：免费、可无限试。重要镜头可以再用云端 API 出成片

对白镜头的口型同步（LatentSync）在本项目里没有打通，原因和替代方案见 docs/05 第 6 节。"""), wan_graph)

    up_graph = build_upscale(image=EXAMPLE)
    _write("05-高清放大.json", _with_note(api_to_ui(up_graph, info), "05 高清放大（轻量）", """
lanczos 插值放大到 1080×1920。不需要任何模型，秒级完成，适合关键帧。

想要更多细节可以换成 SeedVR2（ComfyUI 模板库里有 `SeedVR2 3B` 的图片 / 视频放大模板），
16GB 显存建议用 3B int8 版本。"""), up_graph)

    if args.install:
        target = Path(args.comfy_dir) / "user" / "default" / "workflows" / "短剧素材工厂"
        target.mkdir(parents=True, exist_ok=True)
        for path in sorted(OUT_UI.glob("*.json")):
            (target / path.name).write_bytes(path.read_bytes())
        print(f"已装进 ComfyUI 工作流侧边栏: {target}")
    print("完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
