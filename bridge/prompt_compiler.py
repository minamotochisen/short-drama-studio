# -*- coding: utf-8 -*-
"""
提示词编译器：《02-方法论-一致性流水线》的直接实现。

输入是分镜表里的一镜（dict）和项目资产（角色卡、场景卡），输出是：
  1. 参考图排位（哪张图放 image1/2/3）
  2. 关键帧提示词（四层模板：身份层固定 / 镜头层可变 / 场景层可变 / 风格层固定）
  3. 视频提示词（只写运动）

本地批量和扣子两种模式都走这里，保证行为一致。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- 常量

CLOSE_SIZES = {"近景", "特写", "大特写"}
MID_SIZES = {"全景", "中景", "中近景"}
FAR_SIZES = {"远景", "大远景"}
SPEAKING = {"DIALOGUE"}

DEFAULT_STYLE = "写实风格短剧剧照，电影感，自然皮肤质感，细节清晰"
# 语速按每秒 5 个字估：3–5 秒的镜头最多容纳的字数由时长决定
CHARS_PER_SECOND = 5

# 道具特写：写了道具却没写它搁在哪、被谁拿着，模型就让道具悬空（实测：一沓维修单钉在一根食指上）
LOOSE_PROPS = re.compile(r"纸|单|照片|信|票据|收据|手机|钥匙|扳手|工具|杯")
PROP_SUPPORT = re.compile(r"桌|台面|工作台|地面|地上|腿上|膝盖|胸口|手里|手中|握|拿|捧|托|扶|夹着"
                          r"|平铺|平放|铺在|放在|搁|压在|按在|贴在|靠着")

# 室内场景写了「外面在下雨」，模型会把雨丝画进屋里（实测：车间里灯前面、工具墙前面都在下雨）
INDOOR = re.compile(r"车间|室内|房间|屋里|客厅|卧室|厨房|办公室|休息区|厂房|车库|仓库|店铺|餐厅|大堂|教室")
OUTDOOR_WEATHER = re.compile(r"雨|雪|雷|冰雹|台风")

# 禁区 → 否定句。角色卡里没预写否定句时用这张表兜底。
COMMON_NEGATIVE = {
    "眼镜": "不戴眼镜", "墨镜": "不戴墨镜", "帽子": "不戴帽子",
    "胡子": "没有胡子", "胡须": "没有胡子", "络腮胡": "没有胡子",
    "换发型": "发型保持不变", "长发": "不留长发",
    "浓妆": "不化浓妆", "纹身": "没有纹身", "耳环": "不戴耳环", "项链": "不戴项链",
}

EXPRESSIONS = ["开心", "愤怒", "悲伤", "惊讶"]
EXPRESSION_HINTS = {
    "开心": "自然的微笑，眼睛微微弯起",
    "愤怒": "眉头紧皱，嘴唇抿紧，眼神凌厉",
    "悲伤": "眉眼低垂，眼神湿润，嘴角微微下压",
    "惊讶": "眉毛上扬，眼睛睁大，嘴唇微张",
}

REF_LABEL_FACE = "{name}的正脸定妆照"
REF_LABEL_TURN = "{name}的全身三视图"

# 景别要翻译成「画面里能看到什么」。只写「近景」「特写」时模型经常给出中景或全身，
# 脸太小既不好看，人脸质检也没法比对。
FRAMING_TEXT = {
    "大特写": "只拍到脸部的一小部分，画面被面部填满",
    "特写": "面部特写，画面里只有头部和肩膀，脸占画面高度的一半以上",
    "近景": "胸部以上的近景，头顶靠近画面上缘",
    "中近景": "腰部以上的中近景",
    "中景": "膝盖以上的中景",
    "全景": "人物全身入镜，从头到脚都看得见，脚下留一小块地面",
    "远景": "人物在画面里很小，环境占大部分",
    "大远景": "人物只是远处的小剪影，环境占满画面",
}
NO_FACE_FRAMING = "只拍到手和道具，画面里不出现任何人的头部"


# ---------------------------------------------------------------- 数据结构

@dataclass
class RefSlot:
    """一个参考图位。key 形如 char:CHAR_001:face / char:CHAR_001:turn / scene:SCN_001"""
    key: str
    path: str
    label: str


@dataclass
class ShotPlan:
    shot_id: str
    slots: list[RefSlot] = field(default_factory=list)
    prompt: str = ""
    video_prompt: str = ""
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 小工具

def _clean(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def outfit_sentence(card: dict, outfit_id: str | None, upper_only: bool = False) -> str:
    """套装句。upper_only 只保留上衣：近景 / 特写里写了裤子和鞋，模型为了画出它们就会给全身。"""
    outfits = card.get("outfits") or []
    if isinstance(outfits, dict):  # 允许 {"OUT_A": "描述"} 的简写
        text = _clean(outfits.get(outfit_id) or next(iter(outfits.values()), ""))
    else:
        text = ""
        for item in outfits:
            if item.get("id") == outfit_id or not outfit_id:
                text = _clean(item.get("desc") or item.get("description") or item.get("text") or "")
                break
    if upper_only and text:
        tops = [part for part in re.split(r"[，,]", text) if not re.search(r"裤|鞋|靴|袜", part)]
        text = "，".join(tops) or text
    return text


def negative_sentence(card: dict) -> str:
    """优先用角色卡预写的否定句，否则把禁区逐条翻译成否定句。"""
    if card.get("negative_sentence"):
        return _clean(card["negative_sentence"])
    parts = []
    for item in card.get("forbidden") or []:
        parts.append(COMMON_NEGATIVE.get(item, f"不出现{item}"))
    return "，".join(parts)


def mouth_constraint(line_type: str) -> str:
    """整镜层面的口型约束（视频提示词用）。"""
    if line_type in SPEAKING:
        return "说话者口型与台词同步"
    return "嘴唇闭合，不说话"


def identity_block(card: dict, ref_no: int | None, outfit_id: str | None, hands_only: bool = False,
                   upper_only: bool = False) -> str:
    """身份层。有参考图：指向参考图 + 套装固定句，不描写五官。
    没有参考图（纯文生图）：只能把五官写全，一致性没有保障，仅作兜底。
    hands_only：无人脸镜头，只交代衣袖的服装。upper_only：近景 / 特写，套装句只写上衣。"""
    outfit = outfit_sentence(card, outfit_id, upper_only)
    if hands_only:
        inside = f"只出现手和衣袖，服装是{outfit}" if outfit else "只出现手和衣袖"
    elif ref_no:
        inside = f"与图{ref_no}是同一个人"
    else:
        features = "，".join(card.get("key_features") or [])
        inside = "，".join(p for p in (
            f"{card.get('age_range', '25岁左右')}{card.get('gender', '')}",
            _clean(card.get("hair")), features) if p)
    if outfit and not hands_only:
        inside += f"，{outfit}"
    return f"{card.get('name', '角色')}（{inside}）"


# ---------------------------------------------------------------- 分镜表校验

def lint_shot(shot: dict) -> list[str]:
    """硬规则检查。返回警告列表（不阻断，交给调用方决定）。"""
    warnings = []
    size = _clean(shot.get("shot_size"))
    action = _clean(shot.get("action"))
    if size and size not in CLOSE_SIZES | MID_SIZES | FAR_SIZES:
        warnings.append(f"未登记的景别「{size}」")
    line_type = _clean(shot.get("line_type") or "NONE")
    line = _clean(shot.get("line_text"))
    duration = shot.get("duration_sec") or 4
    speaker = _clean(shot.get("speaker"))
    ids = [c.get("id") for c in (shot.get("characters") or []) if c.get("id")]
    if speaker and speaker not in ids and line_type != "OFFSCREEN":  # 画外对白的说话人本来就不在画面里
        warnings.append(f"speaker「{speaker}」不在本镜出镜角色里")
    if line and line_type in SPEAKING:
        limit = CHARS_PER_SECOND * float(duration)
        if len(line) > limit:
            warnings.append(f"台词 {len(line)} 字超过 {duration} 秒可念完的 {limit:.0f} 字，建议拆镜")
    if line_type not in SPEAKING and line:
        # 旁白镜：分镜表里的动作描述不能带说话动词
        speaking_verbs = ("说", "讲", "喊", "问", "回答", "念", "开口", "道")
        if any(v in action for v in speaking_verbs):
            warnings.append("旁白镜的动作描述里有说话类动词，已按「嘴唇闭合」处理")
    if shot.get("no_face") and line_type in SPEAKING:
        warnings.append("无人脸镜头配了画面内对白：说话的人不在画面里，建议 line_type 改成 VOICEOVER")
    if shot.get("lipsync"):
        # 对口型（LatentSync）要把脸裁出来放大重画嘴部：脸太小、太偏都不行，所以只适合近景 / 特写、一个人说话
        if line_type not in SPEAKING:
            warnings.append("标了 lipsync 的镜头得是 DIALOGUE 对白镜，否则没有配音可对")
        if line_type in SPEAKING and size and size not in CLOSE_SIZES:
            warnings.append(f"对口型的镜头脸要够大，{size} 建议改成近景或特写")
        if len(ids) > 1:
            warnings.append("对口型的镜头建议画面里只有说话的人：LatentSync 只处理最大的一张脸")
    if line_type == "OFFSCREEN":
        # 画外对白：说话的人不在画面里，用说话角色的音色，画面里的人全部闭口
        if speaker and speaker in ids:
            warnings.append("画外对白的说话人出现在画面里，口型会对不上：把 speaker 从 characters 里拿掉，或改回 DIALOGUE")
        if line and not speaker:
            warnings.append("画外对白要填 speaker，配音才知道用谁的音色")
    if (shot.get("no_face") and not shot.get("keyframe_prompt")
            and LOOSE_PROPS.search(action) and not PROP_SUPPORT.search(action)):
        warnings.append("道具特写没写道具搁在哪、被谁拿着，模型会让它悬空："
                        "写成「平铺在旧木桌上」或「另一只手托着」")
    return warnings


# ---------------------------------------------------------------- 参考图排位

def ref_label(project, key: str) -> str:
    """给资产键配一句说明。char:CHAR_001:face / char:CHAR_001:turn / scene:SCN_001。"""
    parts = key.split(":")
    if parts[0] == "char":
        card = project.character(parts[1]) or {}
        return (REF_LABEL_FACE if parts[2] == "face" else REF_LABEL_TURN).format(name=card.get("name", parts[1]))
    scene = project.scene(parts[1]) or {}
    return f"{scene.get('name', parts[1])}的空景"


def plan_refs(shot: dict, project) -> list[RefSlot]:
    """按景别与台词类型决定参考图及顺序（最重要的放最前）。最多 3 张。

    分镜表里可以写 "refs": ["char:CHAR_001:face"] 手动指定，用来调试或处理特殊情况。"""
    explicit = shot.get("refs")
    if explicit:
        slots = []
        for key in explicit[:3]:
            path_key = "plate_path" if key.startswith("scene:") else key.split(":")[2] + "_path"
            if path := project.asset_path(key, path_key):
                slots.append(RefSlot(key=key, path=path, label=ref_label(project, key)))
        return slots

    size = _clean(shot.get("shot_size"))
    line_type = _clean(shot.get("line_type") or "NONE")
    chars = [c for c in (shot.get("characters") or []) if c.get("id")]
    slots: list[RefSlot] = []
    used: set[str] = set()

    def add(key: str, path_key: str, label: str):
        if len(slots) >= 3 or key in used:
            return
        path = project.asset_path(key, path_key)
        if not path:
            return
        used.add(key)
        slots.append(RefSlot(key=key, path=path, label=label))

    scene_id = shot.get("scene_id")

    def add_scene():
        if scene_id:
            scene = project.scene(scene_id) or {}
            add(f"scene:{scene_id}", "plate_path", f"{scene.get('name', scene_id)}的空景")

    no_face = bool(shot.get("no_face"))  # 手部 / 道具特写：给了人物参考图，模型就想把人画进画面
    if no_face:
        add_scene()
        return slots

    close = size in CLOSE_SIZES or line_type in SPEAKING
    if len(chars) > 1:
        primary, secondary = "face", None   # 双人同框：两张正脸占前两位，场景第三
    elif close:
        primary, secondary = "face", None   # 近景 / 特写：不挂三视图，否则模型照着它出全身
    else:
        primary, secondary = "turn", "face"

    def add_for(char: dict, which: str | None):
        if not which:
            return
        card = project.character(char["id"]) or {}
        name = card.get("name", char["id"])
        label = REF_LABEL_FACE if which == "face" else REF_LABEL_TURN
        add(f"char:{char['id']}:{which}", f"{which}_path", label.format(name=name))

    for char in chars:                       # 第一轮：每个角色最关键的那张参考图
        add_for(char, primary)
    if len(chars) > 1:                       # 双人同框：两个角色的正脸占前两位，场景第三
        add_scene()
    for char in chars:                       # 第二轮：另一张角色参考图（近景 / 特写、双人同框没有这一轮）
        add_for(char, secondary)
    if len(chars) <= 1:
        add_scene()
    return slots


def no_face_rule(count: int) -> str:
    """无人脸镜头的画面约束。只有一个角色时不限手数（可能本来就是双手捧着东西）；
    两个角色以上必须写死「一共几只手」——实测写「两只手同时伸向纸」，模型仍然给其中一人画了两只手。"""
    if count < 2:
        return "画面中只有手和道具，不出现人物的脸和头部"
    number = {2: "两", 3: "三", 4: "四"}.get(count, str(count))
    return (f"画面中一共只有{number}只手，每个角色只出一只手；画面其余部分只有道具和背景，没有别的手，"
            "不出现人物的脸、头部和身体")


def hand_map(chars: list) -> str:
    """双人手部特写的【人物】：直接说明画面上哪一只手是谁的。characters 的顺序 = 画面从左到右。

    写成「某人只出现一只手和衣袖」不管用：实测模型给其中一人画了两只手，补上「一共两只手」之后还是三只。
    换成「左侧的手是谁的、右侧的手是谁的」，再加上只描述袖口，一次出对。"""
    sides = ("左侧", "右侧")
    parts = []
    for index, (card, _, outfit) in enumerate(chars):
        sleeve = outfit_sentence(card, outfit, upper_only=True)
        detail = "，".join(p for p in (f"{card.get('gender', '')}性的手", f"{sleeve}的袖口" if sleeve else "") if p)
        where = f"画面{sides[index]}" if index < 2 else "画面"
        parts.append(f"{where}的手是{card.get('name', '角色')}的手（{detail}）")
    return "，".join(parts)


# ---------------------------------------------------------------- 提示词

def compile_keyframe_prompt(shot: dict, project, slots: list[RefSlot]) -> str:
    style = project.style_sentence()
    ref_parts = [f"图{i + 1}是{slot.label}" for i, slot in enumerate(slots)]
    chars = []
    names = {}
    for char in shot.get("characters") or []:
        card = project.character(char["id"]) or {}
        names[char["id"]] = card.get("name", char["id"])
        ref_no = next((i + 1 for i, s in enumerate(slots)
                       if s.key.startswith(f"char:{char['id']}:")), None)
        chars.append((card, ref_no, char.get("outfit")))

    no_face = bool(shot.get("no_face"))
    size = _clean(shot.get("shot_size")) or "中景"
    tight = size in CLOSE_SIZES and len(chars) == 1 and not no_face  # 单人近景 / 特写
    if no_face and len(chars) > 1:
        subjects = hand_map(chars)
    else:
        subjects = "、".join(identity_block(card, n, outfit, hands_only=no_face, upper_only=tight)
                             for card, n, outfit in chars)
    action = _clean(shot.get("action")).rstrip("。！？!?")
    emotion = _clean(shot.get("emotion"))

    angle = _clean(shot.get("angle")) or "平视"
    position = _clean(shot.get("position"))
    if no_face:
        camera, framing = f"{size}，{NO_FACE_FRAMING}", position or "主体位于画面中央"
    else:
        camera = f"{size}：{FRAMING_TEXT[size]}" if size in FRAMING_TEXT else size
        framing = position or "人物位于画面中央"
    emotion_part = f"，气氛{emotion}" if (emotion and no_face) else (f"，神情{emotion}" if emotion else "")

    scene = project.scene(shot.get("scene_id")) if shot.get("scene_id") else None
    scene_name = _clean((scene or {}).get("name")) or _clean(shot.get("scene")) or "室内"
    time_weather = _clean((scene or {}).get("time_weather")) or _clean(shot.get("time_weather"))
    light = _clean(shot.get("light")) or _clean((scene or {}).get("light"))
    env_parts = [scene_name]
    if time_weather:
        env_parts.append(time_weather)
    if light:
        env_parts.append(light)

    # 禁区按角色分开写，避免「不戴眼镜」到底约束谁产生歧义
    forbidden = [f"{card.get('name', '角色')}：{negative_sentence(card)}"
                 for card, _, _ in chars if negative_sentence(card)]
    constraints = forbidden + [
        no_face_rule(len(chars)) if no_face else mouth_constraints(shot, names),
    ]
    if weather_outside(scene):
        constraints.append("这是室内，雨雪只在门窗之外，画面里没有雨丝和雪花")
    constraints.append("画面干净，不出现文字、水印、字幕、logo")

    lines = []
    if ref_parts:
        lines.append(f"【参考】{'，'.join(ref_parts)}。")
    if subjects:
        lines.append(f"【人物】{subjects}。")
    lines.append(f"【画面】竖屏短剧画面：{action}{emotion_part}。")
    lines.append(f"【镜头】{camera}，{angle}，{framing}。")
    lines.append(f"【环境】{'，'.join(env_parts)}。")
    lines.append(f"【风格】{style}。")
    lines.append(f"【约束】{'；'.join(constraints)}。")
    return "\n".join(lines)


def mouth_constraints(shot: dict, names: dict) -> str:
    """按角色写口型。names 是 {角色ID: 名字}。
    对白镜只有 speaker 张嘴，其余在场角色闭口；旁白 / 无台词全员闭口。"""
    if not names:
        return "所有人物嘴唇闭合，不说话"
    line_type = _clean(shot.get("line_type") or "NONE")
    if line_type not in SPEAKING:
        return "，".join(f"{name}嘴唇闭合，不说话" for name in names.values())
    if shot.get("lipsync"):
        # 口型交给后期：LatentSync 按配音重画嘴部。关键帧里嘴闭合，留给它的工作面最干净
        return "，".join(f"{name}嘴唇自然闭合" for name in names.values())
    speaker = _clean(shot.get("speaker")) or next(iter(names), None)
    return "，".join(
        f"{name}正在说话，口型自然张开" if char_id == speaker else f"{name}嘴唇闭合，不说话"
        for char_id, name in names.items())


def compile_video_prompt(shot: dict) -> str:
    """图生视频只写运动：运镜 + 动作的进行时描述。非对白镜、以及交给后期对口型的对白镜，都要补「闭口」约束。"""
    camera = _clean(shot.get("camera_move")) or "固定机位"
    action = _clean(shot.get("motion")) or _clean(shot.get("action")) or "人物轻微自然动作"
    line_type = _clean(shot.get("line_type") or "NONE")
    parts = [camera, action]
    if (line_type not in SPEAKING or shot.get("lipsync")) and not shot.get("no_face"):
        parts.append("嘴唇闭合，不说话")
    parts.append("人物外貌、服装与首帧保持一致")
    return "。".join(parts) + "。"


def plan_shot(shot: dict, project) -> ShotPlan:
    warnings = lint_shot(shot)
    slots = plan_refs(shot, project)
    if not slots:
        warnings.append("没有任何可用参考图，这一镜将纯文生图（一致性无保障）")
    return ShotPlan(
        shot_id=_clean(shot.get("shot_id") or "S00"),
        slots=slots,
        prompt=compile_keyframe_prompt(shot, project, slots),
        video_prompt=compile_video_prompt(shot),
        warnings=warnings,
    )


# ---------------------------------------------------------------- 定妆阶段

def compile_main_prompt(card: dict, project) -> str:
    """角色主图（全身母版）：此时还没有参考图，身份层需要完整写出。

    实测这个模型把「定妆主图」默认理解成全身照（写「胸部以上」也照样出全身），
    所以直接按全身正面写。这张图同时充当三视图里的正面。
    正脸锚点不从这里裁（脸只有一百多像素，放大后发虚），而是由 compile_portrait_prompt 推一张特写。
    两个实测出来的坑，都写在这里提醒后来者：
      - 提示词里不要写具体焦距（50mm、85mm）：模型会把它画成取景器界面上的数字
      - 不要写「定妆照」：网上流传的定妆照常带写演员名的角标，模型会照样画一个角标出来"""
    features = "，".join(card.get("key_features") or [])
    parts = [
        f"一位{card.get('age_range', '25岁左右')}的{card.get('gender', '女性')}",
        _clean(card.get("hair")),
        f"体型：{card.get('body', '匀称')}",
    ]
    if features:
        parts.append(f"面部特征：{features}")
    parts.append(f"穿着：{outfit_sentence(card, None)}")
    text = (
        "【画面】生成一张角色全身参考照。" + "，".join(p for p in parts if p)
        + "。全身照，正面站姿，面向镜头，人物从头顶到鞋尖完整出现在画面里，"
          "脚下能看到一小块地面，双臂自然下垂，表情平静。\n"
        "【镜头】竖幅全身人像，平视，人物位于画面正中，占画面高度的九成左右。\n"
        "【环境】摄影棚，中性浅灰无缝背景，柔和均匀的平光，没有硬阴影。\n"
        "【风格】写实人像摄影，自然皮肤纹理，细节清晰。\n"
        "【约束】不戴墨镜，不化妆感过重，没有夸张表情，不出现文字、水印、logo。"
    )
    neg = negative_sentence(card)
    if neg:
        text = text.replace("【约束】", f"【约束】{neg}；")
    return text


def compile_portrait_prompt(card: dict) -> str:
    """正脸特写：由全身主图推出同一人物的胸上正面照。正脸锚点从这张图裁，脸要大、要正、要清晰。"""
    return (
        f"【参考】图1是{card.get('name', '角色')}的全身定妆照。\n"
        "【画面】生成图1中同一个人的胸部以上正面特写：面向镜头，目光平视，表情平静，"
        "脸位于画面上半部正中、约占画面高度的一半，五官清晰锐利。\n"
        "【镜头】人像镜头，竖幅构图，平视。\n"
        "【环境】中性浅灰纯色背景，柔和均匀的平光，没有硬阴影。\n"
        "【约束】与图1是同一个人，五官、发型、肤色完全一致，服装与图1相同；"
        "写实人像摄影，自然皮肤纹理；不出现文字、水印。"
    )


VIEW_TEXT = {
    "side": "全身 90 度侧面站姿：身体朝向画面右侧，自然站立，双臂自然下垂，从头到脚完整入镜，表情平静",
}


def weather_outside(scene: dict | None) -> bool:
    """室内场景，但天气写的是雨雪：模型会把雨雪画进屋里，提示词里要显式排除。"""
    if not scene:
        return False
    where = _clean(scene.get("location")) + _clean(scene.get("name"))
    return bool(INDOOR.search(where) and OUTDOOR_WEATHER.search(_clean(scene.get("time_weather"))))


def compile_scene_prompt(scene: dict, project) -> str:
    """场景空镜：只有环境，没有任何人物。作为分镜的第三张参考图，用来锚定环境。"""
    constraint = "画面中不出现人物、动物、文字、水印、字幕、logo"
    if weather_outside(scene):
        constraint += "；这是室内，雨雪只出现在门窗之外，画面里没有雨丝和雪花，室内地面干燥"
    return (
        f"【画面】生成一张短剧空镜头，画面中没有任何人物：{_clean(scene.get('location'))}，"
        f"{_clean(scene.get('time_weather'))}。\n"
        "【镜头】竖屏构图，平视，广角镜头，景深自然，像剧组实拍的场景空镜。\n"
        f"【环境】{_clean(scene.get('light'))}。\n"
        f"【风格】{project.style_sentence()}。\n"
        f"【约束】{constraint}。"
    )


def compile_view_prompt(card: dict, view: str) -> str:
    """由全身主图生成另一个全身视角。定妆卡 = 主图（正面）+ 这张侧面横向拼接。"""
    return (
        f"【参考】图1是{card.get('name', '角色')}的全身定妆照。\n"
        f"【画面】生成同一角色的{VIEW_TEXT.get(view, VIEW_TEXT['side'])}。\n"
        "【约束】与图1是同一个人，五官、发型、服装完全一致；中性浅灰纯色背景，柔和均匀的平光；"
        "写实人像摄影；不出现文字、水印。"
    )


def compile_expression_prompt(card: dict, emotion: str) -> str:
    hint = EXPRESSION_HINTS.get(emotion, emotion)
    return (
        f"【参考】图1是{card.get('name', '角色')}的正脸特写。\n"
        f"【画面】保持图1人物的五官、发型、服装、姿态、背景和光线完全不变，只把表情改为{emotion}：{hint}。\n"
        "【约束】这是同一个人的表情参考图；写实人像摄影；不出现文字、水印。"
    )
