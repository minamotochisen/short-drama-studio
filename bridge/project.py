# -*- coding: utf-8 -*-
"""
项目资产：角色卡、场景卡、项目设置。

目录规范见 docs/02《方法论》第 1、2 节：
    assets/project.json                 风格句、画幅等全局设置
    assets/characters/CHAR_001_<名字>/   card.json + main.png（全身母版）+ portrait.png（正脸特写）
                                        + face_anchor.png + turnaround.png + expr_*.png
    assets/scenes/SCN_001_<名字>/        card.json + empty_plate.png
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

# 资产键 -> (默认文件名, 角色卡里的覆盖字段)
CHAR_FILES = {
    "main": ("main.png", "main_path"),            # 全身正面母版
    "portrait": ("portrait.png", "portrait_path"),  # 正脸特写（锚点和表情库的来源）
    "face": ("face_anchor.png", "face_path"),
    "turn": ("turnaround.png", "turn_path"),
}
SCENE_FILES = {
    "plate": ("empty_plate.png", "plate_path"),
}
DEFAULT_STYLE = "写实风格短剧剧照，电影感，自然皮肤质感，细节清晰"


def data_root() -> Path:
    """assets/ 和 output/ 所在的项目目录。默认就是代码所在的目录；桥接服务可以把项目放到别处
    （config 的 project_root——冒烟测试的沙箱就是这样），它拉起命令行工具时用环境变量 DRAMA_PROJECT_ROOT 告诉它们。"""
    return Path(os.environ.get("DRAMA_PROJECT_ROOT") or Path(__file__).resolve().parents[1]).resolve()


def safe_id(value, default: str) -> str:
    """集号、镜号只认字母、数字、下划线：它们会被拼进文件路径。"""
    value = str(value or default).strip()
    if not re.fullmatch(r"[A-Za-z0-9_]+", value):
        raise ValueError(f"编号只能是字母、数字和下划线（如 EP01、S03），收到的是「{value}」")
    return value


class Project:
    def __init__(self, root):
        self.root = Path(root).resolve()  # 统一成绝对路径，调用方传 "." 也安全
        self.assets = self.root / "assets"
        self._settings = None

    # ------------------------------------------------------------ 全局设置
    @property
    def settings(self) -> dict:
        if self._settings is None:
            path = self.assets / "project.json"
            self._settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return self._settings

    def style_sentence(self) -> str:
        return (self.settings.get("style_sentence") or DEFAULT_STYLE).strip()

    def opt(self, name, default):
        return self.settings.get(name, default)

    # -------------------------------------------------------------- 目录查找
    def _find_dir(self, kind: str, asset_id: str) -> Path | None:
        base = self.assets / kind
        if not base.exists():
            return None
        for child in sorted(base.iterdir()):
            if child.is_dir() and (child.name == asset_id or child.name.startswith(asset_id + "_")):
                return child
        return None

    def char_dir(self, char_id: str) -> Path:
        """角色资产目录。写入前调用，没有就建一个；只查不写用 character() / asset_path()，它们不建目录——
        否则分镜表里一个还没生成的角色，查一次参考图就留下一个空目录。"""
        return self._find_dir("characters", char_id) or self._mkdir("characters", char_id)

    def scene_dir(self, scene_id: str) -> Path:
        return self._find_dir("scenes", scene_id) or self._mkdir("scenes", scene_id)

    def _mkdir(self, kind: str, asset_id: str) -> Path:
        folder = self.assets / kind / asset_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    # ------------------------------------------------------------------ 卡片
    def character(self, char_id: str) -> dict | None:
        found = self._find_dir("characters", char_id)
        return self._card(found) if found else None

    def scene(self, scene_id: str) -> dict | None:
        found = self._find_dir("scenes", scene_id)
        return self._card(found) if found else None

    def all_cards(self, kind: str) -> list[dict]:
        """某一类资产（characters / scenes）的全部卡片，按目录名排序。"""
        base = self.assets / kind
        if not base.exists():
            return []
        return [card for card in (self._card(folder) for folder in sorted(base.iterdir()) if folder.is_dir()) if card]

    @staticmethod
    def _card(folder: Path) -> dict | None:
        path = folder / "card.json"
        if not path.exists():
            return None
        card = json.loads(path.read_text(encoding="utf-8"))
        card["_dir"] = str(folder)
        return card

    def save_card(self, folder: Path, card: dict) -> None:
        clean = {k: v for k, v in card.items() if not k.startswith("_")}
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "card.json").write_text(
            json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")

    # -------------------------------------------------------------- 资产路径
    def asset_path(self, key: str, path_key: str) -> str | None:
        """key 形如 char:CHAR_001:face / scene:SCN_001。返回磁盘路径，不存在返回 None。"""
        parts = key.split(":")
        if parts[0] == "char":
            default_name, override = CHAR_FILES.get(parts[2], (parts[2] + ".png", parts[2] + "_path"))
            folder = self._find_dir("characters", parts[1])
        elif parts[0] == "scene":
            default_name, override = SCENE_FILES["plate"]
            folder = self._find_dir("scenes", parts[1])
        else:
            return None
        if folder is None:  # 这个资产还没有目录：查不到，也不替它建一个空的
            return None
        override = (self._card(folder) or {}).get(override)  # 覆盖路径可以是绝对路径，也可以是相对角色目录的文件名
        candidate = folder / override if override else folder / default_name
        return str(candidate) if candidate.exists() else None

    def expression_path(self, char_id: str, emotion: str) -> Path:
        folder = self._find_dir("characters", char_id) or self.assets / "characters" / char_id
        return folder / f"expr_{emotion}.png"
