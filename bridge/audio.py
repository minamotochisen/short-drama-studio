# -*- coding: utf-8 -*-
"""
量声音：积分响度和真峰值，都用 ffmpeg 自带的 ebur128（ITU-R BS.1770 的算法，各家平台量响度用的就是它）。

    from audio import loudness
    loudness(Path("xxx.wav"))              -> (-25.3, -6.1)   # (LUFS, dBTP)
    loudness(film, start=6.13, end=9.47)   -> 只量这一段
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

SILENT = -60.0  # 数字静音量出来是 -70 LUFS；比这还低的当成没有声音，不去拉增益
VOICE_LUFS = -20.0                # 每句配音先拉到这个响度（LUFS）
FILM_LUFS, FILM_TP = -16.0, -1.5  # 整片对准的积分响度（LUFS）、真峰值上限（dBTP）：短视频平台的常见标准


def loudness(path: Path, start: float | None = None, end: float | None = None) -> tuple[float, float]:
    """（积分响度 LUFS，真峰值 dBTP）。ebur128 的汇总打在日志里，从最后一段 Summary 里捞出来。"""
    span = [*(["-ss", f"{start:.3f}"] if start is not None else []), *(["-to", f"{end:.3f}"] if end is not None else [])]
    result = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *span, "-i", str(path), "-vn", "-af", "ebur128=peak=true",
                             "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    summary = result.stderr.rsplit("Summary:", 1)[-1]
    integrated = re.search(r"I:\s+(-?[\d.]+) LUFS", summary)
    peak = re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary)
    return (float(integrated.group(1)) if integrated else SILENT - 10.0,
            float(peak.group(1)) if peak else -99.0)
