# -*- coding: utf-8 -*-
"""
口型同步评测：StableSyncNet（LatentSync 训练时用的「嘴型和声音配不配」判别网络）。

给一段 25fps 的人脸视频和它对应的音频，按 16 帧一个窗口滑动，把「下半张脸的画面」和「同一时间的声音」
各编码成一个向量，算余弦相似度——嘴型和声音对得上就高。再把声音前后错开 1–3 个窗口去比，
最像的应该是没错位的那个，由此得到「AV offset 命中率」和平均偏移。没人看视频也能回答「口型对没对上」。

这一步要在实验环境的 Python 下跑（需要 torch 和 LatentSync 的代码），tools/lipsync.py 会自动调用：

    D:\\ComfyUI_lab\\python_embeded\\python.exe tools/syncnet_eval.py ^
        --wrapper D:\\ComfyUI_lab\\ComfyUI\\custom_nodes\\ComfyUI-LatentSyncWrapper ^
        --video 片段.mp4 --audio 配音.mp3 --output 结果.json

预处理和 LatentSync 训练 SyncNet 时一致（latentsync/data/syncnet_dataset.py）：
脸按三个关键点摆正到 256×256，取下半张（128×256），16 帧叠成 48 个通道；音频 16k、80 维梅尔谱，
每个窗口从视频窗口的起点取 52 帧（梅尔谱每秒 80 帧）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

FRAMES = 16          # 一个窗口几帧
MEL_FRAMES = 52      # 一个窗口几帧梅尔谱（16 帧 ÷ 25fps × 每秒 80 帧，向上取整）
MEL_FPS = 80
SHIFT = 3            # 声音前后最多错开几个窗口


def load_audio_mel(wrapper: Path, audio: Path):
    import soundfile
    from latentsync.utils.audio import melspectrogram
    with tempfile.TemporaryDirectory() as temp:
        wav = Path(temp) / "audio.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", str(wav)], check=True)
        data, _ = soundfile.read(str(wav), dtype="float32")
    return melspectrogram(data)


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 口型同步评测（StableSyncNet）")
    parser.add_argument("--wrapper", required=True, help="ComfyUI-LatentSyncWrapper 目录")
    parser.add_argument("--video", required=True, help="25fps 的人脸视频")
    parser.add_argument("--audio", required=True, help="和视频时间轴对齐的音频")
    parser.add_argument("--output", help="结果写到这个 JSON")
    parser.add_argument("--stride", type=int, default=1, help="窗口滑动步长（帧），默认 1")
    args = parser.parse_args()

    wrapper, video, audio = Path(args.wrapper).resolve(), Path(args.video).resolve(), Path(args.audio).resolve()
    sys.path.insert(0, str(wrapper))
    os.chdir(wrapper)  # ImageProcessor 按相对路径 latentsync/utils/mask.png 找遮罩，工作目录必须是插件目录
    import numpy as np
    import torch
    from einops import rearrange
    from omegaconf import OmegaConf
    from latentsync.models.stable_syncnet import StableSyncNet
    from latentsync.utils.image_processor import VideoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = OmegaConf.load(wrapper / "configs" / "syncnet" / "syncnet_16_pixel_attn.yaml")
    net = StableSyncNet(OmegaConf.to_container(config.model))
    state = torch.load(wrapper / "checkpoints" / "stable_syncnet.pt", map_location="cpu", weights_only=True)
    state = state.get("state_dict", state) if isinstance(state, dict) else state
    net.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    net = net.to(device=device, dtype=torch.float16).eval()

    faces = VideoProcessor(256, device).affine_transform_video(str(video))  # (帧数, 256, 256, 3)
    mel = load_audio_mel(wrapper, audio)  # (80, 梅尔帧数)
    total = len(faces)
    if total < FRAMES or mel.shape[1] < MEL_FRAMES:
        raise SystemExit(f"视频或音频太短：视频 {total} 帧，音频梅尔谱 {mel.shape[1]} 帧")

    starts = list(range(0, total - FRAMES + 1, args.stride))
    starts = [t for t in starts if int(MEL_FPS * t / 25) + MEL_FRAMES <= mel.shape[1]]
    pixels = torch.from_numpy(faces).float() / 255.0
    pixels = (pixels - 0.5) / 0.5
    mel_t = torch.from_numpy(np.asarray(mel))
    vision, audio_embeds = [], []
    with torch.no_grad():
        for index in range(0, len(starts), 32):
            batch = starts[index:index + 32]
            clips = torch.stack([rearrange(pixels[t:t + FRAMES], "f h w c -> (f c) h w") for t in batch])
            clips = clips[:, :, clips.shape[2] // 2:, :]  # 只要下半张脸
            windows = torch.stack([mel_t[:, int(MEL_FPS * t / 25): int(MEL_FPS * t / 25) + MEL_FRAMES] for t in batch])
            v, a = net(clips.to(device=device, dtype=torch.float16), windows.unsqueeze(1).to(device=device, dtype=torch.float16))
            vision.append(v.float().cpu())
            audio_embeds.append(a.float().cpu())
    vision, audio_embeds = torch.cat(vision), torch.cat(audio_embeds)

    def similarity(offset: int):
        """每个窗口的画面向量和「错开 offset 个窗口」的声音向量的余弦相似度。"""
        return [float(torch.dot(vision[i], audio_embeds[i + offset])) for i in range(len(starts))
                if 0 <= i + offset < len(starts)]

    aligned = similarity(0)
    shifted = [value for offset in (-SHIFT, -2, -1, 1, 2, SHIFT) for value in similarity(offset)]
    # 只在所有错位都有定义的窗口上判定：哪个错位最像，是不是 0
    hits, offsets = 0, []
    for i in range(SHIFT, len(starts) - SHIFT):
        scores = {offset: float(torch.dot(vision[i], audio_embeds[i + offset])) for offset in range(-SHIFT, SHIFT + 1)}
        best = max(scores, key=scores.get)
        offsets.append(best)
        hits += best == 0
    result = {
        "video": video.name, "audio": audio.name, "frames": total, "fps": 25,
        "windows": len(aligned),
        "sync_similarity": round(sum(aligned) / len(aligned), 4),
        # 作者评测 SyncNet 时用的判据：相似度大于 0.5 算「配对」（eval/eval_syncnet_acc.py）
        "synced_fraction": round(sum(value > 0.5 for value in aligned) / len(aligned), 3),
        "av_offset_accuracy": round(hits / len(offsets), 3) if offsets else None,
        "mean_abs_offset": round(sum(abs(o) for o in offsets) / len(offsets), 2) if offsets else None,
        "offsets": offsets,
        "shifted_similarity": round(sum(shifted) / max(1, len(shifted)), 4),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "offsets"}, ensure_ascii=False))
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
