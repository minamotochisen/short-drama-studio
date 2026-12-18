# -*- coding: utf-8 -*-
"""
给实验环境里的 ComfyUI-LatentSyncWrapper 打补丁。只改实验环境（D:\\ComfyUI_lab）里的副本，主环境不碰。

    python tools/lab/patch_wrapper.py [插件目录]

这个插件是 2024 年写的，对着当时的 torch / torchvision / transformers / librosa，放到 2025 年底的
便携版 ComfyUI（torch 2.13、torchvision 0.28、transformers 5.x、librosa 1.x）上，每一处都坏在没有声音的地方：
函数被删掉了、调用签名变了、联网下载卡住。逐条修（每一条都是这次实际踩到的）：
  audio.py            librosa.core.load 和 librosa.output.write_wav 没了；配置文件按相对路径找，换成按本文件位置找
  util.py             临时目录写的是 "temp"，会落到启动 ComfyUI 时的当前目录
  nodes.py            torchaudio.save 要 torchcodec（Windows 装不上）→ soundfile；torchvision 的读写视频函数被删
                      → imageio 写、OpenCV 读；运行时 pip 装 pytorch_lightning 会连带改 torch 版本 → 不装
                      （只有训练脚本用）；联网下载加 5 秒超时，这个网络不通 huggingface.co
  scripts/inference.py  whisper 读本地权重；DeepCache 默认关掉（省显存的事靠下面的解码补丁解决，少一个变量）
  lipsync_pipeline.py 16GB 显存：原版每个片段「采样完立刻解码」，UNet 和 VAE 交替申请显存，碎片越积越多，
                      第二个片段起显存占到 15.9GB，掉进系统共享内存卡住不动。改成全部采样完再统一解码
  affine_transform.py 上面那条把解码结果挪到了内存，贴回时要把脸显式放回显卡
补丁按文本定位，找不到或找到多处会直接报错停下（上游改了代码就得重新核对），重复执行是安全的。
"""
from __future__ import annotations

import sys
from pathlib import Path


def patch(path: Path, pairs: list[tuple[str, str]], root: Path) -> None:
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8")
    changed = 0
    for old, new in pairs:
        old = old.replace("\n", newline)
        new = new.replace("\n", newline)
        if new in text:
            continue  # 已经打过
        if text.count(old) != 1:
            raise SystemExit(f"补丁定位失败（找到 {text.count(old)} 处）: {path.name}: {old[:70]!r}\n"
                             f"上游代码可能变了，对照 {Path(__file__).name} 重新核对这一条")
        text = text.replace(old, new)
        changed += 1
    if changed:
        path.write_bytes(text.encode("utf-8"))
    print(f"{'打了' if changed else '无变化'}  {path.relative_to(root)}  ({changed} 处)")

WRITE_OLD = """            frames_cpu = frames.cpu()
            try:
                import torchvision.io as io
                io.write_video(temp_video_path, frames_cpu, fps=25, video_codec='h264')
            except TypeError as e:
                # Check if the error is specifically about macro_block_size
                if "macro_block_size" in str(e):
                    import imageio
                    # Use imageio with macro_block_size parameter
                    imageio.mimsave(temp_video_path, frames_cpu.numpy(), fps=25, codec='h264', macro_block_size=1)
                else:
                    # Fall back to original PyAV code for other TypeError issues
                    import av
                    container = av.open(temp_video_path, mode='w')
                    stream = container.add_stream('h264', rate=25)
                    stream.width = frames_cpu.shape[2]
                    stream.height = frames_cpu.shape[1]

                    for frame in frames_cpu:
                        frame = av.VideoFrame.from_ndarray(frame.numpy(), format='rgb24')
                        packet = stream.encode(frame)
                        container.mux(packet)

                    packet = stream.encode(None)
                    container.mux(packet)
                    container.close()
"""
WRITE_NEW = """            frames_cpu = frames.cpu()
            import imageio
            imageio.mimsave(temp_video_path, frames_cpu.numpy(), fps=25, codec='libx264', quality=None,
                            output_params=['-crf', '14', '-pix_fmt', 'yuv420p'], macro_block_size=1)
"""
READ_OLD = """            processed_frames = io.read_video(output_video_path, pts_unit='sec')[0]
            processed_frames = processed_frames.float() / 255.0
"""
READ_NEW = """            import cv2
            _cap = cv2.VideoCapture(output_video_path)
            _frames = []
            while True:
                _ok, _frame = _cap.read()
                if not _ok:
                    break
                _frames.append(cv2.cvtColor(_frame, cv2.COLOR_BGR2RGB))
            _cap.release()
            processed_frames = torch.from_numpy(np.stack(_frames)).float() / 255.0
"""
LOOP_OLD = """            # Recover the pixel values
            decoded_latents = self.decode_latents(latents)
            decoded_latents = self.paste_surrounding_pixels_back(
                decoded_latents, ref_pixel_values, 1 - masks, device, weight_dtype
            )
            synced_video_frames.append(decoded_latents)

        synced_video_frames = self.restore_video(torch.cat(synced_video_frames), video_frames, boxes, affine_matrices)
"""
LOOP_NEW = """            latents_chunks.append((latents, ref_pixel_values, masks))
            torch.cuda.empty_cache()

        for latents, ref_pixel_values, masks in tqdm.tqdm(latents_chunks, desc="Decoding..."):
            # Recover the pixel values
            decoded_latents = self.decode_latents(latents)
            decoded_latents = self.paste_surrounding_pixels_back(
                decoded_latents, ref_pixel_values, 1 - masks, device, weight_dtype
            )
            synced_video_frames.append(decoded_latents.cpu())
            del decoded_latents
            torch.cuda.empty_cache()

        synced_video_frames = self.restore_video(torch.cat(synced_video_frames), video_frames, boxes, affine_matrices)
"""


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "D:/ComfyUI_lab/ComfyUI/custom_nodes/ComfyUI-LatentSyncWrapper")
    if not (root / "nodes.py").exists():
        raise SystemExit(f"找不到插件目录: {root}")
    lat = root / "latentsync"

    patch(lat / "utils" / "audio.py", [
        ("import librosa\nimport librosa.filters\n",
         "import os\nimport librosa\nimport librosa.filters\nimport soundfile\n"),
        ('audio_config_path = "configs/audio.yaml"',
         'audio_config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "audio.yaml")'),
        ("return librosa.core.load(path, sr=sr)[0]", "return librosa.load(path, sr=sr)[0]"),
        ("librosa.output.write_wav(path, wav, sr=sr)", "soundfile.write(path, wav, sr)"),
    ], root)
    patch(lat / "utils" / "util.py", [
        ("import shutil\nimport subprocess\n", "import shutil\nimport tempfile\nimport subprocess\n"),
        ('        temp_dir = "temp"\n',
         '        temp_dir = os.path.join(tempfile.gettempdir(), "latentsync_wrapper")\n'),
    ], root)
    patch(root / "nodes.py", [
        ("    response = requests.get(url, stream=True)\n",
         "    response = requests.get(url, stream=True, timeout=5)  # 离线环境：不通就马上放弃\n"),
        ("        'omegaconf',\n        'pytorch_lightning',\n",
         "        'omegaconf',\n        # pytorch_lightning 只有训练脚本用到；装它会连带改动 torch 版本，推理不需要\n"),
        ("            torchaudio.save(audio_path, waveform_cpu, sample_rate)\n",
         "            _wav = waveform_cpu.numpy()\n"
         "            import soundfile as _sf\n"
         "            _sf.write(audio_path, _wav if _wav.ndim == 1 else _wav.T, sample_rate)\n"),
        ("import torchaudio\nimport uuid\n", "import torchaudio\nimport uuid\nimport numpy as np\n"),
        (WRITE_OLD, WRITE_NEW),
        (READ_OLD, READ_NEW),
    ], root)
    patch(root / "scripts" / "inference.py", [
        ("    audio_encoder = Audio2Feature(\n        model_path=whisper_model_name,\n",
         "    audio_encoder = Audio2Feature(\n"
         "        model_path=(args.whisper_ckpt_path if os.path.exists(args.whisper_ckpt_path) else whisper_model_name),\n"),
        ("    helper.enable()\n",
         "    if os.environ.get(\"LATENTSYNC_DEEPCACHE\", \"0\") == \"1\":\n        helper.enable()\n"),
    ], root)
    patch(lat / "pipelines" / "lipsync_pipeline.py", [
        ("        synced_video_frames = []\n", "        synced_video_frames = []\n        latents_chunks = []\n"),
        (LOOP_OLD, LOOP_NEW),
    ], root)
    patch(lat / "utils" / "affine_transform.py", [
        ("        face = face.to(dtype=self.dtype).unsqueeze(0)\n",
         "        face = face.to(device=self.device, dtype=self.dtype).unsqueeze(0)\n"),
    ], root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
