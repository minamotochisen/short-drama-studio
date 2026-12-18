# -*- coding: utf-8 -*-
r"""机器听觉验收：没有人耳的时候，用「量波形 + 两个听觉模型」替自己听一遍成片。

    D:\ComfyUI_lab\python_embeded\python.exe -I tools\check_audio.py --ep EP01 --refs <目录> ^
        --ast models\audio\ast --whisper models\audio\whisper-base

要带 torch 和 transformers，所以用对口型实验环境的 Python，不用 .venv。两个模型先用 tools\fetch_audio_models.py 下好；
读的是下载来的模型，所以带 -I。只用 numpy 的那一半（第 2 项）不带模型也能跑。

查四件事：
1. 限幅器做了多少活。响度归一最后靠一级限幅器压峰值：压多少、压多久、压得多快，决定人声听着挤不挤。要有 --refs 目录
   （同一份混音「不带限幅器」「带限幅器」两个版本）；--make-refs <目录> 重新跑一遍合成来生成（约 2 分钟，成片另存到临时文件，
   不动正式成片）
2. 说话的时候，人声比雨声高多少 dB
3. 听写：Whisper 把成片里每一句台词写出来和剧本比，干声（没混雨声的配音）作对照。成片里的也写对了，说明雨声和限幅器
   没有吃掉字
4. 像不像雨：AudioSet 标签模型（AST）给每一镜打标签——没台词的镜头该是 Rain，有台词的该是 Speech

它替不了人耳：「挤」「发闷」「像不像雨」最终要人听。这里给的是能重复的数字和两个模型的判断。只读文件，不改任何东西。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 用 -I 运行时脚本目录不在路径里
from check_film import voice_lag  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SR = 48000


# ---------------------------------------------------------------- 读声音

def load(source, sr: int = SR, start: float | None = None, seconds: float | None = None) -> np.ndarray:
    """用 ffmpeg 解码成单声道（-1 到 1）。成片、配音、音频文件都走这一条路，不用再装解码库。
    缩混用左右各 0.5：人声在中间，缩完电平不变。ffmpeg 默认的缩混是各乘 0.707，居中的声音会凭空高 3 dB。"""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(source)]
    if seconds is not None:
        cmd += ["-t", f"{seconds:.3f}"]
    raw = subprocess.run([*cmd, "-vn", "-af", "aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1",
                          "-ar", str(sr), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def slice_samples(x: np.ndarray, start: float, seconds: float, sr: int = SR) -> np.ndarray:
    """从 start 秒起取 seconds 秒；不够长就补零。sr 是 x 自己的采样率，别用默认值去切 16k 的音频。"""
    first = int(round(start * sr))
    part = x[first:first + int(round(seconds * sr))]
    return np.pad(part, (0, max(0, int(round(seconds * sr)) - len(part))))


def frame_db(x: np.ndarray, sr: int = SR, win: float = 0.005, hop: float = 0.001) -> np.ndarray:
    """短时能量（dB），默认 5 毫秒窗、每毫秒一个值。下面凡是「逐毫秒」的量都以它为准（1 毫秒 = 1 个下标）。"""
    n, h = max(1, int(sr * win)), max(1, int(sr * hop))
    x = np.pad(x, (0, max(0, n - len(x))))
    count = 1 + (len(x) - n) // h
    power = (x[np.arange(n)[None, :] + h * np.arange(count)[:, None]] ** 2).mean(axis=1)
    return 10 * np.log10(power + 1e-12)


def peak_db(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """每毫秒里的峰值（dB）。限幅器压的是峰值，看它要用这个。"""
    h = sr // 1000
    x = np.pad(np.abs(x), (0, max(0, h - len(x))))
    return 20 * np.log10(x[: len(x) // h * h].reshape(-1, h).max(axis=1) + 1e-9)


def band(x: np.ndarray, lo: float, hi: float, sr: int = SR) -> np.ndarray:
    """只留 lo–hi Hz（整段做一次 FFT，够用）。"""
    spec = np.fft.rfft(x)
    spec[(np.fft.rfftfreq(len(x), 1 / sr) < lo) | (np.fft.rfftfreq(len(x), 1 / sr) > hi)] = 0
    return np.fft.irfft(spec, n=len(x))


def runs(mask: np.ndarray) -> list[int]:
    """布尔序列里每一段连续的 True 有多长。"""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return (edges[1::2] - edges[0::2]).tolist()


def plain(text: str) -> str:
    """去掉标点和空白，比台词用。"""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text)
                   if not unicodedata.category(ch).startswith(("P", "Z"))).lower()


def edits(a: str, b: str) -> int:
    """a 改成 b 最少要几步（增、删、换各算一步）。"""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nxt = [i]
        for j, cb in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (ca != cb)))
        row = nxt
    return row[-1]


# ---------------------------------------------------------------- 1. 限幅器

def find_lag(a: np.ndarray, b: np.ndarray) -> int:
    """b 比 a 晚了几个采样点。限幅器有前瞻缓冲，输出可能整体后移；只在第一秒里找。"""
    n = SR
    size = 2 * n
    corr = np.fft.irfft(np.fft.rfft(b[:n], size) * np.conj(np.fft.rfft(a[:n], size)), size)
    half = size // 2
    corr = np.concatenate((corr[-half:], corr[:half]))  # 下标减 half 就是滞后
    k = int(np.argmax(corr)) - half
    return k if abs(k) < n // 10 else 0  # 对不齐（比如根本不是同一段）就当作没有移动


def limiter_report(pre: np.ndarray, lim: np.ndarray, voiced: list) -> None:
    k = find_lag(pre, lim)
    if k >= 0:
        lim, pre = lim[k:], pre[: len(lim) - k]
    else:
        lim, pre = lim[:k], pre[-k:]
    n = min(len(pre), len(lim))
    pre, lim = pre[:n], lim[:n]
    energy_pre, energy_lim = frame_db(pre), frame_db(lim)
    gain, gain_peak = energy_lim - energy_pre, peak_db(lim) - peak_db(pre)  # 限幅器每一毫秒压了多少 dB（≤ 0）
    print(f"\n【1】限幅器做了多少活（对照音频按采样点对齐，偏移 {k}）")
    print("镜号    峰值最多压   压着的时间占比            事件      中位时长  最长    整镜能量   上升沿      峰均比")
    print("                      <-1dB  <-3dB  <-6dB                  (毫秒)  (毫秒)   变化      dB/5ms 前→后  dB 前→后")
    squeezed = []
    for sid, start, end in voiced:
        i0, i1 = int(start * 1000), int(end * 1000)
        g, gp = gain[i0:i1], gain_peak[i0:i1]
        events = runs(g < -1)
        a, b = slice_samples(pre, start, end - start), slice_samples(lim, start, end - start)
        rise = lambda e: (e[i0 + 5:i1] - e[i0:i1 - 5]).max()
        crest = lambda x: 20 * np.log10(np.abs(x).max() / np.sqrt((x ** 2).mean()))
        share = [float((g < -t).mean()) for t in (1, 3, 6)]
        print(f"{sid:6}  {-gp.min():8.1f} dB  {share[0]:6.0%} {share[1]:6.0%} {share[2]:6.0%}   "
              f"{len(events):4} 个   {float(np.median(events)) if events else 0:6.0f}  {max(events) if events else 0:5}   "
              f"{10 * np.log10((b ** 2).mean() / (a ** 2).mean()):+6.1f} dB   "
              f"{rise(energy_pre):5.1f} → {rise(energy_lim):4.1f}   {crest(a):4.1f} → {crest(b):4.1f}")
        if share[1] > 0.30 or (events and float(np.median(events)) > 150):
            squeezed.append(f"{sid}（整段整段地压，像一级压缩器在工作）")
        elif -gp.min() >= 3:
            squeezed.append(f"{sid}（最响的 {len(events)} 个地方压了 {-gp.min():.1f} dB，每个约 {float(np.median(events)) if events else 0:.0f} 毫秒）")
    if not squeezed:
        print("→ 限幅器几乎没动手")
    else:
        print("→ 限幅器动过手的地方：" + "、".join(squeezed))
        print("  「上升沿」一列前后几乎一样，说明字头没有被咬掉；「峰均比」变小是峰值被压平的直接体现，听着挤不挤要人耳定")


# ---------------------------------------------------------------- 2. 人声和雨声的比例

def fit_voice(shot_mix: np.ndarray, voice: np.ndarray) -> tuple[int, float, float]:
    """配音落在这一镜的第几个采样点、被放大了几倍、和混音对得多齐（0 到 1）。镜头起点前后各留 0.3 秒去找。"""
    pad = int(0.3 * SR)
    lag, _ = voice_lag(shot_mix, voice, pad / SR)  # shot_mix 的开头就是镜头起点前 0.3 秒
    first = pad + int(round(lag * SR))
    window = shot_mix[first:first + len(voice)]
    gain = float(np.dot(window, voice) / (np.dot(voice, voice) + 1e-12))
    scaled = gain * voice
    match = float(np.dot(window, scaled) / (np.linalg.norm(window) * np.linalg.norm(scaled) + 1e-12))
    return first, gain, match


def voice_rain_report(mix: np.ndarray, ep_dir: Path, voiced: list, manifest: dict) -> None:
    print("\n【2】说话的时候，人声比雨声高多少（把配音从混音里减掉，剩下的就是雨声）")
    print("镜号    配音和混音对得齐不   配音增益    人声比雨声高（说话时）        停顿时     人声自己")
    print("                            （倍数）     全频带      300–3400Hz        雨声电平    峰均比")
    for sid, start, end in voiced:
        info = manifest.get(sid) or {}
        clip = ep_dir / "audio" / (info.get("file") or "")
        if not clip.is_file():
            print(f"{sid:6}  没有配音文件")
            continue
        voice = load(clip)
        shot = slice_samples(mix, start - 0.3, end - start + 0.3)
        first, gain, match = fit_voice(shot, voice)
        scaled = gain * voice
        rain = shot[first:first + len(voice)] - scaled
        level = frame_db(voice)
        active, gaps = level > level.max() - 30, level < level.max() - 45
        active, gaps = active[: len(scaled) // 48], gaps[: len(scaled) // 48]
        scaled, rain = scaled[: len(active) * 48], rain[: len(active) * 48]  # 掩码每毫秒一个值，换回采样点
        speaking = active.repeat(48)
        snr = lambda lo, hi: 10 * np.log10((band(scaled, lo, hi)[speaking] ** 2).mean()
                                           / (band(rain, lo, hi)[speaking] ** 2).mean())
        pausing = gaps.repeat(48)
        gap_level = 10 * np.log10((shot[first:first + len(pausing)][pausing] ** 2).mean()) if gaps.any() else float("nan")
        crest = 20 * np.log10(np.abs(scaled).max() / np.sqrt((scaled ** 2).mean()))
        print(f"{sid:6}  {match:13.2f}      {gain:7.2f}   {snr(20, 20000):7.1f} dB   {snr(300, 3400):7.1f} dB   "
              f"{gap_level:8.1f} dB   {crest:6.1f} dB")


# ---------------------------------------------------------------- 4. 雨声本身

def spectrum(x: np.ndarray, sr: int = SR, n: int = 8192):
    """平均功率谱（Hann 窗，每次跳半个窗）。"""
    hop, win = n // 2, np.hanning(n)
    total, count = np.zeros(n // 2 + 1), 0
    for first in range(0, len(x) - n + 1, hop):
        total += np.abs(np.fft.rfft(x[first:first + n] * win)) ** 2
        count += 1
    return total / max(1, count), np.fft.rfftfreq(n, 1 / sr)


def rain_features(x: np.ndarray) -> dict:
    power, freq = spectrum(x)
    keep = (freq >= 100) & (freq <= 16000)
    p, f = power[keep], freq[keep]
    cdf = np.cumsum(p) / p.sum()
    centers = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
    bands = np.array([10 * np.log10(power[(freq >= c / 2 ** 0.5) & (freq < c * 2 ** 0.5)].sum() + 1e-20) for c in centers])
    # 窄带峰：和 1/6 倍频程的平滑谱比，高出多少（雨是噪声，不该有突出的单音）
    grid = np.arange(np.log(f[0]), np.log(f[-1]), np.log(2) / 48)
    smooth = np.interp(np.log(f), grid, np.convolve(np.interp(grid, np.log(f), p), np.ones(9) / 9, mode="same"))
    excess = 10 * np.log10(p / (smooth + 1e-30))[12:-12]
    # 包络的起伏有多快（调制谱）：真实的雨在每秒几次以下有起伏，再往上很快就没有了
    env = frame_db(x, win=0.010, hop=0.002)
    mod = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(len(env))))
    rate = np.fft.rfftfreq(len(env), 0.002)
    sel = (rate >= 0.2) & (rate <= 50)
    mod, rate = mod[sel], rate[sel]
    top = np.argsort(mod)[::-1][:3]
    # 雨滴：包络比周围 200 毫秒的中位数高出 6 dB 以上的尖，每秒有几个
    env = frame_db(x, win=0.010, hop=0.002)
    local = np.median(env[: len(env) // 100 * 100].reshape(-1, 100), axis=1)
    spikes = len(runs((env[: len(local) * 100] - local.repeat(100)) > 6))
    return {"centroid": float((p * f).sum() / p.sum()), "flatness": float(np.exp(np.log(p).mean()) / p.mean()),
            "roll85": float(f[np.searchsorted(cdf, 0.85)]), "roll95": float(f[np.searchsorted(cdf, 0.95)]),
            "bands": bands - bands.max(), "centers": centers, "tone": (float(excess.max()), float(f[12:-12][int(np.argmax(excess))])),
            "mod": [(float(rate[i]), float(20 * np.log10(mod[i] / mod.max()))) for i in top],
            "drops": float(spikes / (len(x) / SR))}


def rain_report(items: list[tuple[str, np.ndarray]]) -> None:
    print("\n【4】雨声本身长什么样（AST 的标签在下面第 4 段一起看）")
    for name, sound in items:
        if len(sound) < SR:
            continue
        r = rain_features(sound)
        profile = "  ".join(f"{c:g}Hz {v:+.0f}" for c, v in zip(r["centers"], r["bands"]))
        print(f"{name}：重心 {r['centroid']:.0f} Hz，谱平坦度 {r['flatness']:.2f}，85% 能量在 {r['roll85']:.0f} Hz 以下，"
              f"最突出的窄带峰 {r['tone'][0]:.1f} dB @ {r['tone'][1]:.0f} Hz，雨滴样的尖 {r['drops']:.1f} 个/秒")
        print(f"    倍频程电平（相对最强的一格，dB）：{profile}")
        print("    包络起伏最明显的频率：" + "，".join(f"{rate:.1f}Hz {level:.0f}dB" for rate, level in r["mod"]))


# ---------------------------------------------------------------- 3、4. 两个听觉模型

def asr_report(model_dir: Path, items: list[tuple[str, np.ndarray, str, str, bool]]) -> None:
    """items：（镜号，声音，剧本上的台词，干声的声音，计不计入结论）。Whisper 会把同音字写错、还爱输出繁体，
    所以真正要看的是：混进雨声、过了限幅器的成片，和干声比，听写出来的字变没变。"""
    import torch
    from transformers import AutoProcessor, WhisperForConditionalGeneration

    processor = AutoProcessor.from_pretrained(str(model_dir))
    model = WhisperForConditionalGeneration.from_pretrained(str(model_dir)).eval()
    special = set(processor.tokenizer.all_special_ids)
    hint = processor.get_prompt_ids("以下是普通话的对白，用简体中文转写。", return_tensors="pt")

    def transcribe(audio: np.ndarray) -> tuple[str, float]:
        inputs = processor(audio.astype(np.float32), sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, prompt_ids=hint, language="zh", task="transcribe",
                                 return_dict_in_generate=True, output_scores=True)
        ids, scores = out.sequences[0], out.scores
        # 序列的开头是解码提示，scores 只对应后面真正「听出来」的那几个字
        first = len(ids) - len(scores)
        picked = [float(torch.log_softmax(scores[step][0].float(), -1)[int(ids[first + step])])
                  for step in range(len(scores)) if int(ids[first + step]) not in special]
        return processor.decode(ids, skip_special_tokens=True), float(np.mean(picked)) if picked else float("nan")

    print(f"\n【3】听写（Whisper，{model_dir.name}）：混进雨声、过了限幅器之后，听出来的字和干声比变没变。"
          "同音字写错、繁简混用都算模型的毛病，只要成片和干声一样就算听清了")
    changed = []
    for sid, audio, script, dry, counts in items:
        heard_dry, conf_dry = transcribe(dry)
        heard, conf = transcribe(audio)
        wrong = edits(plain(heard), plain(heard_dry))
        if counts:
            changed.append((sid, wrong))
        print(f"{sid:5} 干声（置信度 {conf_dry:5.1f}）：{heard_dry}")
        print(f"{'':5} 成片（置信度 {conf:5.1f}）：{heard}   和干声比：{'一字不差' if not wrong else f'差 ' + str(wrong) + ' 个字'}")
        if plain(heard) != plain(script):
            print(f"{'':5} 剧本：{script}")
    lines = [(sid, wrong) for sid, wrong in changed if wrong]
    print("→ " + ("每一句在成片里都和干声一字不差，雨声和限幅器没有吃掉字" if not lines
          else f"{len(lines)} 句在成片里和干声不一样：" + "；".join(f"{sid} 差 {w} 个字" for sid, w in lines)
               + "。只差句尾的语气词、或者只是换了个同音字，多半是模型没听准；整个词听不出来才要紧，要人耳确认"))


def tag_report(model_dir: Path, items: list[tuple[str, np.ndarray, bool | None]]) -> None:
    """items：（名字，声音，这一镜有没有台词；None 表示是雨声底本身）。
    AST 对电平敏感：同一段雨压低 20 dB，Rain 分掉一半。成片里的雨只有 -31 dBFS，直接打分必然很低，那不是雨声的问题，
    所以每一段都先拉到峰值 -1 dBFS。短窗口也吃亏（模型按 10 秒训练）：3–4 秒的镜头分数本来就忽高忽低，只看最像的标签。"""
    import torch
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    extractor = AutoFeatureExtractor.from_pretrained(str(model_dir))
    model = ASTForAudioClassification.from_pretrained(str(model_dir)).eval()
    labels = {int(k): v for k, v in model.config.id2label.items()}
    index = {v: k for k, v in labels.items()}

    print(f"\n【4】像不像雨（AudioSet 标签模型 AST，{model_dir.name}）：每段先拉到峰值 -1 dBFS，看最像哪 5 种声音")
    print("   该看的是：雨声底像不像 Rain；有台词的镜头像不像 Speech；没有台词的镜头像不像 Rain。"
          "这是按人工标注的声音训练出来的模型，比只看频谱接近人耳，但替不了人耳")
    bed_rain, speech, quiet = [], [], []
    for name, audio, voiced in items:
        audio = audio / (np.abs(audio).max() + 1e-9) * 10 ** (-1 / 20)
        with torch.no_grad():
            probs = model(**extractor(audio.astype(np.float32), sampling_rate=16000, return_tensors="pt")).logits[0].sigmoid()
        top = probs.argsort(descending=True)[:5]
        best = labels[int(top[0])]
        print(f"{name:16} {'  '.join(f'{labels[int(i)]} {probs[i]:.2f}' for i in top)}")
        print(f"{'':16} Rain {probs[index['Rain']]:.2f}  Raindrop {probs[index['Raindrop']]:.2f}  Waterfall {probs[index['Waterfall']]:.2f}  "
              f"Speech {probs[index['Speech']]:.2f}")
        if voiced is None:
            bed_rain.append(float(probs[index["Rain"]]))
        elif voiced:
            speech.append(best == "Speech")
        else:
            quiet.append((name.split("（")[0], best in ("Rain", "Rain on surface", "Raindrop"), best))
    print("→ 雨声底的 Rain 分：" + " / ".join(f"{v:.2f}" for v in bed_rain) + "（35 段真雨录音的平均分是 0.42，单段从 0.01 到 0.74 都有）")
    if speech:
        print("→ 有台词的镜头：" + (f"{len(speech)} 镜最像的都是 Speech" if all(speech) else f"{speech.count(False)} 镜最像的不是 Speech"))
    if quiet:
        off = [f"{n}（{b}）" for n, ok, b in quiet if not ok]
        print("→ 没有台词的镜头：" + (f"{len(quiet)} 镜最像的都是 Rain / Rain on surface" if not off
                              else f"{len(quiet) - len(off)} 镜最像 Rain / Rain on surface，{len(off)} 镜不是：{'、'.join(off)}（短窗口本来就吃不准）"))


# ---------------------------------------------------------------- 对照音频

def make_refs(ep: str, refs: Path) -> None:
    """重新跑一遍合成，在它定下整片增益的那一刻把三份声音留在 refs 里：mix（没补增益）、pre（补了增益、不限幅）、lim（补了增益、限幅）。"""
    sys.path.insert(0, str(ROOT / "bridge"))
    import assemble

    record_path = ROOT / "output" / ep / "make_episode.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {}
    probe = refs / "_probe.mp4"
    original = assemble.master_gain

    def hooked(mix):
        gain, level, peak = original(mix)
        assemble.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mix), "-c:a", "pcm_f32le", str(refs / "mix.wav")])
        assemble.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(refs / "mix.wav"), "-af", f"volume={gain:.2f}dB",
                      "-c:a", "pcm_f32le", str(refs / "pre.wav")])
        assemble.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(refs / "mix.wav"), "-af", assemble.limiter_chain(gain),
                      "-c:a", "pcm_f32le", str(refs / "lim.wav")])
        print(f"对照音频已生成：整片补了 {gain:+.2f} dB，{level:.1f} LUFS / {peak:.1f} dBTP", flush=True)
        return gain, level, peak

    assemble.master_gain = hooked
    sys.argv = ["assemble.py", "--ep", ep, "--sr", "--out", str(probe),
                *(["--bgm", record["bgm"]] if record.get("bgm") else []),
                *(["--bgm-gain", str(record["bgm_gain"])] if record.get("bgm") is not None else [])]
    try:
        assemble.main()
    finally:
        probe.unlink(missing_ok=True)


# ---------------------------------------------------------------- 主流程

def main() -> int:
    parser = argparse.ArgumentParser(description="机器听觉验收")
    parser.add_argument("--ep", default="EP01")
    parser.add_argument("--refs", type=Path, help="对照音频目录（mix.wav / pre.wav / lim.wav）")
    parser.add_argument("--make-refs", type=Path, help="重新跑一遍合成，把对照音频生成到这个目录（约 2 分钟）")
    parser.add_argument("--ast", type=Path, help="AST 模型目录（models/audio/ast）")
    parser.add_argument("--whisper", type=Path, help="Whisper 模型目录（models/audio/whisper-base）")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 模型在本地，不去网上核对版本
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    ep_dir = ROOT / "output" / args.ep
    film = ep_dir / f"{args.ep}_final.mp4"
    timeline = json.loads((ep_dir / "timeline.json").read_text(encoding="utf-8"))
    manifest_path = ep_dir / "audio" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    shots = [(row["shot_id"], float(row["start"]), float(row["end"])) for row in timeline["shots"]]
    voiced = [row for row in shots if (manifest.get(row[0]) or {}).get("file")]

    print(f"成片 {film.name}：{len(shots)} 镜，{timeline['shots'][-1]['end']:.1f} 秒，其中 {len(voiced)} 镜有台词")

    if args.make_refs:
        args.make_refs.mkdir(parents=True, exist_ok=True)
        started = time.time()
        make_refs(args.ep, args.make_refs)
        print(f"（重新合成用了 {time.time() - started:.0f} 秒）")
        args.refs = args.make_refs
    if args.refs and not all((args.refs / name).is_file() for name in ("mix.wav", "pre.wav", "lim.wav")):
        print(f"对照音频不全，跳过限幅器那一段（{args.refs} 里要有 mix.wav、pre.wav、lim.wav）")
        args.refs = None

    if args.refs:
        limiter_report(load(args.refs / "pre.wav"), load(args.refs / "lim.wav"), voiced)
        mix = load(args.refs / "mix.wav")
    else:
        print("\n【1】没有对照音频，限幅器那一段跳过（--refs 或 --make-refs）")
        mix = load(film)
    voice_rain_report(mix, ep_dir, voiced, manifest)

    film16 = load(film, sr=16000)
    quiet = [row for row in shots if row not in voiced]
    rain_report([("雨声底（程序合成的雨）", load(ep_dir / "bgm" / "rain_ambience.wav", seconds=10))]
                + [(f"{sid}（没有台词）", load(film, start=start, seconds=end - start)) for sid, start, end in quiet[:3]])

    if args.whisper:
        items, dry_clips = [], {}
        for sid, start, end in voiced:
            script = manifest[sid].get("text") or ""
            dry_clips[sid] = load(ep_dir / "audio" / manifest[sid]["file"], sr=16000)
            items.append((f"{sid} 成片", load(film, sr=16000, start=start, seconds=end - start), script, dry_clips[sid], True))
        items.append(("整片", film16, "".join(manifest[sid].get("text") or "" for sid, _, _ in voiced),
                      np.concatenate(list(dry_clips.values())), False))  # 整段连着听一遍，只作对照
        asr_report(args.whisper, items)
    else:
        print("\n【3】没给 --whisper，听写那一段跳过")

    if args.ast:
        bed16 = load(ep_dir / "bgm" / "rain_ambience.wav", sr=16000)
        items = [(f"雨声底 {start:.0f} 秒起", slice_samples(bed16, start, 10.0, sr=16000), None) for start in (0.5, 11.0, 21.0)]
        items += [(f"{sid}（{'有' if row in voiced else '没有'}台词）", slice_samples(film16, start, end - start, sr=16000), row in voiced)
                  for row in shots for sid, start, end in [row]]
        tag_report(args.ast, items)
    else:
        print("\n【4】没给 --ast，标签那一段跳过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
