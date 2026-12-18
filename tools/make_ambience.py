# -*- coding: utf-8 -*-
"""
合成环境音：用噪声程序生成一段「雨声」，给成片当背景音（make_episode.py --bgm）。

    python tools/make_ambience.py                       # -> output/EP01/bgm/rain_ambience.wav（45 秒，48k 立体声）

示例剧目是雨夜修车厂，门外一直在下雨，但成片里除了三句配音什么声音都没有。手头没有有版权的音乐，
所以合成一段雨声。这只是环境音，不是音乐——要配乐就用 --bgm 指定你有版权的曲子。

雨声是三层「雨点」叠出来的。每一层是很多随机时刻、大小悬殊的短促冲击，层与层的区别在一滴持续多久、
落在哪个频段（LAYERS）；三层的音量按真实雨声的倍频程分布配平（TARGET，取自 35 段真雨录音的中位数）。

为什么不是一整片噪声：第一版是一段 200–5000 Hz 的整形噪声加几滴水滴，看频谱像雨，但声音模型
（AST，见 tools/check_audio.py）把它听成「粉红噪声 / 瀑布」，Rain 0 分。改成雨点层之后，换三个随机种子、
各取两个 10 秒窗口，Rain 是 0.33–0.42，和真雨录音的平均分 0.42 持平。另外试过加一层稀疏的「大雨点」，
分数反而掉到 0.03–0.33，所以没有加。

这段声音写脚本的时候没有人耳试听过，依据只有上面这一项模型打分。第一次用请自己听一遍，
不满意就调 LAYERS 里的参数，或者换 --seed 再生成一段。
"""
from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SR = 48000
RMS_DB = -21.6  # 有效电平，和第一版一样，这样成片里的雨声音量（--bgm-gain）不用重调
CENTERS = (63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)  # 倍频程的中心频率
# 真雨的能量在各倍频程上占多少（相对最强的一格，dB）：ESC-50 数据集 rain 类 35 段录音的中位数。
# 只借这个统计量，录音本身没有进项目（数据集是 CC BY-NC，不能跟着作品分发）。
TARGET = np.array([-11, -7, -6, -5, -3, -3, -3, -4, -14], dtype=float)

# 三层雨点：rate 每秒几滴，tau 一滴衰减多久（毫秒），low / high / slope 是这一滴的频带和斜率
LAYERS = (
    dict(name="低频滚动", rate=1500, tau=25, low=100, high=1500, slope=-0.3),
    dict(name="中频", rate=3000, tau=8, low=300, high=4000, slope=-0.3),
    dict(name="高频细颗粒", rate=6000, tau=2.5, low=1500, high=12000, slope=0.0),
)


def shape(x: np.ndarray, low: float, high: float, slope: float = 0.0) -> np.ndarray:
    """按频带和斜率整形：做傅里叶变换，乘上一条频响曲线，再变回来。"""
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    freqs[0] = 1.0  # 直流分量不做除数
    gain = 1 / (1 + (low / freqs) ** 4)            # 低切：low 以下快速衰减
    gain *= 1 / (1 + (freqs / high) ** 4)          # 高切：high 以上快速衰减
    gain *= np.clip(freqs / 1000.0, 1e-3, None) ** slope  # 斜率：负值偏暗，正值偏亮
    return np.fft.irfft(spec * gain, len(x))


def smooth(x: np.ndarray, width: int) -> np.ndarray:
    """滑动平均。用傅里叶变换做卷积：采样点有二百多万个、核有上万个点，直接卷积要算几分钟。"""
    kernel = np.hanning(width)
    kernel /= kernel.sum()
    size = 1 << int(np.ceil(np.log2(len(x) + width - 1)))
    blurred = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(kernel, size), size)
    return blurred[width // 2: width // 2 + len(x)]


def slow_envelope(rng: np.random.Generator, n: int, hz: float = 0.25) -> np.ndarray:
    """缓慢起伏的包络（雨势忽大忽小）：低速率的随机序列插值到采样率，再抹平。均值 1。"""
    points = max(4, int(n / SR * hz) + 2)
    values = 1.0 + rng.uniform(-0.25, 0.25, points)
    envelope = smooth(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, points), values), int(SR * 0.5))
    return np.clip(envelope / envelope.mean(), 0.5, 1.5)


def burst_kernels(rng: np.random.Generator, tau: float, low: float, high: float, slope: float, variants: int = 4) -> list[np.ndarray]:
    """一滴雨点落下来的样子：一小段噪声，按频带整形，指数衰减。一层里备几种随机形状，每一滴随机取一种。"""
    length = int(SR * tau / 1000 * 8)
    t = np.arange(length) / SR
    kernels = []
    for _ in range(variants):
        burst = shape(rng.standard_normal(length) * np.exp(-t / (tau / 1000)), low, high, slope)
        kernels.append(burst / np.sqrt((burst ** 2).sum()))
    return kernels


SIGMA = 0.8  # 每滴大小差多少（对数正态的标准差，自然对数单位）。这个数很关键：0.8 和 1.2 模型都听成雨，降到 0.5 以下就被听成「飞机 / 瀑布」


def layer(rng: np.random.Generator, n: int, cfg: dict) -> np.ndarray:
    """一层雨点：随机时刻的冲击串和「一滴」做卷积（卷积用傅里叶变换做，采样点有二百多万个）。
    每滴什么时候落、落多大都是随机的，大小取对数正态：多数很轻，少数很响。结果的有效值归一到 1。"""
    count = int(n / SR * cfg["rate"])
    kernels = burst_kernels(rng, cfg["tau"], cfg["low"], cfg["high"], cfg["slope"])
    idx, amp, which = rng.integers(0, n, count), rng.lognormal(0.0, SIGMA, count), rng.integers(0, len(kernels), count)
    size = 1 << (n + 4096 - 1).bit_length()
    out = np.zeros(size)
    for v, kernel in enumerate(kernels):
        train = np.zeros(n)
        np.add.at(train, idx[which == v], amp[which == v])
        out += np.fft.irfft(np.fft.rfft(train, size) * np.fft.rfft(kernel, size), size)
    out = out[:n]
    return out / np.sqrt((out ** 2).mean())


def rain_channel(rng: np.random.Generator, n: int, shared: list[np.ndarray]) -> list[np.ndarray]:
    """一个声道的三层。shared 是两个声道共用的那部分：同一场雨，左右不该完全各下各的。"""
    layers = [layer(rng, n, cfg) for cfg in LAYERS]
    for i, common in enumerate(shared):
        layers[i] = layers[i] + 0.5 * common
        layers[i] /= np.sqrt((layers[i] ** 2).mean())
    return layers


def band_powers(x: np.ndarray) -> np.ndarray:
    power = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / SR)
    return np.array([power[(freqs >= c / 2 ** 0.5) & (freqs < c * 2 ** 0.5)].sum() for c in CENTERS])


def fit_gains(powers: np.ndarray) -> np.ndarray:
    """每层放大多少 dB，混起来的倍频程分布才最接近真雨。三层互不相关，功率是相加的，所以只拿各层的频带功率
    就能算混合后的分布，不用真混一遍再量。三个未知数，穷举最稳：0.5 dB 一档找一遍，再在附近按 0.1 dB 细找。"""
    def best(combos: np.ndarray) -> np.ndarray:
        levels = 10 * np.log10(np.einsum("li,ib->lb", 10 ** (combos / 10), powers))
        error = ((levels - levels.max(axis=1, keepdims=True) - TARGET) ** 2).sum(axis=1)
        return combos[error.argmin()]

    def grid(axis: np.ndarray) -> np.ndarray:
        return np.array(np.meshgrid(axis, axis, axis)).reshape(3, -1).T

    return best(grid(np.arange(-0.5, 0.51, 0.1)) + best(grid(np.arange(-12.0, 9.01, 0.5))))


def db(value: float) -> str:
    return "-inf" if value <= 0 else f"{20 * np.log10(value):.1f} dBFS"


def main() -> int:
    parser = argparse.ArgumentParser(description="短剧素材工厂 · 合成雨声环境音")
    parser.add_argument("--out", default=str(ROOT / "output" / "EP01" / "bgm" / "rain_ambience.wav"))
    parser.add_argument("--seconds", type=float, default=45, help="时长，默认 45 秒（比成片长即可，不会循环到接缝）")
    parser.add_argument("--seed", type=int, default=20261218, help="默认这个种子是从三个里挑出来的（模型打分最稳，见文件开头的说明）")
    args = parser.parse_args()

    n = int(SR * args.seconds)
    rng = np.random.default_rng(args.seed)
    shared = [layer(rng, n, cfg) for cfg in LAYERS]
    channels = [rain_channel(rng, n, shared) for _ in range(2)]
    gains = fit_gains(np.array([band_powers(a) + band_powers(b) for a, b in zip(*channels)]))
    stereo = np.stack([sum(x * 10 ** (g / 20) for x, g in zip(ch, gains)) for ch in channels], axis=1)
    stereo *= slow_envelope(rng, n)[:, None]

    # 片头片尾各淡入淡出 1 秒；有效电平对齐第一版，峰值不超 -1 dBFS
    fade = np.minimum(1.0, np.minimum(np.arange(n) / SR, (n - np.arange(n)) / SR))
    stereo *= fade[:, None]
    stereo *= 10 ** (RMS_DB / 20) / np.sqrt((stereo ** 2).mean())
    stereo *= min(1.0, 10 ** (-1 / 20) / (np.abs(stereo).max() + 1e-9))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(stereo * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(out), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(pcm.tobytes())

    # 只能量化检查：电平、频谱分布、左右相关。听着像不像雨，得人来听（模型打分见 check_audio.py）
    mono = stereo.mean(axis=1)
    power = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / SR)
    keep = (freqs >= 100) & (freqs <= 16000)  # 重心的算法和 check_audio.rain_features 一致，数字才能和真雨的比
    levels = 10 * np.log10(band_powers(mono))
    correlation = float(np.corrcoef(stereo[:, 0], stereo[:, 1])[0, 1])
    print(f"{out}  {args.seconds:.0f} 秒  {SR}Hz 立体声")
    for cfg, gain in zip(LAYERS, gains):
        print(f"  {cfg['name']}  {gain:+.1f} dB")
    print(f"  倍频程分布（63 Hz 起）{' '.join(f'{v:+.0f}' for v in levels - levels.max())}   真雨 {' '.join(f'{v:+.0f}' for v in TARGET)}")
    print(f"  峰值 {db(np.abs(stereo).max())}，有效电平 {db(np.sqrt((stereo ** 2).mean()))}，"
          f"频谱重心 {float((power[keep] * freqs[keep]).sum() / power[keep].sum()):.0f} Hz（真雨 2700 左右），左右相关 {correlation:.2f}")
    print("  这段声音没有人耳试听过，第一次用请先听一遍。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
