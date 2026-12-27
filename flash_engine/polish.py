"""완성된 노래의 반주만 다듬는다: 크기를 고르게 하고 기타·피아노·현에 홀 울림을 얹는다.

사용: python3 polish.py 원본.flac 새파일.flac   (필요: demucs torch numpy scipy soundfile pyloudnorm)
노래를 다시 만들지 않고, 원본에 바뀐 만큼만 더한다. 목소리에는 효과를 넣지 않는다.
이미 있는 파일은 덮어쓰지 않는다.
"""
import os
import sys

import numpy as np
import pyloudnorm
import soundfile as sf
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

SR = 44100
HOP = SR // 10
PEAK = 0.89


def level(q):
    return 10 * np.log10(q + 1e-10)


def separate(x):
    model = get_model("htdemucs").eval()
    w = torch.from_numpy(x)
    mean, std = w.mean(), w.mean(0).std()
    with torch.no_grad():
        z = apply_model(model, ((w - mean) / std)[None], shifts=0, overlap=0.25, device="cpu")[0]
    stems = (z * std + mean).numpy()
    return stems[model.sources.index("vocals")], stems[model.sources.index("other")]


def envelope(x):
    k = x.shape[1] // HOP
    power = (x[:, : k * HOP].reshape(2, k, HOP) ** 2).mean((0, 2))
    return level(gaussian_filter1d(power, 15))


def band_gain(vocal, band):
    """첫 노래부터 마지막 노래까지, 반주를 중간 크기 쪽으로 절반만 당긴다(최대 3dB)."""
    v, b = envelope(vocal), envelope(band)
    sung = np.flatnonzero(v > v.max() - 20)
    active = np.zeros(len(b), bool)
    active[sung[0] : sung[-1] + 1] = True
    gain = np.where(active, np.clip((np.median(b[active]) - b) * 0.5, -3, 3), 0)
    gain = gaussian_filter1d(gain, 12)
    t = np.arange(band.shape[1]) / SR
    after = envelope(band * 10 ** (np.interp(t, np.arange(len(b)) / 10 + 0.05, gain) / 20))
    print(f"반주 출렁임 {b[active].std():.1f} → {after[active].std():.1f} dB, 조절 {gain.min():.1f}~{gain.max():.1f} dB")
    return 10 ** (np.interp(t, np.arange(len(b)) / 10 + 0.05, gain) / 20)


def hall(x, amount=0.39, seconds=1.9):
    n = int(seconds * SR)
    t = np.arange(n)
    ir = np.random.default_rng(3).standard_normal((2, n)) * np.exp(-6.9 * t / n) * np.minimum(t / (0.02 * SR), 1)
    ir = sosfiltfilt(butter(2, [200, 7000], "band", fs=SR, output="sos"), ir)
    ir /= np.sqrt((ir**2).sum(1, keepdims=True))
    a, b = (fftconvolve(x.mean(0), h)[: x.shape[1]] for h in ir)
    mid, side = (a + b) / 2 * 0.45, (a - b) / 2 * 1.25
    return np.stack([mid + side, mid - side]) * amount * np.clip(np.arange(x.shape[1]) / SR / 3, 0, 1)


def main(src, dst):
    if os.path.exists(dst):
        sys.exit(f"이미 있는 파일입니다: {dst}")
    original, rate = sf.read(src, always_2d=True)
    original = original.T
    if original.shape[0] == 1:
        original = np.repeat(original, 2, 0)
    x = resample_poly(original, SR, rate, axis=1).astype("f4")
    vocal, other = separate(x)
    band = x - vocal
    gain = band_gain(vocal, band)
    change = resample_poly(band * (gain - 1) + hall(other * gain), rate, SR, axis=1)
    n = min(change.shape[1], original.shape[1])
    y = original.copy()
    y[:, :n] += change[:, :n]
    meter = pyloudnorm.Meter(rate)
    y *= 10 ** ((meter.integrated_loudness(original.T) - meter.integrated_loudness(y.T)) / 20)
    top = np.abs(y).max(0)
    if top.max() > PEAK:
        limit = np.minimum(1, PEAK / np.maximum(top, 1e-9))
        y *= gaussian_filter1d(minimum_filter1d(limit, 481), 80)
    sf.write(dst, y.T, rate, subtype="PCM_24")


if __name__ == "__main__":
    main(*sys.argv[1:3])
