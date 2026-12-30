"""겹침·찢어짐·조여 부르는 소리를 거르는 검사. 분리한 보컬 파일을 넣는다.

    python3 voice_check.py 보컬만.wav [...]

numpy, scipy, soundfile, praat-parselmouth가 필요하다. 기준은 합격곡 2곡에서 잡은 어림값이라 불량을 거르는 데만 쓴다.
통과했다고 좋은 노래라는 뜻이 아니며, 최종 합격은 사람의 귀로 정한다.
"""
import sys

import numpy as np
import parselmouth
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

N = 4096
RULES = {  # 이름: (좋은 쪽, 기준)
    "조임_dB": (">=", -5),      # 1배음 - 2배음. 낮을수록 목을 조여 짜내는 소리
    "몸통_dB": (">=", -11),     # 전체 중 100~400Hz의 몫. 낮을수록 얇은 소리
    "찢김_%": ("<=", 3),        # 음은 고른데 거칠거나 반 옥타브 아래 소리가 섞인 비율
    "무너짐_%": ("<=", 7),      # 큰 모음에서 음높이가 사라지는 비율
    "양옆_%": ("<=", 5),        # 좌우가 다른 소리, 곧 겹쳐 부른 소리가 큰 비율
}


def measure(path):
    x, s = sf.read(path, always_2d=True)
    m, d = x.mean(1), (x[:, 0] - x[:, -1]) / 2
    snd, w, q = parselmouth.Sound(m, s), np.hanning(N), np.fft.rfftfreq(N, 1 / s)
    p = snd.to_pitch_ac(time_step=.02, pitch_floor=75, pitch_ceiling=600, voicing_threshold=.45)
    t, f = p.xs(), p.selected_array["frequency"]
    strength = p.selected_array["strength"]
    h = snd.to_harmonicity_cc(time_step=.02, minimum_pitch=75)
    hnr = np.interp(t, h.xs(), h.values[0])
    c = np.clip((t * s).astype(int), N, len(m) - N)

    low = sosfiltfilt(butter(6, 2500, fs=s, output="sos"), m)
    power = lambda y: np.array([(y[i - 662:i + 662] ** 2).mean() for i in c]) + 1e-10
    e, el = 10 * np.log10(power(m)), 10 * np.log10(power(low))
    vowel = (e > np.percentile(e[f > 0], 90) - 14) & (el > e - 3)
    lost = 100 * np.mean((f[vowel] == 0) | (strength[vowel] < .8))

    semi = 12 * np.log2(np.maximum(f, 1))
    good = [i for i in range(3, len(f) - 3) if f[i - 2:i + 3].min() > 0
            and np.ptp(semi[i - 2:i + 3]) < .6 and e[i] > np.percentile(e[f > 0], 35)]
    b, body, full = (q > 200) & (q < 5000), (q >= 100) & (q < 400), (q > 80) & (q < 8000)
    db = lambda r: 10 * np.log10(r + 1e-9)
    rows = []
    for i in good[::2]:
        a = slice(c[i] - N // 2, c[i] + N // 2)
        M, D = np.abs(np.fft.rfft(m[a] * w)) ** 2, np.abs(np.fft.rfft(d[a] * w)) ** 2
        near = lambda u: M[int((u - 12) / q[1]) + 1:int((u + 12) / q[1]) + 1].max()
        k = np.arange(1, int(3500 // f[i]) + 1)
        half = np.interp((k - .5) * f[i], q, M).sum() / sum(near(u) for u in k * f[i])
        rows.append((db(near(f[i]) / near(2 * f[i])), db(M[body].sum() / M[full].sum()),
                     hnr[i] < 8 or db(half) > -12, db(D[b].sum() / M[b].sum()) > -10))
    r = np.array(rows, float)
    v = [np.median(r[:, 0]), np.median(r[:, 1]), 100 * r[:, 2].mean(), lost, 100 * r[:, 3].mean()]
    return {k: round(float(a), 1) for k, a in zip(RULES, v)}


def failures(r):
    return [k for k, (way, lim) in RULES.items() if (r[k] < lim if way == ">=" else r[k] > lim)]


if __name__ == "__main__":
    bad = 0
    for path in sys.argv[1:]:
        r = measure(path)
        no = failures(r)
        bad += bool(no)
        print(path, r, "걸림: " + ", ".join(no) if no else "통과", flush=True)
    sys.exit(bool(bad))
