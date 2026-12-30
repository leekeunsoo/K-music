"""사용 금지 (2026-12-30, 대표 청취 불합격: "기계음에 떠듬 떠듬 로보트냐"). 말하는 AI 목소리를 악보에 맞춰 늘이거나 이어 붙여
부르게 하는 방식은 앞으로 쓰지 않는다. 기록으로만 남긴다. 개선이나 추가 시험도 하지 않는다.

K-PSOLA: 말소리의 파형 조각을 그대로 옮겨 붙여 노래로 만든다(CPU).

k_sing.py의 WORLD 방식은 소리를 틀과 음높이로 분해해 다시 합성하므로 기계음이 난다. 여기서는 성대가 한 번 울릴 때마다의
실제 파형 조각을 떼어, 새 음높이 간격으로 다시 붙인다. 조각의 모양이 그대로여서 목소리 울림(포먼트)과 위상이 보존된다.
필요한 패키지: numpy, scipy
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from k_sing import FPS, SR


def epochs(y, f0):
    """성대가 울린 시각(표본 번호). 기본음만 걸러 그 위상이 한 바퀴 돌 때마다 하나씩 잡으므로 간격이 고르다."""
    v = f0 > 0
    n = len(f0)
    f = gaussian_filter1d(np.interp(np.arange(n), np.where(v)[0], f0[v]), 2)
    fs = np.interp(np.arange(len(y)) / SR * FPS, np.arange(n), f)
    ph = 2 * np.pi * np.cumsum(fs) / SR
    z = y * np.exp(-1j * ph)                          # 기본음을 0Hz로 내린 뒤 둘레만 남긴다
    s = .35 / np.median(f) * SR * 1.2
    z = gaussian_filter1d(z.real, s) + 1j * gaussian_filter1d(z.imag, s)
    a = np.unwrap(np.angle(z * np.exp(1j * ph)))
    w = np.interp(np.arange(len(y)) / SR * FPS, np.arange(n), v.astype(float)) > .5
    e = gaussian_filter1d(np.abs(y) ** 2, .0004 * SR)  # 한 바퀴 가운데 힘이 가장 몰리는 자리를 조각의 중심으로
    b = ((a % (2 * np.pi)) / (2 * np.pi) * 48).astype(int) % 48
    c = np.bincount(b[w], e[w], 48)
    c = np.convolve(np.r_[c[-3:], c, c[:3]], np.ones(7) / 7, "valid")
    a = np.maximum.accumulate(a - 2 * np.pi * (np.argmax(c) + .5) / 48)
    k = np.arange(np.ceil(a[0] / (2 * np.pi)), np.floor(a[-1] / (2 * np.pi)))
    return np.interp(k * 2 * np.pi, a, np.arange(len(a)))


def wander(m, seg, seed=5):
    """길게 끈 모음에서 한 자리에 멈춰 있지 않게, 모음 안을 천천히 오가게 한다."""
    r = np.random.default_rng(seed)
    T = len(m)
    slow = np.clip(1.3 - 2 * np.gradient(gaussian_filter1d(m, 4)), 0, 1)
    d = gaussian_filter1d(r.standard_normal(T + 200), 14)[100:-100]
    out = m + d / d.std() * 5. * gaussian_filter1d(slow, 6)
    for a, v, b in seg:
        k = (m >= v) & (m < b)
        room = min(6, (b - v) * .15)
        out[k] = np.clip(out[k], np.minimum(m[k], v + room), np.maximum(m[k], b - room))
    return out


def render(A, m, f0, voiced, seg, n, marks=None, seed=7, blend=(.3, 1.)):
    """A: k_sing.analyse 결과, m: 나온 프레임 → 원래 프레임, f0와 voiced: 나온 프레임의 음높이와 울림."""
    y, r = A["y"], np.random.default_rng(seed)
    speed = gaussian_filter1d(np.gradient(m), 2)          # 1이면 말한 빠르기 그대로, 0에 가까우면 길게 끈 모음
    soft = blend[0] + (blend[1] - blend[0]) * np.clip((.8 - speed) / .5, 0, 1)
    m = wander(m, seg)
    E = epochs(y, A["f0"])
    gap = np.diff(E)
    per = np.r_[gap, gap[-1]]
    per = np.minimum(per, np.r_[per[0], per[:-1]])
    med = np.median(per)
    ok = (per > med * .55) & (per < med * 1.7)            # 목이 긁혀 간격이 튄 곳은 조각으로 쓰지 않는다
    E, per = E[ok], per[ok]
    N = int(n) + 4096
    out, wsum = np.zeros(N), np.zeros(N)
    pos = 0.
    hop, axis = SR / FPS, np.arange(len(y))
    if marks is not None:                              # 정해진 자리(ref의 성대 울림 자리)에 맞춰 붙인다
        marks = np.sort(marks)
    while pos < n:
        q = min(int(pos / hop), len(m) - 1)
        c = m[q] * hop                                   # 원래 소리에서의 자리
        k = int(np.argmin(np.abs(E - c)))
        if voiced[q] and abs(E[k] - c) < .09 * SR:
            P, src, h = SR / f0[q], E[k], per[k]
            h = min(h, P * 1.6)
        else:
            P = h = .005 * SR
            src, k = c + r.uniform(-40, 40) * (m[min(q + 1, len(m) - 1)] - m[q] < .6), -1
        H = int(h) + 2
        t = np.arange(-H, H + 1)
        o = int(np.floor(pos))
        x = t - (pos - o)                                # 표본보다 작은 어긋남까지 맞춘다(음높이 떨림 방지)
        w = np.where(np.abs(x) < h, .5 + .5 * np.cos(np.pi * x / h), 0)
        if k < 0:
            s = np.interp(src + x, axis, y, 0, 0) * w
        else:                                            # 이웃한 조각을 섞어 조각이 바뀌는 티와 긁힘을 줄인다
            js = np.arange(max(0, k - 2), min(len(E), k + 3))
            g = ((E[js] - c) / (soft[q] * med)) ** 2
            g = np.exp(-.5 * (g - g.min()))               # 가장 가까운 조각은 늘 쓴다(소리가 비지 않게)
            g /= g.sum()
            s = sum(u * np.interp(E[j] + x, axis, y, 0, 0) for u, j in zip(g, js) if u > .02) * w
        a = o - H
        u = max(0, -a)
        out[a + u:a + len(s)] += s[u:]
        wsum[a + u:a + len(s)] += w[u:]
        nxt = pos + P
        if marks is not None and voiced[q] and len(marks):
            j = marks[np.argmin(np.abs(marks - nxt))]
            if abs(j - nxt) < .5 * P and j > pos + .4 * P:
                nxt = j
        pos = nxt
    out = out / np.maximum(wsum, .5) ** .5
    return out[:int(n)]


def align(x, ref, f0):
    """x의 기본음 위상을 ref에 맞춘다. 한 주기 안에서만 시간을 조금 당기거나 늦춰, 이음매에서 음이 튀지 않게 한다."""
    n = min(len(x), len(ref))
    f = np.interp(np.arange(n) / SR * FPS, np.arange(len(f0)), f0)
    c = np.exp(-2j * np.pi * np.cumsum(f) / SR)
    s = .42 / np.median(f) * SR
    low = lambda z: gaussian_filter1d((z[:n] * c).real, s) + 1j * gaussian_filter1d((z[:n] * c).imag, s)
    d = low(ref) * np.conj(low(x))
    d = d / (np.abs(d).max() + 1e-12)
    d = gaussian_filter1d(d.real, .008 * SR) + 1j * gaussian_filter1d(d.imag, .008 * SR)
    lag = gaussian_filter1d(np.unwrap(np.angle(d + 1e-9)), .004 * SR) / (2 * np.pi) * SR / f
    lag -= np.round(np.median(lag * f / SR)) * SR / f
    return np.interp(np.arange(n) + lag, np.arange(n), x[:n])


def join(x, ref, notes, t0, syl, wide=False):
    """자음과 받침은 ref에서, 모음 가운데는 x에서 가져온다. 두 소리의 성대 울림 자리가 같으므로 겹쳐도 상쇄되지 않는다."""
    n = min(len(x), len(ref))
    w = np.zeros(n)
    for (a, d, _), s in zip(notes, syl):
        u, v = a - t0 + (.05 if s["onset"] else .02), a - t0 + d - ((min(.14, .4 * d) if wide else min(.12, .35 * d)) if s["coda"] else .05 if wide else .04)
        if wide and s["nucleus"] in "ㅑㅕㅛㅠㅒㅖㅘㅝㅙㅞㅟㅢ":     # 겹모음은 입 모양이 바뀌는 앞부분까지 ref를 쓴다
            u = a - t0 + min(.13, .4 * d)
        w[max(0, int(u * SR)):max(0, int(v * SR))] = 1
    w = gaussian_filter1d(w, .009 * SR)
    return level_like(x[:n] * w + ref[:n] * (1 - w), ref, 8, 8.)


def level_like(x, ref, ms=12, lim=26.):
    """고르게 다듬은 크기 곡선만 ref에서 가져온다. 파형은 그대로 둔다."""
    s = ms / 1000 * SR
    e = lambda z: np.sqrt(gaussian_filter1d(z ** 2, s) + 1e-10)
    n = min(len(x), len(ref))
    g = np.clip(20 * np.log10(e(ref[:n]) / e(x[:n])), -60, lim)
    return x[:n] * 10 ** (g / 20)


def colour(x, ten, bre, body=0.):
    """발성: 긴장하면 높은 배음을 세우고, 여리면 눌러 준다. 숨은 목소리 울림을 따라가는 잡음으로 더한다."""
    from scipy.signal import istft, stft
    f, t, X = stft(x, SR, nperseg=1024, noverlap=768)
    at = lambda c: np.interp(t * FPS, np.arange(len(c)), c)
    T, B = at(ten), at(bre)
    oc = np.clip(np.log2(np.maximum(f, 50) / 500), -1, 3)[:, None]
    db = 1.8 * oc * T + 2.5 * np.exp(-((f[:, None] - 2700) / 500) ** 2) * np.clip(T, 0, 2)
    db += body * np.exp(-(np.log2(np.maximum(f, 20) / 210) / .7) ** 2)[:, None]
    r = np.random.default_rng(2)
    env = gaussian_filter1d(np.abs(X), 6, axis=0)
    air = env * np.exp(2j * np.pi * r.random(X.shape)) * (np.clip((f - 1000) / 3500, 0, 1)[:, None] * np.clip(B, 0, 1) * .55)
    return istft((X + air) * 10 ** (db / 20), SR, nperseg=1024, noverlap=768)[1][:len(x)]
