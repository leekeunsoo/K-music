"""연주자들: 여섯 줄을 실제로 짚어 긁는 통기타, 여러 명이 겹쳐 내는 현과 금관, 끊어 치는 전기기타."""
import re
from functools import lru_cache
from itertools import product
import numpy as np
import soundfile as sf
from scipy import signal
from .mix import biquad
from .render import SR
from .sampler import SEMI, read, sample

STRINGS = (40, 45, 50, 55, 59, 64)
NAMES = ("LowE", "A", "D", "G", "B", "HighE")


# ---------- 통기타 ----------
@lru_cache(None)
def shape(tones, bass, third, low, high):
    """손으로 짚을 수 있는 코드 모양. 줄마다 MIDI 음 또는 None(치지 않음)."""
    best, score = None, 1e9
    for pos in range(low, high + 1):
        opts = []
        for s, open_note in enumerate(STRINGS):
            f = [k for k in {0, *range(pos, pos + 4)} if (open_note + k) % 12 in tones and (k or low <= 1)]
            opts.append([None, *f] if s < 3 else f or [None])
        for fr in product(*opts):
            on = [s for s in range(6) if fr[s] is not None]
            if len(on) < 4 or on != list(range(on[0], 6)):          # 가운데 줄은 비우지 않는다
                continue
            notes = [STRINGS[s] + fr[s] for s in on]
            if notes[0] != min(notes) or notes[0] % 12 != bass or third not in {p % 12 for p in notes}:
                continue
            press = [f for f in (fr[s] for s in on) if f]
            if press:
                bar = press.count(min(press)) > 1
                if len(press) - (press.count(min(press)) - 1 if bar else 0) > 4 or (bar and 0 in [fr[s] for s in on]):
                    continue
            v = 3 * (6 - len(on)) + .4 * pos + 2 * (len(tones) - len({p % 12 for p in notes})) + (max(press) - min(press) if press else 0) * .5
            v += 2 * sum(a == b for a, b in zip(notes, notes[1:]))
            if v < score:
                best, score = tuple(None if f is None else STRINGS[s] + f for s, f in enumerate(fr)), v
    return best


def fingering(chord, region):
    low, high = ((0, 4), (4, 9))[region]
    third = chord.third
    for tones in (tuple(chord.tones), tuple(chord.tones[:3])):
        for bass in (chord.bass, chord.root, chord.fifth):
            f = shape(tones + ((bass,) if bass not in tones else ()), bass, third, low, high)
            if f:
                return f
    raise ValueError(f"짚을 수 없는 코드: {chord.name}")


def steel_bank(repo):
    out = {}
    for p in (repo / "systems/instruments/meta-steel-guitar/ogg").glob("*.ogg"):
        m = re.fullmatch(r"INSGuitarSteel_String(\w+)_Vel0(\d)_([A-G])(s?)(\d)_01", p.stem)
        out[NAMES.index(m[1]), SEMI[m[3]] + bool(m[4]) + 12 * (int(m[5]) + 1), int(m[2])] = p
    return out


LAYER_DB = {1: 7.3, 2: 6.0, 3: 0.0}                                  # 악기 설명서의 층별 평균 크기를 맞춘다


def strum(bank, strokes, bpm, n, seed, region):
    """strokes: (박, 코드, 세기, 내려치기, 죽이기). 줄은 다음에 다시 울릴 때까지 울린다."""
    r, y, beat = np.random.default_rng(seed), np.zeros((n, 2)), 60 / bpm
    per = [[] for _ in STRINGS]
    for t, chord, v, down, ghost in sorted(strokes, key=lambda q: q[0]):
        hand = fingering(chord, region)
        on = [s for s in range(6) if hand[s] is not None]
        if not down:
            on = on[-int(r.integers(3, 5)):][::-1]                   # 올려치기는 높은 줄 서너 개만
        elif v < 85:
            on = on[:4] if r.random() < .5 else on[1:]
        gap = np.interp(v, [40, 120], [.0075, .0032])
        at = t * beat + r.normal(0, .004)
        for i, s in enumerate(on):
            at += gap * r.uniform(.7, 1.4) if i else 0
            per[s].append((at, hand[s], v * r.normal(1, .06) * (1 if down else .86 - .04 * i), ghost))
    for s, ev in enumerate(per):
        old = None
        ev.sort(key=lambda q: q[0])
        for i, (t, p, v, ghost) in enumerate(ev):
            layer = 1 if v < 62 else 2 if v < 102 else 3
            near = [q for q in (p, p - 1, p + 1) if (s, q, layer) in bank]
            q = next((q for q in near if (q, layer) != old), near[0]) if i % 3 else near[0]
            old = (q, layer)
            x = sample(bank[s, q, layer])
            end = min(ev[i + 1][0] if i + 1 < len(ev) else t + 4, t + 6)
            a, m = int(t * SR), int((end - t + .012) * SR)
            m = min(m, n - a)
            if m < 600 or a < 0:
                continue
            z = read(x, np.arange(m) * 2 ** ((p - q + r.normal(0, .02)) / 12))
            if ghost:
                z = signal.sosfilt(signal.butter(1, 2600, fs=SR, output="sos"), z, axis=0) * np.exp(-np.arange(m) / SR / .028)[:, None]
            z[-576:] *= np.linspace(1, 0, 576)[:, None]
            y[a:a + m] += z * 10 ** (LAYER_DB[layer] / 20) * (max(v, 5) / 100) ** 1.5
    return y


# ---------- 현과 금관 ----------
@lru_cache(None)
def level(path):
    x = sample(path)[int(.12 * SR):int(.9 * SR)]
    return np.sqrt((x ** 2).mean()) + 1e-6


@lru_cache(None)
def hit_level(path):
    return np.abs(sample(path)[:int(.4 * SR)]).max() + 1e-6


def ranked(zones, p, v):
    """그 음과 세기에 맞는 녹음을 가까운 차례로."""
    ok = [z for z in zones if z[3] <= v <= z[4]] or zones
    return sorted(ok, key=lambda z: abs(z[2] - p))


def curve(cc, bpm, n):
    cc = sorted((t, v) for t, c, v in cc if c == 11)
    beat = 60 / bpm * SR
    return np.interp(np.arange(n), [t * beat for t, _ in cc], [v for _, v in cc]) if cc else np.full(n, 110.)


def section(long, short, notes, cc, bpm, n, seed, seats=2, quick=.34, brass=False):
    """같은 가락을 여러 자리에서 조금씩 다르게(시간, 음정, 다른 녹음) 내어 한 사람의 복사처럼 들리지 않게 한다."""
    r, y, beat = np.random.default_rng(seed), np.zeros((n, 2)), 60 / bpm * SR
    dyn = curve(cc, bpm, n)
    notes = sorted(notes)
    ends = sorted((t + d) for t, d, _, _ in notes)
    turn = {}
    for t, d, p, v in notes:
        sec = d * 60 / bpm
        k = np.searchsorted(ends, t - .06)
        tied = not brass and k < len(ends) and ends[k] < t + .12
        for seat in range(seats):
            late = r.normal(.006 * seat, .005)
            a = int(t * beat + late * SR)
            pan = np.array([1.15, .85]) if seat % 2 == 0 else np.array([.85, 1.15])
            cents = r.normal(0, .035) + (.05 * (seat - (seats - 1) / 2))
            force = v * (dyn[min(n - 1, max(0, a))] / 110) ** .8
            parts = []
            if sec < quick or brass:                                   # 짧은 음과 금관의 첫머리: 끊어 낸 녹음
                same = ranked(short, p, force)
                pool = [z for z in same if abs(z[2] - same[0][2]) < 1.1][:4]
                turn[p] = turn.get(p, seat) + 1
                z = pool[turn[p] % len(pool)]
                parts.append((z, 0, min(sec + .12, .9), .003, .11 / hit_level(z[6]) * (1.6 if sec < quick else .7)))
            if sec >= quick or not brass:
                same = ranked(long, p, force)
                z = same[min(seat, len(same) - 1)] if abs(same[min(seat, len(same) - 1)][2] - p) < 4 else same[0]
                gain = .1 / level(z[6]) * (.55 if sec < quick else 1)
                parts.append((z, int((.2 if tied else .03) * SR), sec + (.16 if not brass else .09), .07 if tied else .035 if not brass else .02, gain))
            for z, skip, length, rise, gain in parts:
                m = min(int(length * SR), n - a)
                if a < 0 or m < 400:
                    continue
                s = np.arange(m) / SR
                x = read(sample(z[6]), skip + np.arange(m) * 2 ** ((p - z[2] + cents) / 12))
                fall = min(m, int((.15 if not brass else .08) * SR))
                e = np.minimum(1, s / rise)
                e[-fall:] *= np.cos(np.linspace(0, np.pi / 2, fall)) ** 2
                if brass and sec > 1:                                  # 세게 들어와 살짝 물러났다가 다시 부푼다
                    e *= np.interp(s, [0, .1, .45, sec], [1.1, 1.1, .72, 1.15])
                y[a:a + m] += x * (e * gain * v / 100 / seats)[:, None] * pan
    g = dyn / 110
    dark = signal.sosfilt(signal.butter(1, 1700, fs=SR, output="sos"), y, axis=0)
    y = dark + (y - dark) * np.clip(g ** 1.4 * 1.05, .25, 1.3)[:, None]      # 여리면 어둡고 세면 밝다
    return y * (g ** 1.5)[:, None]


# ---------- 전기기타 ----------
def electric_zones(repo):
    out = []
    for p in sorted((repo / "notes").glob("*.wav")):
        m = re.fullmatch(r"([a-g])(b?)(\d)_(p|mp|mf|f)_rr\d", p.stem)
        if m:
            k = SEMI[m[1].upper()] - bool(m[2]) + 12 * (int(m[3]) + 2)
            lo, hi = {"p": (0, 50), "mp": (51, 75), "mf": (76, 100), "f": (101, 127)}[m[4]]
            out.append((k - 2, k + 2, k, lo, hi, 0, p))
    return out


def amp(y):
    """작은 앰프를 거친 소리: 살짝 눌리고, 스피커가 고음을 깎는다."""
    k = 1.6 / (np.percentile(np.abs(y), 99.8) + 1e-9)
    y = np.tanh(y * k) / k
    y = signal.sosfilt(signal.butter(2, [110, 5200], "band", fs=SR, output="sos"), y, axis=0)
    return np.repeat(y.mean(1, keepdims=True), 2, 1)


def bright(y, db, hz=1700):
    """멀리서 부드럽게 녹음한 소리를 앞으로 당긴다: 높은 배음을 키우고 살짝 눌러 거친 결을 더한다."""
    y = signal.sosfilt([biquad("hs", hz, db, .7)], y, axis=0)
    k = 2 / (np.percentile(np.abs(y), 99.5) + 1e-9)
    return .6 * y + .4 * np.tanh(y * k) / k * 1.3


# ---------- 색소폰 ----------
def sax_zones(repo, kind):
    """kind: Vibrato, Non-Vibrato. 실제로 울리는 음은 파일 이름보다 한 옥타브 높다(이름의 C3 = 건반 60)."""
    out = []
    for p in sorted((repo / "Aerophones/Reed Aerophones/Tenor Saxophone" / kind).glob("*.wav")):
        m = re.search(r"_([A-G])(#?)(\d)_(vl2|vl3|var)", p.stem)
        k = SEMI[m[1]] + bool(m[2]) + 12 * (int(m[3]) + 2)
        lo, hi = {"vl2": (0, 88), "vl3": (89, 127), "var": (0, 127)}[m[4]]
        out.append((k, k, k, lo, hi, 0, p))
    return out


@lru_cache(None)
def side(path):
    """가운데에 둘 마이크만의 크기."""
    x = sample(path)[SR // 10:SR * 2, 1]
    return float(np.sqrt((x ** 2).mean())) + 1e-9


def bends(points, bpm):
    """연주 표정의 음 굽히기. 점 사이가 멀면 앞의 값을 지키다가 옮긴다."""
    ts, vs = [], []
    for t, v in sorted((t * 60 / bpm, v) for t, v in points):
        if ts and t - ts[-1] > .06:
            ts.append(t - .004), vs.append(vs[-1])
        ts.append(t), vs.append(v)
    return ts or [0], vs or [0]


def solo(vib, straight, notes, bend, cc, bpm, n, seed):
    """부는 악기 하나: 이어진 음은 혀를 대지 않고 잇고, 긴 음과 떨림 표시가 있는 음은 떠는 녹음을 쓴다."""
    r, y, beat = np.random.default_rng(seed), np.zeros((n, 2)), 60 / bpm
    bt, bv = bends(bend, bpm)
    shake = [t for t, c, v in cc if c == 1 and v > 0]
    notes = sorted(notes)
    for i, (t, d, p, v) in enumerate(notes):
        prev = notes[i - 1] if i else None
        tied = prev is not None and t - prev[0] - prev[1] < .07 and prev[2] != p
        on = i + 1 < len(notes) and notes[i + 1][0] - t - d < .07 and notes[i + 1][2] != p
        sec = d * beat
        lead, tail = .035 if tied else .008, .045 if on else .11
        a, m = int((t * beat - lead) * SR), int((sec + lead + tail) * SR)
        if a < 0 or a + m > n:
            continue
        z = ranked(vib if sec > .85 or any(t <= q < t + d for q in shake) else straight, p, v)[0]
        s = np.arange(m) / SR
        drift = signal.sosfilt(signal.butter(1, 3, fs=SR, output="sos"), r.normal(0, 1, m)) * 2.5
        b = np.interp(a / SR + s, bt, bv) + np.clip(drift, -.12, .12)
        pos = (.17 * SR if tied else 0) + np.cumsum(2 ** ((p - z[2] + b) / 12))
        x = read(sample(z[6]), pos)
        near, far = x[:, 1], x[:, 0]                                   # 마이크 둘이 멀리 떨어진 녹음이라 하나를 가운데에 둔다
        x = np.stack([near + .18 * far, near - .18 * far], 1) / side(z[6]) * .1
        e = np.sin(np.pi / 2 * np.minimum(1, s / (.05 if tied else .006)))
        k = int(tail * SR * (1.6 if on else 1))
        e[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))
        if sec > .8:                                                   # 길게 부는 음은 밀었다가 거둔다
            e *= np.interp(s, [0, .15, sec * .6, sec], [.92, .9, 1.08, .9])
        y[a:a + m] += x * (e * v / 100)[:, None]
    g = curve(cc, bpm, n) / 110
    dark = signal.sosfilt(signal.butter(1, 1500, fs=SR, output="sos"), y, axis=0)
    y = (dark + (y - dark) * np.clip(g ** 1.5, .4, 1.3)[:, None]) * (g ** 1.4)[:, None]
    return bright(y, 7)


# ---------- 아코디언 ----------
@lru_cache(None)
def reed(path, a, b, tune, seconds):
    """떨리는 리드 녹음을 이음매 없이 되풀이해 늘인다. a, b는 원본의 되풀이 자리."""
    x, sr = sf.read(path, always_2d=True)
    b = min(b, len(x) - 1)
    k = min((b - a) // 3, sr // 12)
    fade = np.linspace(0, np.pi / 2, k)[:, None]
    out, body = [x[:b - k]], np.vstack([x[b - k:b] * np.cos(fade) + x[a - k:a] * np.sin(fade), x[a:b - k]])
    while sum(map(len, out)) < seconds * sr:
        out.append(body)
    y = np.vstack(out)
    y = signal.resample_poly(y, SR // 300, sr // 300, axis=0)
    return y[int(np.argmax(np.abs(y).max(1) > .03 * np.abs(y).max())):]


def accordion(repo, notes, cc, bpm, n, seed):
    text = next(repo.glob("PRESET*.sfz")).read_text().split("trigger=release")[0]
    zones = [(int(k), int(t), repo / f, int(a), int(b)) for f, k, t, a, b in
             re.findall(r"sample=(.+?\.flac) pitch_keycenter=(\d+).*?tune=(-?\d+)\s+loop_start=(\d+) loop_end=(\d+)", text)]
    r, y, beat = np.random.default_rng(seed), np.zeros((n, 2)), 60 / bpm
    for t, d, p, v in sorted(notes):
        k, tune, f, a0, b0 = min(zones, key=lambda z: abs(z[0] - p))
        x = reed(f, a0, b0, tune, 9)
        sec = d * beat
        a, m = int(t * beat * SR), int((sec + .07) * SR)
        m = min(m, n - a)
        if m < 500:
            continue
        s = np.arange(m) / SR
        z = read(x, r.uniform(0, 60) + np.arange(m) * 2 ** ((p - k + tune / 100 + r.normal(0, .015)) / 12))
        e = np.minimum(1, s / r.uniform(.012, .022)) * np.minimum(1, (m - np.arange(m)) / (.06 * SR))
        if sec > .7:
            e *= 1 + .05 * np.sin(2 * np.pi * 5.2 * s + r.uniform(0, 6)) * np.clip((s - .3) / .4, 0, 1)      # 바람통을 떠는 손
        y[a:a + m] += z * (e * (v / 100) ** 1.2 / np.sqrt((x[4800:43200] ** 2).mean()) * .1)[:, None]
    return bright(y * ((curve(cc, bpm, n) / 110) ** 1.5)[:, None], 5)


# ---------- 손뼉, 탬버린, 셰이커 ----------
HAND = {39: (("Claps/Clap_rr*.wav",), ("Claps/Clap_rr*.wav",)),
        54: (("Tambourine 5 - Legacy/tamb3_rr*.wav",), ("Tambourine 3 - Legacy/tambourine_*_rr*.wav",)),
        70: (("Shaker, Small/Mid_ShakerHighFaster_Up_rr*.wav", "Shaker, Small/Mid_ShakerLowFaster_Up_rr*.wav"),) * 2}


@lru_cache(None)
def tap(path):
    """크기를 고르게 하고, 소리의 힘이 실리는 순간이 앞에서 몇 ms인지 함께 준다."""
    x, sr = sf.read(path, always_2d=True)
    if sr != SR:
        x = signal.resample_poly(x, SR // 300, sr // 300, axis=0)
    e = np.cumsum((x ** 2).sum(1))
    return x / np.abs(x).max(), int(np.argmax(e > e[-1] * .1))


def hands(repo, notes, bpm, n, seed):
    """세게 칠 때와 여리게 흔들 때 다른 녹음을 쓰고, 같은 녹음을 잇달아 쓰지 않는다."""
    r, y, last = np.random.default_rng(seed), np.zeros((n, 2)), {}
    root = repo / "Idiophones/Struck Idiophones"
    files = {k: [sorted(f for g in side for f in root.glob(g)) for side in v] for k, v in HAND.items()}
    for t, _, p, v in sorted(notes):
        weak = v < 52
        pool = [f for f in files[p][weak] if f != last.get(p)]
        f = last[p] = pool[int(r.integers(len(pool)))]
        x, peak = tap(f)
        a, step = int(t * 60 / bpm * SR) - peak, 2 ** (r.normal(0, .25) / 12)
        if a < 0:
            x, a = x[-a:], 0
        m = min(int((len(x) - 2) / step), n - a, int(.7 * SR))
        if m > 100:
            y[a:a + m] += read(x, np.arange(m) * step) * (v / 100) ** 1.4 * (.6 if weak and p == 54 else 1) * r.uniform(.9, 1.1)
    return y


def body(notes, bpm, n):
    """실제 드럼 아래에 까는 몸통 울림과 스네어의 쇠줄 소리. 녹음이 아니라 직접 계산한 소리다."""
    y, r = np.zeros(n), np.random.default_rng(7)
    wire = signal.sosfilt(signal.butter(2, (1800, 11000), "band", fs=SR, output="sos"), r.normal(0, 1, SR * 4))
    tone = {36: (47, 75, .15), 38: (182, 60, .055), 50: (165, 30, .13), 48: (148, 30, .14), 47: (128, 25, .16),
            45: (108, 25, .18), 43: (92, 20, .2), 41: (78, 20, .22)}
    for t, _, p, v in notes:
        if p in tone:
            f, drop, decay = tone[p]
            a = int(t * 60 / bpm * SR)
            s = np.arange(min(int(decay * 6 * SR), n - a)) / SR
            y[a:a + len(s)] += np.sin(2 * np.pi * np.cumsum(f + drop * np.exp(-s / .018)) / SR) * np.exp(-s / decay) * np.minimum(1, s / .0015) * (v / 100) ** 1.4
            if p == 38:
                b = int(r.integers(SR * 3))
                y[a:a + len(s)] += wire[b:b + len(s)] * .45 * np.exp(-s / .06) * (v / 100) ** 1.6
    return np.stack([y, y], 1)
