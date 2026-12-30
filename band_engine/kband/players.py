"""연주자들: 여섯 줄을 실제로 짚어 긁는 통기타, 여러 명이 겹쳐 내는 현과 금관, 끊어 치는 전기기타."""
import re
from functools import lru_cache
from itertools import product
import numpy as np
from scipy import signal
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
            k = SEMI[m[1].upper()] - bool(m[2]) + 12 * (int(m[3]) + 1)
            lo, hi = {"p": (0, 50), "mp": (51, 75), "mf": (76, 100), "f": (101, 127)}[m[4]]
            out.append((k - 2, k + 2, k, lo, hi, 0, p))
    return out


def amp(y):
    """작은 앰프를 거친 소리: 살짝 눌리고, 스피커가 고음을 깎는다."""
    k = 1.6 / (np.percentile(np.abs(y), 99.8) + 1e-9)
    y = np.tanh(y * k) / k
    y = signal.sosfilt(signal.butter(2, [110, 5200], "band", fs=SR, output="sos"), y, axis=0)
    return np.repeat(y.mean(1, keepdims=True), 2, 1)
